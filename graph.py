import re
import json
from datetime import datetime
from typing import TypedDict, Annotated, Sequence, Optional, List, Dict

import dateparser
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

import tools

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")

# Common conversational date modifiers dateparser doesn't handle well on its
# own (e.g. "next monday" alone returns None) — strip the modifier and let
# PREFER_DATES_FROM='future' pick the correct upcoming occurrence instead.
_WEEKDAY_MODIFIER_RE = re.compile(
    r"(?i)\b(next|this|coming)\s+(?=mon|tue|wed|thu|fri|sat|sun)"
)


def resolve_date(phrase: str, now: Optional[datetime] = None) -> Optional[str]:
    """Resolve a natural-language date phrase to a YYYY-MM-DD string, relative
    to 'now' (defaults to the real current time)."""
    if not phrase:
        return None
    now = now or datetime.now()
    cleaned = _WEEKDAY_MODIFIER_RE.sub("", phrase)
    d = dateparser.parse(
        cleaned, settings={"PREFER_DATES_FROM": "future", "RELATIVE_BASE": now}
    )
    return d.strftime("%Y-%m-%d") if d else None


def normalize_time(phrase: str) -> Optional[str]:
    """Resolve a natural-language time phrase to an HH:MM (24h) string. Not
    restricted to business hours here — that check happens later against
    actual availability, so an out-of-hours time still gets a clear message
    rather than silently failing."""
    if not phrase:
        return None
    d = dateparser.parse(phrase)
    return d.strftime("%H:%M") if d else None


def _phrase_grounded(phrase: Optional[str], source_text: str) -> bool:
    """Reject an extracted phrase that doesn't actually appear (even loosely)
    in the user's own message — a guardrail against the extraction LLM
    inventing a date/time the user never mentioned."""
    if not phrase:
        return False
    src = source_text.lower()
    # Whitespace-insensitive check first: catches cases like the model
    # extracting "3pm" when the user actually typed "3 pm".
    squashed_phrase = re.sub(r"\s+", "", phrase.lower())
    squashed_src = re.sub(r"\s+", "", src)
    if squashed_phrase and squashed_phrase in squashed_src:
        return True
    words = [w for w in re.findall(r"[a-zA-Z0-9]+", phrase.lower()) if len(w) >= 2]
    if not words:
        return phrase.lower() in src
    return any(w in src for w in words)


def extract_email(text: str) -> Optional[str]:
    m = EMAIL_RE.search(text)
    return m.group(0) if m else None


class BookingState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    booking_in_progress: bool
    date_phrase: Optional[str]
    date_iso: Optional[str]
    time: Optional[str]
    email: Optional[str]


def build_graph(llm, checkpointer):
    def triage(state: BookingState):
        booking_in_progress = state.get("booking_in_progress", False)
        latest = state["messages"][-1].content

        if booking_in_progress and not any(word in latest.lower() for word in ["bye", "cancel", "exit", "stop"]):
            # Already mid-booking — skip re-classification, hand straight to
            # the Booking Specialist so short replies like "3pm" aren't
            # misclassified as a new, unrelated "general" message.
            return {}

        classify_prompt = (
            "Classify the user's message as exactly one word: 'booking' or 'general'.\n\n"
            "'booking' = the user is actively trying to schedule, check, book, "
            "reschedule, or cancel a SPECIFIC appointment right now (e.g. gives or "
            "asks to give a date/time/email, or clearly wants to start that process).\n"
            "'general' = anything else, INCLUDING questions about scheduling policy "
            "that aren't themselves a booking attempt (e.g. asking whether "
            "weekends/Sundays are available, what the hours are, how booking works, "
            "greetings, or small talk).\n\n"
            "Examples:\n"
            "'I'd like to book an appointment' -> booking\n"
            "'book me in for tomorrow at 3pm' -> booking\n"
            "'do you book on Sundays too?' -> general\n"
            "'what are your hours?' -> general\n"
            "'hello' -> general\n\n"
            "Respond with only one word.\n\n"
            f"Message: {latest}"
        )
        label = llm.invoke([HumanMessage(content=classify_prompt)]).content.strip().lower()

        if "book" in label:
            return {"booking_in_progress": True}

        system = SystemMessage(content=(
            "You are GigaCorp's scheduling assistant. Answer the user's message "
            "briefly and helpfully. Facts: appointments are available Monday-"
            "Friday, 09:00-17:00; GigaCorp is closed on Saturdays, Sundays, and "
            "holidays. You can check availability and book appointments — if "
            "their message is unrelated to scheduling entirely, politely say "
            "scheduling is what you can help with."
        ))
        response = llm.invoke([system] + list(state["messages"]))
        return {"messages": [AIMessage(content=response.content, additional_kwargs={"agent": "triage"})], "booking_in_progress": False}

    def route_after_triage(state: BookingState):
        return "booking_specialist" if state.get("booking_in_progress") else END

    def extract_fields(llm, message: str) -> Dict:
        prompt = (
            "Extract any date phrase, time phrase, and email mentioned in this "
            "message. Respond with ONLY raw JSON, no other text, in this exact "
            'shape: {"date_phrase": "...", "time": "...", "email": "..."} — use '
            "null (not the string \"null\") for anything not mentioned. Keep "
            "date_phrase and time as the user's own words (e.g. 'tomorrow', "
            "'3pm'), don't compute anything yourself. Only extract a value if "
            "the user's words literally contain a specific date or time — "
            "generic words like 'schedule', 'book', or 'appointment' by "
            "themselves are NOT a date or time and must map to null.\n\n"
            "Example: message 'I want to schedule something' -> "
            '{"date_phrase": null, "time": null, "email": null}\n\n'
            f"Message: {message}"
        )
        raw = llm.invoke([HumanMessage(content=prompt)]).content.strip()
        raw = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        try:
            data = json.loads(raw)
        except Exception:
            data = {}
        return {
            "date_phrase": data.get("date_phrase") or None,
            "time": data.get("time") or None,
            "email": data.get("email") or None,
        }

    def booking_specialist(state: BookingState):
        latest_human = [m for m in state["messages"] if isinstance(m, HumanMessage)][-1].content

        date_phrase = state.get("date_phrase")
        date_iso = state.get("date_iso")
        time_val = state.get("time")
        email_val = state.get("email")

        extracted = extract_fields(llm, latest_human)

        if extracted["date_phrase"] and _phrase_grounded(extracted["date_phrase"], latest_human):
            date_phrase = extracted["date_phrase"]
            resolved = resolve_date(date_phrase)
            if resolved:
                date_iso = resolved
        if extracted["time"] and _phrase_grounded(extracted["time"], latest_human):
            normalized = normalize_time(extracted["time"])
            if normalized:
                time_val = normalized
        if extracted["email"]:
            email_val = extracted["email"]

        # Regex is a more reliable safety net for email than LLM extraction.
        regex_email = extract_email(latest_human)
        if regex_email:
            email_val = regex_email

        base_update = {
            "date_phrase": date_phrase,
            "date_iso": date_iso,
            "time": time_val,
            "email": email_val,
        }

        missing = []
        if not date_iso:
            missing.append("a date")
        if not time_val:
            missing.append("a time (business hours are 09:00-17:00)")
        if not email_val:
            missing.append("your email")

        if missing:
            ask = "To book your appointment I still need " + ", ".join(missing) + "."
            return {"messages": [AIMessage(content=ask, additional_kwargs={"agent": "booking_specialist"})], "booking_in_progress": True, **base_update}

        weekday = datetime.strptime(date_iso, "%Y-%m-%d").weekday()
        if weekday >= 5:
            msg = f"GigaCorp is closed on weekends, so {date_iso} isn't available. Could you pick a weekday (Monday-Friday) instead?"
            return {
                "messages": [AIMessage(content=msg, additional_kwargs={"agent": "booking_specialist"})],
                "booking_in_progress": True,
                **{**base_update, "date_phrase": None, "date_iso": None},
            }

        if time_val not in tools.mock_db.BUSINESS_HOURS:
            msg = f"{time_val} is outside business hours — we're open 09:00-17:00. What time within that window works for you?"
            return {
                "messages": [AIMessage(content=msg, additional_kwargs={"agent": "booking_specialist"})],
                "booking_in_progress": True,
                **{**base_update, "time": None},
            }

        availability = tools.check_availability(date_iso)
        if time_val not in availability["available_slots"]:
            alt = availability["available_slots"][:3]
            if alt:
                msg = (
                    f"Sorry, {time_val} on {date_iso} is already booked. "
                    f"Available times that day: {', '.join(alt)}. Which works for you?"
                )
            else:
                msg = f"Sorry, {date_iso} is fully booked. Would you like to try a different date?"
            return {
                "messages": [AIMessage(content=msg, additional_kwargs={"agent": "booking_specialist"})],
                "booking_in_progress": True,
                **{**base_update, "time": None},
            }

        reserve_result = tools.reserve_slot(date_iso, time_val, email_val)
        if not reserve_result.get("success"):
            fresh = tools.check_availability(date_iso)
            alt = fresh["available_slots"][:3]
            reason = reserve_result.get("reason", "an unknown error")
            if alt:
                msg = f"Sorry, I couldn't book that slot ({reason}). Other times available on {date_iso}: {', '.join(alt)}. Which would you like?"
            else:
                msg = f"Sorry, I couldn't book that slot ({reason}), and {date_iso} is now fully booked — want to try another date?"
            return {
                "messages": [AIMessage(content=msg, additional_kwargs={"agent": "booking_specialist"})],
                "booking_in_progress": True,
                **{**base_update, "time": None},
            }

        notif = tools.send_booking_notification(email_val, {"date": date_iso, "time": time_val})
        note = (
            " A confirmation notification has been sent."
            if notif.get("success")
            else " (Your booking is confirmed, though the confirmation notification could not be sent.)"
        )
        msg = f"You're booked for {date_iso} at {time_val}. Confirmation will go to {email_val}.{note}"
        return {
            "messages": [AIMessage(content=msg, additional_kwargs={"agent": "booking_specialist"})],
            "booking_in_progress": False,
            "date_phrase": None, "date_iso": None, "time": None, "email": None,
        }

    graph = StateGraph(BookingState)
    graph.add_node("triage", triage)
    graph.add_node("booking_specialist", booking_specialist)
    graph.add_edge(START, "triage")
    graph.add_conditional_edges("triage", route_after_triage, {"booking_specialist": "booking_specialist", END: END})
    graph.add_edge("booking_specialist", END)
    return graph.compile(checkpointer=checkpointer)
