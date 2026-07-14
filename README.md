# GigaCorp Scheduling Assistant (Multi-Agent, LangGraph)

A multi-agent scheduling assistant built with LangGraph: a **Triage Agent**
routes incoming messages, and a **Booking Specialist** handles the actual
calendar workflow — normalizing dates/times, checking availability,
reserving slots, sending a mock confirmation, and negotiating alternatives
when there's a conflict.

---

## Architecture

```
START --> Triage Agent --> (booking intent?) --> Booking Specialist --> END
                        \-> (general question) --> answers directly --> END
```

- **Triage Agent** (`graph.py: triage`): classifies the incoming message as
  `booking` or `general`. General questions get a direct answer. Booking
  intent hands control to the Booking Specialist. Once a booking is already
  in progress, triage is skipped entirely for that thread — short follow-up
  replies like "9am" or "tomorrow" go straight to the Booking Specialist
  instead of being (mis)classified as unrelated general chat.

- **Booking Specialist** (`graph.py: booking_specialist`):
  1. Extracts any newly mentioned date phrase, time phrase, or email from
     the message (LLM extraction for date/time wording, regex for email as a
     reliable safety net).
  2. **Normalizes** relative dates/times deterministically using
     `dateparser` — e.g. "tomorrow" becomes an actual `YYYY-MM-DD` based on
     the real current date, "3pm" becomes `15:00`. This is done in plain
     Python, not by asking the LLM to do date arithmetic, since that proved
     unreliable in testing.
  3. Asks for whatever's still missing (date, time, or email) — slot-filling
     persists across multiple turns via the graph's checkpointed state.
  4. Once all three are known: calls `check_availability`, then
     `reserve_slot`, then `send_booking_notification` (the three required
     tools, in `tools.py`).
  5. **Negotiates instead of failing silently**: if the requested time is
     already booked, or the reservation write fails (e.g. a race with
     another user booking the same slot), it suggests other available times
     on that date rather than just erroring out.

---

## Required Tools (`tools.py`)

| Tool | What it does |
|---|---|
| `check_availability(date)` | Returns free time slots for a date, computed as fixed business hours (09:00-17:00) minus whatever's actually reserved. |
| `reserve_slot(date, time, email)` | Writes a reservation to a local SQLite table (`data/bookings.db`), re-checking availability at write time to catch conflicts. |
| `send_booking_notification(email, details)` | Sends a real HTTP POST to a mock webhook (defaults to `httpbin.org/post`; point `BOOKING_WEBHOOK_URL` at your own [webhook.site](https://webhook.site) URL to see it land). |

These are called directly by the Booking Specialist's own control flow
(not left to the LLM to decide when to call), so the booking logic is
deterministic and testable rather than depending on the LLM choosing
correctly.

---

## State Persistence

Conversation state is saved with LangGraph's `SqliteSaver` checkpointer
(`data/checkpoints.db`), keyed by a `thread_id`. The Streamlit app keeps the
`thread_id` in the page's URL query string (`?thread=...`), not just in
Streamlit's session state — so reconnecting to the same URL after a full
page refresh (or even after the server restarts) reloads the exact same
conversation from disk, rather than relying on Streamlit's in-memory session
lifecycle.

---

## Tech Stack

| Component | Tech |
|---|---|
| Frontend | Streamlit |
| Orchestration | LangGraph (StateGraph, conditional routing) |
| LLM | Groq (`llama-3.1-8b-instant`) |
| Date/time parsing | `dateparser` |
| Persistence | SQLite (`SqliteSaver` for graph state, separate table for reservations) |
| Deployment | Streamlit Community Cloud (or Render / Hugging Face Spaces) |

---

## Project Structure

```
Assignment2/
├── app.py              # Streamlit UI
├── graph.py             # LangGraph: Triage Agent + Booking Specialist
├── tools.py              # check_availability, reserve_slot, send_booking_notification
├── mock_db.py            # Business-hours availability + SQLite reservations
├── requirements.txt
├── .gitignore
├── README.md
└── data/                  # created automatically at runtime (checkpoints.db, bookings.db)
```

---

## Environment Variables / Secrets

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Required. From https://console.groq.com |
| `BOOKING_WEBHOOK_URL` | Optional. Your own webhook.site/Pipedream URL to see mock confirmations arrive. Defaults to `https://httpbin.org/post`. |

## Run locally

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here
streamlit run app.py
```

## Example conversation

```
User: what are your business hours?
Bot:  We're open 09:00-17:00. Would you like to book an appointment?

User: I'd like to book an appointment
Bot:  To book your appointment I still need a date, a time, your email.

User: tomorrow
Bot:  To book your appointment I still need a time, your email.

User: 3pm
Bot:  To book your appointment I still need your email.

User: my email is jane@example.com
Bot:  You're booked for 2026-07-14 at 15:00. Confirmation will go to jane@example.com.
```

If someone else had already booked 15:00 that day:
```
Bot:  Sorry, 15:00 on 2026-07-14 is already booked. Available times that
      day: 09:00, 10:00, 11:00. Which works for you?
```
