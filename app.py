import os
os.environ["STREAMLIT_WATCHER_TYPE"] = "none"

import uuid
import html
import sqlite3
from datetime import datetime, timedelta

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_groq import ChatGroq

from graph import build_graph
import tools

st.set_page_config(page_title="GigaCorp Dispatch", page_icon="🗓️", layout="centered")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    try:
        GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass
GROQ_MODEL = "llama-3.1-8b-instant"

CHECKPOINT_DB = os.path.join(os.path.dirname(__file__), "data", "checkpoints.db")
os.makedirs(os.path.dirname(CHECKPOINT_DB), exist_ok=True)


@st.cache_resource(show_spinner="Opening the dispatch desk...")
def get_app_graph():
    if not GROQ_API_KEY:
        return None
    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=GROQ_API_KEY, temperature=0.2)
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return build_graph(llm, checkpointer)


# --------------------------------------------------------------------------
# Theme - "dispatch board" concept: ink background, amber for the Triage
# Agent (the first responder / sorter), teal for the Booking Specialist
# (the one who actually executes the booking). The color of a message
# border is literal information - which agent handled that turn - not
# decoration.
# --------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');

:root {
    --ink: #0E1420;
    --panel: #161D2B;
    --panel-2: #1D2536;
    --border: #2A3346;
    --amber: #E8A33D;
    --teal: #2BB4A0;
    --text: #EDEFF3;
    --muted: #8992A3;
}

[data-testid="stAppViewContainer"] { background: var(--ink); }
[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--border); }
[data-testid="stHeader"] { background: transparent; }

html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: var(--text); }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.01em; }

.dispatch-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.9rem; font-weight: 700; margin-bottom: 2px; }
.dispatch-sub { color: var(--muted); font-size: 0.92rem; margin-bottom: 18px; }

.pipeline { display: flex; align-items: center; gap: 0; margin: 6px 0 26px 0; }
.pipeline .node {
    font-family: 'IBM Plex Mono', monospace; font-size: 11.5px; letter-spacing: .04em;
    padding: 7px 14px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--muted); white-space: nowrap;
    transition: all 0.2s ease;
}
.pipeline .node.active.triage { border-color: var(--amber); color: var(--amber); background: rgba(232,163,61,0.10); box-shadow: 0 0 0 3px rgba(232,163,61,0.08); }
.pipeline .node.active.booking { border-color: var(--teal); color: var(--teal); background: rgba(43,180,160,0.10); box-shadow: 0 0 0 3px rgba(43,180,160,0.08); }
.pipeline .arrow { color: var(--border); padding: 0 10px; font-size: 14px; }

.msg { border-radius: 10px; padding: 12px 16px; margin-bottom: 12px; border-left: 4px solid var(--border); background: var(--panel-2); }
.msg .tag { font-family: 'IBM Plex Mono', monospace; font-size: 10.5px; letter-spacing: .09em; text-transform: uppercase; opacity: .75; display: block; margin-bottom: 5px; }
.msg .body { font-size: 0.96rem; line-height: 1.5; white-space: pre-wrap; }
.msg-user { border-left-color: #56606f; background: rgba(255,255,255,0.025); margin-left: 32px; }
.msg-user .tag { color: #9AA4B2; }
.msg-triage { border-left-color: var(--amber); }
.msg-triage .tag { color: var(--amber); }
.msg-booking { border-left-color: var(--teal); }
.msg-booking .tag { color: var(--teal); }

.slot-day { font-family: 'IBM Plex Mono', monospace; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin: 14px 0 6px 0; }
.slot-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.slot-chip { font-family: 'IBM Plex Mono', monospace; font-size: 11.5px; padding: 4px 9px; border-radius: 6px; background: var(--panel-2); border: 1px solid var(--border); color: var(--text); }
.slot-chip.none { color: var(--muted); font-style: italic; border-style: dashed; }

[data-testid="stChatInput"] textarea { font-family: 'Inter', sans-serif !important; }
</style>
""", unsafe_allow_html=True)


def render_message(role: str, text: str, agent: str = None):
    if role == "user":
        cls, tag = "msg-user", "You"
    elif agent == "booking_specialist":
        cls, tag = "msg-booking", "Booking Specialist"
    else:
        cls, tag = "msg-triage", "Triage Agent"
    st.markdown(
        f'<div class="msg {cls}"><span class="tag">{tag}</span>'
        f'<div class="body">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def messages_to_display(messages):
    out = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append(("user", m.content, None))
        elif isinstance(m, AIMessage):
            out.append(("assistant", m.content, m.additional_kwargs.get("agent")))
    return out


if "thread" not in st.query_params:
    st.query_params["thread"] = str(uuid.uuid4())
thread_id = st.query_params["thread"]
config = {"configurable": {"thread_id": thread_id}}

app_graph = get_app_graph()

booking_in_progress = False
history = []
if app_graph is not None:
    snapshot = app_graph.get_state(config)
    if snapshot and snapshot.values:
        history = messages_to_display(snapshot.values.get("messages", []))
        booking_in_progress = snapshot.values.get("booking_in_progress", False)

st.markdown('<div class="dispatch-title">🗓️ GigaCorp Dispatch</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="dispatch-sub">Two agents on duty: a Triage Agent sorts what you need, '
    'a Booking Specialist handles the calendar. Say something like '
    '<i>"book an appointment"</i> to see the handoff.</div>',
    unsafe_allow_html=True,
)

triage_active = "active triage" if not booking_in_progress else ""
booking_active = "active booking" if booking_in_progress else ""
st.markdown(f"""
<div class="pipeline">
    <div class="node {triage_active}">&#9679; TRIAGE AGENT</div>
    <div class="arrow">&#9642;&#9642;&#9642;&#9656;</div>
    <div class="node {booking_active}">&#9679; BOOKING SPECIALIST</div>
</div>
""", unsafe_allow_html=True)

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is not set. Add it as a secret / environment variable and restart the app.")

with st.sidebar:
    st.markdown("### 🗂️ Reservation Desk")
    st.write(
        "A LangGraph state machine: the **Triage Agent** routes general "
        "questions vs. booking intent; the **Booking Specialist** normalizes "
        "dates/times, checks availability, reserves the slot, sends a mock "
        "confirmation, and negotiates alternatives on conflicts."
    )
    st.write(
        "Conversation state persists via SQLite - refreshing this page, or "
        "even restarting the app, keeps your conversation."
    )

    st.markdown("---")
    today = datetime.now()
    for label, d in [("Today", today), ("Tomorrow", today + timedelta(days=1))]:
        date_iso = d.strftime("%Y-%m-%d")
        slots = tools.check_availability(date_iso)["available_slots"]
        st.markdown(f'<div class="slot-day">{label} &middot; {date_iso}</div>', unsafe_allow_html=True)
        if slots:
            chips = "".join(f'<span class="slot-chip">{t}</span>' for t in slots[:6])
        else:
            chips = '<span class="slot-chip none">fully booked</span>'
        st.markdown(f'<div class="slot-chips">{chips}</div>', unsafe_allow_html=True)

    st.markdown("---")
    if st.button("New conversation", use_container_width=True):
        st.query_params["thread"] = str(uuid.uuid4())
        st.rerun()

for role, text, agent in history:
    render_message(role, text, agent)

user_input = st.chat_input("Type a message, e.g. 'I'd like to book an appointment'")
if user_input:
    render_message("user", user_input)

    if app_graph is None:
        answer, agent = "I can't reach the language model because GROQ_API_KEY isn't configured.", "triage"
    else:
        with st.spinner("Routing your message..."):
            try:
                result = app_graph.invoke(
                    {"messages": [HumanMessage(content=user_input)]}, config=config
                )
                last_ai = result["messages"][-1]
                answer = last_ai.content
                agent = last_ai.additional_kwargs.get("agent", "triage")
            except Exception as e:
                answer, agent = f"Sorry, something went wrong: {e}", "triage"

    render_message("assistant", answer, agent)
    st.rerun()
