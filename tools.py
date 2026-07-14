"""
The three required tools for the Booking Specialist. Each is a plain,
functional Python call (mocked but real: real SQLite writes, real outbound
HTTP request) rather than an LLM-invoked tool-call, so the control flow of
booking a slot is deterministic and testable rather than dependent on an LLM
deciding when/whether to call a tool.
"""

import os
import requests
from typing import Dict

import mock_db

# Point this at your own webhook.site or Pipedream URL to see real mock
# notifications arrive. Defaults to httpbin.org, a public echo endpoint, so
# the tool is still genuinely functional (real HTTP POST, real response) even
# with zero configuration.
WEBHOOK_URL = os.getenv("BOOKING_WEBHOOK_URL", "https://httpbin.org/post")


def check_availability(date: str) -> Dict:
    """Check which time slots are free on a given YYYY-MM-DD date."""
    slots = mock_db.get_available_slots(date)
    return {"date": date, "available_slots": slots}


def reserve_slot(date: str, time: str, email: str) -> Dict:
    """Attempt to reserve a specific date/time for an email. Returns
    {"success": True} or {"success": False, "reason": "..."}"""
    return mock_db.reserve(date, time, email)


def send_booking_notification(email: str, details: Dict) -> Dict:
    """Simulate sending a confirmation email/WhatsApp message via a mock
    webhook. Performs a real HTTP POST so failures are genuine, not faked."""
    payload = {
        "to": email,
        "subject": "GigaCorp Appointment Confirmation",
        "details": details,
    }
    try:
        resp = requests.post(WEBHOOK_URL, json=payload, timeout=8)
        return {"success": resp.ok, "status_code": resp.status_code}
    except requests.RequestException as e:
        return {"success": False, "reason": str(e)}
