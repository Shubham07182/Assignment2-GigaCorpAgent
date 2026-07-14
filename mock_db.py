"""
Mock calendar database.

Availability is computed on the fly: fixed business-hours slots for every day,
minus whatever has actually been reserved (stored durably in SQLite so
reservations survive app restarts). This keeps "availability" and
"reservations" always consistent with each other by construction.
"""

import os
import sqlite3
from datetime import datetime
from typing import List, Dict

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "bookings.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

BUSINESS_HOURS = [
    "09:00", "10:00", "11:00", "12:00", "13:00",
    "14:00", "15:00", "16:00", "17:00",
]


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reservations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            email TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(date, time)
        )
        """
    )
    conn.commit()
    return conn


def get_booked_times(date_iso: str) -> List[str]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT time FROM reservations WHERE date = ?", (date_iso,)
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]


def get_available_slots(date_iso: str) -> List[str]:
    weekday = datetime.strptime(date_iso, "%Y-%m-%d").weekday()  # 0=Mon ... 6=Sun
    if weekday >= 5:  # Saturday/Sunday — closed
        return []
    booked = set(get_booked_times(date_iso))
    return [t for t in BUSINESS_HOURS if t not in booked]


def reserve(date_iso: str, time: str, email: str) -> Dict:
    """Attempt to reserve a slot. Re-checks availability at write time to
    guard against a slot being taken between the check and the reservation
    (the 'race condition' the assignment's negotiation requirement implies)."""
    if time not in BUSINESS_HOURS:
        return {"success": False, "reason": f"{time} is outside business hours (09:00-17:00)."}

    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO reservations (date, time, email) VALUES (?, ?, ?)",
            (date_iso, time, email),
        )
        conn.commit()
        return {"success": True}
    except sqlite3.IntegrityError:
        # UNIQUE(date, time) violated -> someone already booked this exact slot
        return {"success": False, "reason": "That slot was just taken."}
    finally:
        conn.close()
