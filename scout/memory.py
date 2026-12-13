"""Long-term memory across runs, using a LangGraph ``Store``.

The checkpointer remembers one run (thread); the Store remembers the *user*
across runs. We keep a small preference record per user:

    namespace ("scout", <user_id>), key "preferences"
    {"currency": "USD", "pay_period": "year", "recent_searches": [...]}

Only preferences the user stated explicitly are saved (a currency they asked
for, not the local default), so memory never silently overrides a request:
an explicit value in a new request always wins.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

PREFS_KEY = "preferences"
MAX_RECENT = 10


def _ns(user_id: str) -> tuple[str, str]:
    return ("scout", user_id or "default")


def load_preferences(store: BaseStore | None, user_id: str) -> dict:
    if store is None:
        return {}
    item = store.get(_ns(user_id), PREFS_KEY)
    return dict(item.value) if item else {}


def save_preferences(store: BaseStore | None, user_id: str, prefs: dict) -> None:
    if store is not None:
        store.put(_ns(user_id), PREFS_KEY, prefs)


def updated_preferences(prefs: dict, *, currency: str | None, pay_period: str | None,
                        role: str, location: str) -> dict:
    out = dict(prefs)
    if currency:
        out["currency"] = currency.upper()
    if pay_period:
        out["pay_period"] = pay_period
    recent = [r for r in out.get("recent_searches", []) if r.get("role") != role or r.get("location") != location]
    recent.insert(0, {"role": role, "location": location,
                      "at": datetime.now(timezone.utc).date().isoformat()})
    out["recent_searches"] = recent[:MAX_RECENT]
    return out


def make_store(path: str | None = None) -> BaseStore:
    """Persistent SQLite store (survives restarts) with in-memory fallback."""
    path = path or os.getenv("SCOUT_MEMORY_DB", ".scout/memory.db")
    try:
        from langgraph.store.sqlite import SqliteStore

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        store = SqliteStore(conn)
        store.setup()
        return store
    except Exception:  # pragma: no cover - sqlite store optional
        return InMemoryStore()
