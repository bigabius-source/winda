"""Session-scoped conversation history for multi-turn Ollama chat calls.

History is stored as a messages array in Ollama chat format.
Callers must strip thinking tokens before storing — either pass clean text
to append_turn() or pass pre-cleaned dicts to append_messages().

Persistence: sessions are written to .conversation_history.json on every
append so history survives process restarts. The file is loaded at startup.

Storage format:
  {session_id: {messages: [...], started_at: float, last_active: float, title: str}}

Old format ({session_id: [messages]}) is auto-migrated on load.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
import logging
import os
import time
from collections import OrderedDict
from functools import wraps
import threading
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _synchronized(method):
    """Serialize access to the in-memory history and its JSON persistence."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper

_MAX_SESSIONS = 50
_MAX_TURNS_PER_SESSION = 20
_MAX_CONTEXT_BISCUITS_PER_SESSION = _MAX_TURNS_PER_SESSION


def _derive_title(messages: list[dict]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            text = msg.get("content") or ""
            return text[:60].strip()
    return "(no title)"


def _trim_history(messages: list[dict]) -> list[dict]:
    """Trim whole user turns, never splitting assistant tool calls from results."""
    if not messages:
        return []

    first_user = next(
        (i for i, msg in enumerate(messages) if msg.get("role") == "user"),
        None,
    )
    if first_user is None:
        # Keep a compacted summary if present, but discard orphaned tool messages.
        return [
            msg for msg in messages
            if msg.get("role") == "system"
            or (msg.get("role") == "assistant" and not msg.get("tool_calls"))
        ]

    # Preserve a system prompt or compaction summary, but never retain orphaned
    # tool results that may have been left by older versions of the truncation.
    prefix = [
        msg for msg in messages[:first_user]
        if msg.get("role") == "system"
        or (msg.get("role") == "assistant" and not msg.get("tool_calls"))
    ]
    body = messages[first_user:]
    user_turns = [
        i for i, msg in enumerate(body)
        if msg.get("role") == "user"
    ]
    if len(user_turns) > _MAX_TURNS_PER_SESSION:
        body = body[user_turns[-_MAX_TURNS_PER_SESSION]:]
    return prefix + body


class ConversationService:
    """Session-scoped conversation history store.

    Stores messages in Ollama chat format (``{role, content}``). Persists to
    ``.conversation_history.json`` on every write so history survives process
    restarts.

    Caps: ``_MAX_SESSIONS`` (50) total sessions; ``_MAX_TURNS_PER_SESSION``
    (20 user+assistant pairs) per session. Oldest entries are evicted when
    caps are reached.
    """

    def __init__(self, persist_path: str | None = None) -> None:
        """Initialize and load any existing history from disk.

        Args:
            persist_path: Path to the JSON persistence file. Pass
                ``":memory:"`` to disable disk I/O entirely (used in tests).
                Defaults to ``.conversation_history.json`` in the working dir.
        """
        self._lock = threading.RLock()
        self._operation_locks: dict[str, threading.Lock] = {}
        # Includes both the holder and threads waiting to enter each lock.
        # A lock must not be replaced while any caller still holds a reference.
        self._operation_lock_users: dict[str, int] = {}
        self._revision_counter = 0
        self._revisions: dict[str, int] = {}
        self._sessions: OrderedDict[str, dict] = OrderedDict()
        self._biscuits: dict[str, OrderedDict[str, dict]] = {}  # session_id → {query_id → biscuit}
        # ":memory:" sentinel disables disk I/O (useful in tests).
        if persist_path == ":memory:":
            self._persist_path = None
        elif persist_path is not None:
            self._persist_path = Path(persist_path).expanduser()
        else:
            from local.data_dir import get_data_dir

            # Preserve the old CWD/repository file when present; otherwise use
            # the stable per-user data directory so launches from other folders
            # continue to see the same conversation history.
            legacy_candidates = [
                Path.cwd() / ".conversation_history.json",
                Path(__file__).resolve().parents[3] / ".conversation_history.json",
            ]
            self._persist_path = next(
                (candidate for candidate in legacy_candidates if candidate.is_file()),
                get_data_dir() / ".conversation_history.json",
            )
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._persist_path is None or not self._persist_path.exists():
            return
        try:
            with open(self._persist_path, encoding="utf-8") as f:
                data = json.load(f)
            now = time.time()
            for sid, value in data.items():
                if isinstance(value, list):
                    # Migrate old format: {session_id: [messages]}
                    self._sessions[sid] = {
                        "messages": value,
                        "started_at": now,
                        "last_active": now,
                        "title": _derive_title(value),
                    }
                else:
                    self._sessions[sid] = value
            for sid, entry in self._sessions.items():
                if isinstance(entry, dict):
                    entry.setdefault("transcript", list(entry.get("messages", [])))
                self._revisions[sid] = self._next_revision()
            # Enforce session cap on load
            while len(self._sessions) > _MAX_SESSIONS:
                evicted_sid, _ = self._sessions.popitem(last=False)
                self._revisions.pop(evicted_sid, None)
            logger.debug("ConversationService: loaded %d sessions from %s", len(self._sessions), self._persist_path)
        except Exception as exc:
            logger.warning("ConversationService: could not load history: %s", exc)

    def _save(self) -> None:
        if self._persist_path is None:
            return
        try:
            tmp = str(self._persist_path) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(dict(self._sessions), f)
            os.replace(tmp, self._persist_path)
        except Exception as exc:
            logger.warning("ConversationService: could not save history: %s", exc)

    def _next_revision(self) -> int:
        self._revision_counter += 1
        return self._revision_counter

    def _ensure_session(self, session_id: str, user_id: str = "default") -> dict:
        if session_id not in self._sessions:
            if len(self._sessions) >= _MAX_SESSIONS:
                evicted_session_id, _ = self._sessions.popitem(last=False)
                self._revisions.pop(evicted_session_id, None)
                self._biscuits.pop(evicted_session_id, None)
                old_lock = self._operation_locks.get(evicted_session_id)
                if (
                    self._operation_lock_users.get(evicted_session_id, 0) == 0
                    and (old_lock is None or not old_lock.locked())
                ):
                    self._operation_locks.pop(evicted_session_id, None)
            self._sessions[session_id] = {
                "messages": [],
                "transcript": [],
                "user_id": user_id,
                "started_at": time.time(),
                "last_active": time.time(),
                "title": "",
                "token_count": 0,
            }
            self._revisions[session_id] = self._next_revision()
        return self._sessions[session_id]

    @contextmanager
    def session_operation(self, session_id: str | None):
        """Serialize generation and compaction for one session, not all sessions."""
        if not session_id:
            yield
            return
        with self._lock:
            operation_lock = self._operation_locks.setdefault(session_id, threading.Lock())
            self._operation_lock_users[session_id] = (
                self._operation_lock_users.get(session_id, 0) + 1
            )
        try:
            with operation_lock:
                yield
        finally:
            with self._lock:
                remaining_users = self._operation_lock_users.get(session_id, 1) - 1
                if remaining_users > 0:
                    self._operation_lock_users[session_id] = remaining_users
                else:
                    self._operation_lock_users.pop(session_id, None)
                    # A deleted/evicted session's lock is retired only after
                    # every holder and waiter has left the shared lock.
                    if (
                        session_id not in self._sessions
                        and self._operation_locks.get(session_id) is operation_lock
                    ):
                        self._operation_locks.pop(session_id, None)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @_synchronized
    def has_session(self, session_id: str | None) -> bool:
        """Return whether a session exists without creating or touching it."""
        return bool(session_id and session_id in self._sessions)

    @_synchronized
    def get_transcript(self, session_id: str | None) -> list[dict]:
        """Return the user-visible conversation, independent of model compaction."""
        if not session_id:
            return []
        entry = self._sessions.get(session_id)
        if not entry:
            return []
        messages = entry.get("transcript")
        if messages is None:
            messages = entry.get("messages", [])
        return [dict(message) for message in messages]

    @_synchronized
    def get_history(self, session_id: str | None) -> list[dict]:
        """Return a copy of the messages array for session_id, or [] if unknown."""
        if not session_id:
            return []
        entry = self._sessions.get(session_id)
        if not entry:
            return []
        self._sessions.move_to_end(session_id)
        return [dict(msg) for msg in entry["messages"]]

    @_synchronized
    def append_turn(self, session_id: str | None, user: str, assistant: str, user_id: str = "default") -> None:
        """Append a user+assistant exchange to session history."""
        if not session_id:
            return
        entry = self._ensure_session(session_id, user_id)
        msgs = entry["messages"]
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": assistant})
        entry["messages"] = _trim_history(msgs)
        transcript = entry.setdefault("transcript", list(msgs[:-2]))
        transcript.extend([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}])
        entry["transcript"] = _trim_history(transcript)
        self._revisions[session_id] = self._next_revision()
        if not entry["title"]:
            entry["title"] = user[:60].strip()
        entry["last_active"] = time.time()
        self._sessions.move_to_end(session_id)
        self._save()

    @_synchronized
    def append_messages(self, session_id: str | None, messages: list[dict], user_id: str = "default") -> None:
        """Append a pre-cleaned list of messages (user/assistant/tool) to session history."""
        if not session_id or not messages:
            return
        entry = self._ensure_session(session_id, user_id)
        msgs = entry["messages"]
        msgs.extend(messages)
        entry["messages"] = _trim_history(msgs)
        transcript = entry.setdefault("transcript", list(msgs[:-len(messages)]))
        transcript.extend(dict(message) for message in messages)
        entry["transcript"] = _trim_history(transcript)
        self._revisions[session_id] = self._next_revision()
        if not entry["title"]:
            entry["title"] = _derive_title(entry["messages"])
        entry["last_active"] = time.time()
        self._sessions.move_to_end(session_id)
        self._save()

    @_synchronized
    def list_sessions(self, user_id: Optional[str] = None) -> list[dict]:
        """Return session metadata sorted by last_active descending.

        Each item: {session_id, title, message_count, started_at, last_active}

        Args:
            user_id: When provided, return only sessions owned by this user.
        """
        result = []
        for sid, entry in self._sessions.items():
            if user_id and entry.get("user_id", "default") != user_id:
                continue
            result.append({
                "session_id": sid,
                "title": entry.get("title") or "(no title)",
                "message_count": len(entry.get("transcript", entry.get("messages", []))),
                "started_at": entry.get("started_at", 0.0),
                "last_active": entry.get("last_active", 0.0),
            })
        result.sort(key=lambda x: x["last_active"], reverse=True)
        return result

    def delete_session(self, session_id: str) -> None:
        """Wait for active work to finish before removing a session."""
        with self.session_operation(session_id):
            self._delete_session_locked(session_id)

    @_synchronized
    def _delete_session_locked(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._revisions.pop(session_id, None)
        self._biscuits.pop(session_id, None)
        # session_operation retires the lock after its final holder/waiter exits.
        self._save()

    @_synchronized
    def set_token_count(self, session_id: str | None, count: int) -> None:
        """Store the prompt_eval_count from the last Ollama generation turn."""
        if not session_id:
            return
        entry = self._sessions.get(session_id)
        if entry is not None:
            entry["token_count"] = count
            self._revisions[session_id] = self._next_revision()
            self._save()

    @_synchronized
    def get_token_count(self, session_id: str | None) -> int:
        """Return the last stored token count for a session, or 0 if unknown."""
        if not session_id:
            return 0
        entry = self._sessions.get(session_id)
        if entry is None:
            return 0
        return entry.get("token_count", 0)

    @_synchronized
    def get_history_snapshot(self, session_id: str | None) -> tuple[list[dict], int]:
        """Return a history copy and its revision for optimistic compaction."""
        if not session_id or session_id not in self._sessions:
            return [], -1
        entry = self._sessions[session_id]
        return [dict(msg) for msg in entry["messages"]], self._revisions[session_id]

    @_synchronized
    def replace_messages_if_revision(
        self,
        session_id: str | None,
        messages: list[dict],
        expected_revision: int,
        token_count: int | None = None,
    ) -> bool:
        """Replace history only if no write occurred since its snapshot."""
        if not session_id or session_id not in self._sessions:
            return False
        if self._revisions.get(session_id) != expected_revision:
            return False
        entry = self._sessions[session_id]
        entry["messages"] = [dict(msg) for msg in messages]
        entry["last_active"] = time.time()
        if token_count is not None:
            entry["token_count"] = token_count
        self._revisions[session_id] = self._next_revision()
        self._sessions.move_to_end(session_id)
        self._save()
        return True

    @_synchronized
    def replace_messages(self, session_id: str | None, messages: list[dict]) -> None:
        """Atomically replace the message list for a session (used by compaction)."""
        if not session_id:
            return
        entry = self._ensure_session(session_id)
        entry["messages"] = list(messages)
        self._revisions[session_id] = self._next_revision()
        entry["last_active"] = time.time()
        self._sessions.move_to_end(session_id)
        self._save()

    def clear(self, session_id: str | None) -> None:
        """Wait for active session work, then remove all history for the session."""
        if session_id:
            with self.session_operation(session_id):
                self._clear_session_locked(session_id)

    @_synchronized
    def _clear_session_locked(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._revisions.pop(session_id, None)
        self._biscuits.pop(session_id, None)
        # session_operation retires the lock after its final holder/waiter exits.
        self._save()

    # ------------------------------------------------------------------
    # Context biscuit — per-turn provenance (capsules, persona)
    # ------------------------------------------------------------------

    @_synchronized
    def write_context_biscuit(self, query_id: str, biscuit: dict, session_id: str = "") -> None:
        """Store context metadata for a query turn.

        In-memory only (ephemeral across restarts) — used for UI transparency.

        Args:
            query_id: The query's ID, matches ResponseGeneration.query_id.
            biscuit: Dict with keys ``capsules`` (list) and ``persona`` (str|None).
            session_id: Session the turn belongs to. Falls back to ``""`` bucket.
        """
        session_biscuits = self._biscuits.setdefault(session_id, OrderedDict())
        session_biscuits[query_id] = biscuit
        session_biscuits.move_to_end(query_id)
        while len(session_biscuits) > _MAX_CONTEXT_BISCUITS_PER_SESSION:
            session_biscuits.popitem(last=False)

    @_synchronized
    def get_context_biscuit(self, query_id: str, session_id: str = "") -> dict | None:
        """Return the context biscuit for query_id within session_id, or None."""
        return self._biscuits.get(session_id, {}).get(query_id)

    @_synchronized
    def get_context_log(self, session_id: str) -> dict[str, dict]:
        """Return all context biscuits for a session, keyed by query_id."""
        return dict(self._biscuits.get(session_id, {}))
