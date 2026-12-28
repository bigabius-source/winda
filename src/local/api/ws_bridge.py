"""ZMQ-to-WebSocket event translation for the LoCAL2 web UI.

Translates raw bus MessageEnvelopes into typed WebSocket event dicts that
the React frontend consumes. Also defines the subject subscription list
for the chat WebSocket endpoint.
"""

from __future__ import annotations

from local.protocol.envelope import MessageEnvelope
from local.protocol.subject_groups import CHAT_NOTIFICATIONS, CHAT_OBSERVE
from local.protocol.subjects import (
    AGENT_TRANSITION,
    CRITIQUE,
    COMPACTION_RESULT,
    GENERATION_THINKING,
    GENERATION_TOKEN,
    LIBRARY_INGEST_COMPLETE,
    LIBRARY_INGEST_STARTED,
    RESPONSE_GENERATION,
    TOOL_ACTIVITY_WEB_SEARCH,
    TOOL_TRANSITION,
    USER_CONTEXT_UPDATED,
)

_TOOL_CALL_PREFIX = "tool.call."
_TOOL_RESULT_PREFIX = "tool.result."


def translate(envelope: MessageEnvelope) -> dict | None:
    """Translate a bus envelope into a typed WebSocket event dict.

    Returns None for subjects the frontend does not consume (e.g.
    QUERY_RECEIVED, ANSWER_DIALOG).

    Args:
        envelope: A bus envelope received by the session subscriber.

    Returns:
        A JSON-serialisable dict with a ``type`` field, or ``None`` to skip.
    """
    subject = envelope.subject
    payload = envelope.payload
    query_id = envelope.metadata.get("query_id") or payload.get("query_id") or envelope.correlation_id
    session_id = payload.get("session_id") or envelope.metadata.get("session_id", "")

    if subject == GENERATION_THINKING:
        return {
            "type": "thinking_chunk",
            "chunk": payload.get("chunk", ""),
            "query_id": query_id,
            "session_id": session_id,
        }

    if subject == GENERATION_TOKEN:
        return {
            "type": "token",
            "chunk": payload.get("chunk", ""),
            "query_id": query_id,
            "session_id": session_id,
        }

    if subject.startswith(_TOOL_CALL_PREFIX):
        tool_name = subject[len(_TOOL_CALL_PREFIX):]
        event_query_id = envelope.metadata.get("query_id") or query_id
        return {
            "type": "tool_start",
            "tool": tool_name,
            "args": payload.get("args", {}),
            "ts": envelope.timestamp_utc,
            "query_id": event_query_id,
            "session_id": session_id,
        }

    if subject.startswith(_TOOL_RESULT_PREFIX):
        tool_name = subject[len(_TOOL_RESULT_PREFIX):]
        event_query_id = envelope.metadata.get("query_id") or query_id
        return {
            "type": "tool_result",
            "tool": tool_name,
            "result": payload.get("result", ""),
            "sources": payload.get("sources", []),
            "ts": envelope.timestamp_utc,
            "query_id": event_query_id,
            "session_id": session_id,
        }

    if subject == TOOL_ACTIVITY_WEB_SEARCH:
        event = payload.get("event", "")
        activity_data = payload.get("data") or {}
        status = activity_data.get("status") or payload.get("status") or event
        if status in {
            "captcha_required", "google_sign_in_required", "google_consent_required",
            "search_resuming", "captcha_timeout",
        }:
            return {
                "type": "search_intervention",
                "status": status,
                "message": activity_data.get("message") or payload.get("message", ""),
                "query_id": envelope.metadata.get("query_id") or query_id,
                "session_id": envelope.metadata.get("session_id", ""),
            }
        return None

    if subject == COMPACTION_RESULT:
        return {
            "type": "compaction_result",
            "session_id": payload.get("session_id", ""),
            "tokens_before": payload.get("tokens_before", 0),
            "tokens_after": payload.get("tokens_after", 0),
            "summary": payload.get("summary", ""),
            "error": payload.get("error", ""),
        }

    if subject == RESPONSE_GENERATION:
        return {
            "type": "response",
            "answer": payload.get("answer", ""),
            "thinking": payload.get("thinking", ""),
            "tool_calls": payload.get("tool_calls", []),
            "session_id": payload.get("session_id", ""),
            "query_id": payload.get("query_id") or query_id,
            "prompt_tokens": payload.get("prompt_tokens", 0),
            "model": payload.get("model", ""),
            "error": bool(payload.get("error", False)),
            "capsules": payload.get("capsules", []),
            "candidates": payload.get("candidates", []),
            "pinned_facts": payload.get("pinned_facts", []),
        }

    if subject == CRITIQUE:
        return {
            "type": "critique",
            "score": payload.get("score"),
            "feedback": payload.get("feedback", ""),
            "rubric_name": payload.get("rubric_name", ""),
            "rubric_text": payload.get("rubric_text", ""),
            "query_id": payload.get("query_id") or query_id,
            "session_id": session_id,
        }

    if subject == LIBRARY_INGEST_STARTED:
        return {
            "type": "library_ingest_started",
            "filename": payload.get("filename", ""),
            "collection": payload.get("collection", ""),
        }

    if subject == TOOL_TRANSITION:
        return {
            "type": "tool_transition",
            "tool": payload.get("tool", ""),
            "from_state": payload.get("from_state", ""),
            "action": payload.get("action", ""),
            "to": payload.get("to", ""),
            "error": payload.get("error", ""),
            "query_id": envelope.metadata.get("query_id") or query_id,
            "session_id": session_id,
        }

    if subject == LIBRARY_INGEST_COMPLETE:
        error = payload.get("error", "")
        return {
            "type": "library_ingested",
            "filename": payload.get("filename", ""),
            "collection": payload.get("collection", ""),
            "chunks": payload.get("chunk_count", 0),
            "error": error,
        }

    if subject == USER_CONTEXT_UPDATED:
        return {
            "type": "context_updated",
            "fact": payload.get("fact", ""),
            "reason": payload.get("reason", ""),
        }

    if subject == AGENT_TRANSITION:
        # Forward generator and memory agent state changes as a live status signal.
        # Other agents (critic, reward, …) are not surfaced in the chat stream.
        agent = payload.get("agent", "")
        to_state = payload.get("to", "")
        if "generator" in agent or "memory" in agent:
            return {
                "type": "agent_state",
                "agent": agent,
                "state": to_state,
                "query_id": query_id,
                "session_id": session_id,
            }
        return None

    return None


def translate_for_session(envelope: MessageEnvelope, session_id: str) -> dict | None:
    """Translate a notification only for the session it belongs to.

    Notifications without a session_id are intentionally global (for example,
    library-ingest progress). Session-scoped notifications are dropped when
    their session does not match the WebSocket connection.
    """
    message = translate(envelope)
    if message is not None and "session_id" in message and message["session_id"] != session_id:
        return None
    return message
