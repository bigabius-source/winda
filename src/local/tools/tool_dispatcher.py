"""ToolDispatcher — synchronous bus I/O helper for tool call dispatch.

Owned by GeneratorAgent. Handles subscribe-before-publish ordering,
correlation_id matching, timeout, and tool name normalization.
State transitions are the caller's responsibility.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid

from local.participants.participant import Participant
from local.protocol.envelope import MessageEnvelope
from local.protocol.messages import ToolCall
from local.protocol.subjects import TOOL_CANCELLED
from local.transport.bus_config import PROXY_BACKEND_ADDR, PROXY_FRONTEND_ADDR
from local.transport.zmq_pubsub import ZmqPublisher, ZmqSubscriber

logger = logging.getLogger(__name__)


def normalize_tool_name(name: str, schemas: list) -> str:
    """Normalize a tool name using registered schemas and explicit aliases."""
    registered = {
        s.get("function", {}).get("name")
        for s in schemas
        if s.get("function", {}).get("name")
    }
    normalized = name.strip().lower()
    for registered_name in registered:
        if normalized == registered_name.lower():
            return registered_name

    # Only explicit aliases are safe. Substring matching can silently map
    # a hallucinated short name (for example "web") to the wrong tool.
    aliases = {
        "google_search": "web_search",
        "search_web": "web_search",
        "fetch_web": "web_fetch",
    }
    alias = aliases.get(normalized)
    if alias in registered:
        logger.warning("ToolDispatcher: normalizing tool name %r → %r", name, alias)
        return alias
    return name


class ToolDispatcher(Participant):
    """Synchronous bus helper for dispatching tool calls mid-generation.

    Has its own ZmqPublisher and a persistent ZmqSubscriber on tool.result.*.
    No run loop — called on-demand by the generator.
    """

    CONFIG_NAME = "tool_dispatcher"

    def __init__(self, tool_timeout: float) -> None:
        """Initialize the ToolDispatcher.

        Args:
            tool_timeout: Seconds to wait for a tool.result.* response before
                declaring a timeout.
        """
        self._tool_timeout = tool_timeout
        self._last_sources: list = []
        self._pub = ZmqPublisher(PROXY_FRONTEND_ADDR, bind=False)
        self._result_sub = ZmqSubscriber(PROXY_BACKEND_ADDR, subscriptions=["tool.result."])

    def execute(
        self,
        name: str,
        args: dict,
        correlation_id: str,
        schemas: list,
        user_id: str = "default",
        timeout: float | None = None,
        session_id: str = "",
        deadline: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, bool]:
        """Dispatch a tool call and block for the result.

        Publishes tool.call.<name> and polls the persistent result subscriber
        until this invocation's unique ID matches or the effective per-call timeout expires.

        Args:
            name: Tool function name; normalized via _normalize() first.
            args: Tool arguments dict from the model's tool call.
            correlation_id: Parent query ID retained for API compatibility; each tool call gets a fresh internal ID.
            schemas: Current tool schema list; used for name normalization.
            timeout: Optional per-tool timeout override in seconds.
            session_id: Conversation ID propagated to tool activity events.
            deadline: Optional monotonic deadline shared by the whole request.
            cancel_event: Set when the client cancels this request.

        Returns:
            (result, timed_out): result is the tool output string;
            timed_out is True if no matching response arrived in time.
        """
        name = self._normalize(name, schemas)
        if cancel_event is not None and cancel_event.is_set():
            return f"[error: tool {name!r} cancelled by the client]", True

        effective_timeout = self._tool_timeout if timeout is None else max(0.1, float(timeout))
        call_deadline = time.monotonic() + effective_timeout
        if deadline is not None:
            call_deadline = min(call_deadline, deadline)
        effective_timeout = max(0.0, call_deadline - time.monotonic())
        if effective_timeout <= 0:
            logger.warning("ToolDispatcher: tool %r skipped because request deadline expired", name)
            return f"[error: tool {name!r} skipped because the request deadline expired]", True

        # A correlation ID identifies one tool invocation, not the whole user turn.
        # This prevents a late result from an earlier tool call being mistaken for
        # the result of the next tool call in the same generation.
        tool_call_id = uuid.uuid4().hex
        self._last_sources = []
        if cancel_event is not None and cancel_event.is_set():
            return f"[error: tool {name!r} cancelled by the client]", True
        self._pub.publish(
            ToolCall(tool=name, args=args, correlation_id=tool_call_id, query_id=correlation_id),
            sender_id=self.id,
            correlation_id=tool_call_id,
            user_id=user_id,
            metadata={k: v for k, v in {"query_id": correlation_id, "session_id": session_id}.items() if v},
        )
        while time.monotonic() < call_deadline and (cancel_event is None or not cancel_event.is_set()):
            remaining_ms = min(200, max(1, int((call_deadline - time.monotonic()) * 1000)))
            msg = self._result_sub.receive_with_timeout(remaining_ms)
            if msg is None:
                break
            if msg.correlation_id == tool_call_id:
                self._last_sources = msg.payload.get("sources") or []
                return msg.payload.get("result", ""), False
            # Unrelated and late results are discarded. They cannot safely be
            # replayed because every invocation has its own unique ID.

        cancelled = cancel_event is not None and cancel_event.is_set()
        reason = "client_cancelled" if cancelled else "timeout"
        try:
            self._pub.publish(MessageEnvelope.create(
                message_type="tool_cancelled",
                subject=TOOL_CANCELLED,
                sender_id=self.id,
                payload={
                    "tool": name,
                    "tool_call_id": tool_call_id,
                    "query_id": correlation_id,
                    "session_id": session_id,
                    "reason": reason,
                },
                correlation_id=tool_call_id,
                metadata={
                    key: value
                    for key, value in {"query_id": correlation_id, "session_id": session_id}.items()
                    if value
                },
            ))
        except Exception:
            logger.warning("ToolDispatcher: failed to cancel tool %r call %s", name, tool_call_id, exc_info=True)
        if cancelled:
            return f"[error: tool {name!r} cancelled by the client]", True
        logger.warning("ToolDispatcher: tool %r timed out after %.1fs", name, effective_timeout)
        return f"[error: tool {name!r} timed out after {effective_timeout:.1f}s without a result]", True

    def _normalize(self, name: str, schemas: list) -> str:
        """Map hallucinated or variant tool names to registered schema names."""
        return normalize_tool_name(name, schemas)
