"""LoCALSession — bus I/O core for query submission and event streaming.

All adapters (HTTP API, Qt UI) delegate bus interaction here.
Each adapter owns its I/O protocol; LoCALSession owns the bus contract.

Usage::

    session = LoCALSession(publisher, session_id="...")
    for envelope in session.stream(query):
        if envelope.subject == RESPONSE_GENERATION:
            answer = envelope.payload["answer"]
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Iterator, Optional

from local.protocol.envelope import MessageEnvelope
from local.protocol.subjects import CRITIQUE, QUERY_RECEIVED, RESPONSE_GENERATION
from local.protocol.subject_groups import SESSION_OBSERVE
from local.transport.bus_config import PROXY_BACKEND_ADDR
from local.transport.zmq_pubsub import ZmqPublisher, ZmqSubscriber

# Compatibility name for the canonical active-turn subscription group.
OBSERVE = SESSION_OBSERVE

# Extended trail — waits for Prometheus to finish.
_CRITIQUE_TRAIL_SECONDS = 90.0


class LoCALSession:
    """Bus I/O session — one instance per active client connection.

    The caller supplies the publisher so multiple sessions can share a
    single bound socket. LoCALSession never binds a port.
    """

    def __init__(
        self,
        publisher: ZmqPublisher,
        session_id: Optional[str] = None,
        user_id: str = "default",
    ) -> None:
        self.session_id: str = session_id or str(uuid.uuid4())
        self.user_id: str = user_id
        self._publisher = publisher

    def stream(
        self,
        query: str,
        *,
        query_id: Optional[str] = None,
        attachments: Optional[list] = None,
        native: bool = False,
        timeout: float = 180.0,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[MessageEnvelope]:
        """Publish query.received; yield bus events until RESPONSE_GENERATION + trail.

        Terminates after RESPONSE_GENERATION plus a _TRAIL_SECONDS window that
        captures ANSWER_DIALOG and any late-arriving events. Adapters iterate
        with a plain for-loop; no sentinel is needed. A caller may set
        ``cancel_event`` to stop waiting for events after its client disconnects;
        the already-published query continues independently in its agent.
        """
        if cancel_event is not None and cancel_event.is_set():
            return
        query_id = query_id or str(uuid.uuid4())
        payload: dict = {
            "query": query,
            "session_id": self.session_id,
            "query_id": query_id,
            "user_id": self.user_id,
        }
        if attachments:
            payload["attachments"] = attachments
        if native:
            payload["native"] = True
        envelope = MessageEnvelope.create(
            message_type="query",
            subject=QUERY_RECEIVED,
            sender_id="local-session",
            payload=payload,
            correlation_id=query_id,
            metadata={"session_id": self.session_id, "user_id": self.user_id},
        )
        sub = ZmqSubscriber(PROXY_BACKEND_ADDR, subscriptions=OBSERVE, bind=False)
        self._publisher.publish(envelope)
        deadline = time.monotonic() + timeout
        response_received = False
        try:
            while time.monotonic() < deadline and (cancel_event is None or not cancel_event.is_set()):
                msg = sub.receive_with_timeout(200)
                if cancel_event is not None and cancel_event.is_set():
                    return
                if msg is None:
                    continue
                if (
                    msg.correlation_id != query_id
                    and msg.metadata.get("query_id") != query_id
                ):
                    continue
                yield msg
                if msg.subject == RESPONSE_GENERATION:
                    response_received = True
                    trail_deadline = time.monotonic() + _CRITIQUE_TRAIL_SECONDS
                    while time.monotonic() < trail_deadline and (cancel_event is None or not cancel_event.is_set()):
                        trail = sub.receive_with_timeout(200)
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        if trail is not None and (
                            trail.correlation_id == query_id
                            or trail.metadata.get("query_id") == query_id
                        ):
                            yield trail
                            if trail.subject == CRITIQUE:
                                return
                    return
            if not response_received and (cancel_event is None or not cancel_event.is_set()):
                yield MessageEnvelope.create(
                    message_type="response",
                    subject=RESPONSE_GENERATION,
                    sender_id="local-session",
                    payload={
                        "answer": (
                            f"[error: Request timed out after {timeout:g}s while waiting "
                            "for the local agents. Check Ollama and memory service logs.]"
                        ),
                        "thinking": "",
                        "tool_calls": [],
                        "session_id": self.session_id,
                        "query_id": query_id,
                        "error": True,
                    },
                    correlation_id=query_id,
                    metadata={"session_id": self.session_id, "user_id": self.user_id},
                )
        finally:
            sub.close()
