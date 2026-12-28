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

import logging
import threading
import time
import uuid
from typing import Iterator, Optional

from local.protocol.envelope import MessageEnvelope
from local.protocol.subjects import CRITIQUE, QUERY_CANCELLED, QUERY_RECEIVED, RESPONSE_GENERATION, TRANSPORT_PROBE
from local.protocol.subject_groups import SESSION_OBSERVE
from local.transport.bus_config import PROXY_BACKEND_ADDR
from local.transport.zmq_pubsub import ZmqPublisher, ZmqSubscriber

logger = logging.getLogger(__name__)

# Compatibility name for the canonical active-turn subscription group.
OBSERVE = SESSION_OBSERVE

# Extended trail — waits for Prometheus to finish.
_CRITIQUE_TRAIL_SECONDS = 90.0
_SUBSCRIPTION_PROBE_TIMEOUT_SECONDS = 3.0
_SUBSCRIPTION_PROBE_INTERVAL_MS = 100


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
        deadline = time.monotonic() + max(0.0, float(timeout))
        if deadline <= time.monotonic():
            yield MessageEnvelope.create(
                message_type="response", subject=RESPONSE_GENERATION,
                sender_id="local-session",
                payload={"answer": f"[error: Request timed out after {timeout:g}s before dispatch.]",
                         "thinking": "", "tool_calls": [], "session_id": self.session_id,
                         "query_id": query_id, "error": True},
                correlation_id=query_id,
                metadata={"session_id": self.session_id, "user_id": self.user_id},
            )
            return
        payload: dict = {
            "query": query,
            "session_id": self.session_id,
            "query_id": query_id,
            "user_id": self.user_id,
            "deadline": deadline,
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
        sub = None
        response_received = False
        query_published = False
        try:
            sub = ZmqSubscriber(PROXY_BACKEND_ADDR, subscriptions=OBSERVE, bind=False)
            # PUB/SUB subscriptions propagate asynchronously through the XPUB/XSUB
            # proxy. Echo a probe (subscribed last) before publishing the query so
            # all response subscriptions are active before the first result arrives.
            probe = MessageEnvelope.create(
                message_type="transport_probe",
                subject=TRANSPORT_PROBE,
                sender_id="local-session",
                payload={"session_id": self.session_id},
                correlation_id=query_id,
                metadata={"session_id": self.session_id, "user_id": self.user_id},
            )
            ready_deadline = min(deadline, time.monotonic() + _SUBSCRIPTION_PROBE_TIMEOUT_SECONDS)
            subscription_ready = False
            while (
                time.monotonic() < ready_deadline
                and (cancel_event is None or not cancel_event.is_set())
            ):
                self._publisher.publish(probe)
                remaining_ms = max(1, int((ready_deadline - time.monotonic()) * 1000))
                probe_reply = sub.receive_with_timeout(
                    min(_SUBSCRIPTION_PROBE_INTERVAL_MS, remaining_ms)
                )
                if cancel_event is not None and cancel_event.is_set():
                    return
                if (
                    probe_reply is not None
                    and probe_reply.subject == TRANSPORT_PROBE
                    and probe_reply.correlation_id == query_id
                ):
                    subscription_ready = True
                    break

            if cancel_event is not None and cancel_event.is_set():
                return
            if not subscription_ready:
                if time.monotonic() >= deadline:
                    yield MessageEnvelope.create(
                        message_type="response", subject=RESPONSE_GENERATION,
                        sender_id="local-session",
                        payload={"answer": f"[error: Request timed out after {timeout:g}s during subscription setup.]",
                                 "thinking": "", "tool_calls": [], "session_id": self.session_id,
                                 "query_id": query_id, "error": True},
                        correlation_id=query_id,
                        metadata={"session_id": self.session_id, "user_id": self.user_id},
                    )
                    return
                yield MessageEnvelope.create(
                    message_type="response",
                    subject=RESPONSE_GENERATION,
                    sender_id="local-session",
                    payload={
                        "answer": (
                            "[error: Could not establish the ZeroMQ event subscription; "
                            "the query was not sent. Please retry.]"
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
                return

            if time.monotonic() >= deadline:
                yield MessageEnvelope.create(
                    message_type="response", subject=RESPONSE_GENERATION,
                    sender_id="local-session",
                    payload={"answer": f"[error: Request timed out after {timeout:g}s before dispatch.]",
                             "thinking": "", "tool_calls": [], "session_id": self.session_id,
                             "query_id": query_id, "error": True},
                    correlation_id=query_id,
                    metadata={"session_id": self.session_id, "user_id": self.user_id},
                )
                return
            self._publisher.publish(envelope)
            query_published = True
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
                    # CriticAgent intentionally skips failed generations, so
                    # there can be no critique event to wait for on this path.
                    if msg.payload.get("error"):
                        return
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
        except Exception:
            logger.exception("LoCALSession: transport failed for query %s", query_id)
            if not response_received and (cancel_event is None or not cancel_event.is_set()):
                yield MessageEnvelope.create(
                    message_type="response",
                    subject=RESPONSE_GENERATION,
                    sender_id="local-session",
                    payload={
                        "answer": (
                            "[error: Could not communicate with local agents over ZeroMQ. "
                            "Check that the local services and proxy are running, then retry.]"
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
            if query_published and not response_received:
                try:
                    self._publisher.publish(MessageEnvelope.create(
                        message_type="query_cancelled", subject=QUERY_CANCELLED,
                        sender_id="local-session",
                        payload={"query_id": query_id, "session_id": self.session_id},
                        correlation_id=query_id,
                        metadata={"session_id": self.session_id, "user_id": self.user_id},
                    ))
                except Exception:
                    logger.warning("LoCALSession: failed to publish cancellation for query %s", query_id, exc_info=True)
            if sub is not None:
                try:
                    sub.close()
                except Exception:
                    logger.warning("LoCALSession: failed to close event subscriber", exc_info=True)
