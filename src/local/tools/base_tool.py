"""BaseTool — abstract base class for all LoCAL2 tools.

Subclasses must set TOOL_NAME, ACTIVITY_SUBJECT, RESULT_SUBJECT class vars and
implement _handle_request(). Override _build_schema() when the schema must be
built dynamically; otherwise add a 'schema:' key to config/<CONFIG_NAME>.yaml.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from abc import abstractmethod
from contextlib import contextmanager
from enum import Enum
from typing import ClassVar, Generator

from local.config_loader import ConfigManager, get_config
from local.participants.participant import Participant
from local.protocol.envelope import MessageEnvelope
from local.protocol.messages import ToolActivity, ToolResult, ToolSchema, ToolTransition
from local.protocol.subjects import TOOL_CANCELLED, TOOL_SCHEMA_REQUEST, TRANSPORT_PROBE
from local.transport.bus_config import PROXY_BACKEND_ADDR, PROXY_FRONTEND_ADDR, make_participant_bus
from local.transport.zmq_pubsub import ZmqPublisher, ZmqSubscriber

logger = logging.getLogger(__name__)


class ToolState(Enum):
    IDLE      = "IDLE"
    EXECUTING = "EXECUTING"
    ERROR     = "ERROR"


class BaseTool(Participant):
    """Abstract base for all LoCAL2 tools.

    Handles the run loop, schema broadcasting, activity event publishing,
    state machine transitions, and thread-safe publishing.

    Class Variables:
        CONFIG_NAME: Config key for this tool's yaml (required by Participant).
        TOOL_NAME: Function name in the OpenAI schema and in activity payloads.
        ACTIVITY_SUBJECT: Bus subject for ``tool.activity.*`` events.
        RESULT_SUBJECT: Bus subject for ``tool.result.*`` events.
    """

    TOOL_NAME:        ClassVar[str]
    ACTIVITY_SUBJECT: ClassVar[str]
    RESULT_SUBJECT:   ClassVar[str]

    def __init__(self, request_subject: str, extra_subjects: list[str] | None = None) -> None:
        subjects = [request_subject, TOOL_SCHEMA_REQUEST] + (extra_subjects or [])
        self._pub, self._sub = make_participant_bus(subjects)
        self._request_subject = request_subject
        self._state = ToolState.IDLE
        self._active_query_id = ""
        self._active_session_id = ""
        self._active_tool_call_id = ""
        self._cancel_lock = threading.Lock()
        self._active_cancel_event = threading.Event()
        self._pending_cancelled: OrderedDict[str, str] = OrderedDict()

    def _build_schema(self) -> dict:
        """Return the OpenAI-compatible function schema for this tool.

        Default: reads from the ``schema:`` key in ``config/<CONFIG_NAME>.yaml``.
        Override when the schema must be built dynamically.
        """
        cfg = get_config(self.CONFIG_NAME) or {}
        schema = cfg.get("schema")
        if schema is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} must implement _build_schema() or "
                f"add a 'schema:' key to config/{self.CONFIG_NAME}.yaml"
            )
        return schema

    @abstractmethod
    def _handle_request(self, envelope: MessageEnvelope) -> None:
        """Handle an incoming tool.call.* envelope.

        Implementations must call _publish_activity("request", ...) before
        executing, then _publish_activity("result", ...) and _publish_result()
        after. Forward envelope.correlation_id to all published envelopes.
        """

    def _publish_result(
        self,
        result: str,
        correlation_id: str | None,
        sources: list | None = None,
    ) -> None:
        self._pub.publish(
            ToolResult(
                tool=self.TOOL_NAME,
                result=result,
                correlation_id=correlation_id or "",
                sources=sources or [],
            ),
            sender_id=self.id,
            metadata={k: v for k, v in {"query_id": self._active_query_id, "session_id": self._active_session_id}.items() if v} or None,
        )

    def _announce_schema(self) -> None:
        cfg = get_config(self.CONFIG_NAME) or {} if self.CONFIG_NAME else {}
        self._pub.publish(
            ToolSchema(
                schema=self._build_schema(),
                critique_rubric_name=cfg.get("critique_rubric_name") or "",
                critique_priority=cfg.get("critique_priority") or 0,
            ),
            sender_id=self.id,
        )

    def _publish_activity(self, event_type: str, data: dict, correlation_id: str | None) -> None:
        self._pub.publish(
            ToolActivity(tool=self.TOOL_NAME, event=event_type, data=data),
            sender_id=self.id,
            correlation_id=correlation_id or "",
            metadata={k: v for k, v in {"query_id": self._active_query_id, "session_id": self._active_session_id}.items() if v} or None,
        )

    def _do_transition(self, action: str, error: str = "", correlation_id: str = "") -> None:
        """Publish a tool.transition event and update internal state.

        The published ``to`` field reflects the logical outcome (ERROR for
        failures). Internal state always resets to IDLE after any action so
        the next request can be handled.
        """
        from_state = self._state
        if action == "REQUEST":
            to_state = ToolState.EXECUTING
        elif action == "RESULT":
            to_state = ToolState.IDLE
        else:
            to_state = ToolState.ERROR

        self._state = ToolState.IDLE if to_state == ToolState.ERROR else to_state

        try:
            self._pub.publish(
                ToolTransition(
                    tool=self.TOOL_NAME,
                    from_state=from_state.value,
                    action=action,
                    to=to_state.value,
                    error=error,
                ),
                sender_id=self.id,
                correlation_id=correlation_id,
                metadata={k: v for k, v in {"query_id": self._active_query_id, "session_id": self._active_session_id}.items() if v} or None,
            )
        except Exception:
            pass

    @contextmanager
    def _thread_publisher(self) -> Generator[ZmqPublisher, None, None]:
        """Yield a ZmqPublisher safe to use from a daemon thread.

        ZMQ sockets are not thread-safe. This creates a dedicated publisher
        and waits 100ms for the async connect() to establish before yielding
        (slow-joiner fix). Always closes the publisher on exit.
        """
        pub = ZmqPublisher(PROXY_FRONTEND_ADDR, bind=False)
        time.sleep(0.1)
        try:
            yield pub
        finally:
            pub.close()

    def _handle_extra(self, envelope: MessageEnvelope) -> None:
        """Handle extra subscribed subjects. Override in subclasses."""

    def _handle_tool_cancelled(self, envelope: MessageEnvelope) -> None:
        payload = envelope.payload
        if payload.get("tool") != self.TOOL_NAME:
            return
        tool_call_id = str(payload.get("tool_call_id") or envelope.correlation_id or "")
        query_id = str(payload.get("query_id") or envelope.metadata.get("query_id", ""))
        if not tool_call_id:
            return
        with self._cancel_lock:
            if (
                tool_call_id == self._active_tool_call_id
                and query_id == self._active_query_id
            ):
                self._active_cancel_event.set()
                return
            self._pending_cancelled[tool_call_id] = query_id
            self._pending_cancelled.move_to_end(tool_call_id)
            while len(self._pending_cancelled) > 128:
                self._pending_cancelled.popitem(last=False)

    def _start_cancellation_listener(self) -> bool:
        ready_event = threading.Event()
        failed_event = threading.Event()
        threading.Thread(
            target=self._listen_for_cancellations,
            args=(ready_event, failed_event),
            name=f"{self.id}-cancellations",
            daemon=True,
        ).start()
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if ready_event.wait(0.1):
                return True
            if failed_event.is_set():
                return False
        return False

    def _listen_for_cancellations(
        self,
        ready_event: threading.Event,
        failed_event: threading.Event,
    ) -> None:
        sub = None
        try:
            sub = ZmqSubscriber(
                PROXY_BACKEND_ADDR,
                subscriptions=[TOOL_CANCELLED, TRANSPORT_PROBE],
                bind=False,
            )
            with self._thread_publisher() as publisher:
                probe_id = uuid.uuid4().hex
                probe = MessageEnvelope.create(
                    message_type="transport_probe",
                    subject=TRANSPORT_PROBE,
                    sender_id=self.id,
                    payload={},
                    correlation_id=probe_id,
                )
                ready_deadline = time.monotonic() + 3.0
                while time.monotonic() < ready_deadline and not ready_event.is_set():
                    publisher.publish(probe)
                    message = sub.receive_with_timeout(100)
                    if message is None:
                        continue
                    if message.subject == TRANSPORT_PROBE and message.correlation_id == probe_id:
                        ready_event.set()
                    elif message.subject == TOOL_CANCELLED:
                        self._handle_tool_cancelled(message)
                if not ready_event.is_set():
                    logger.error("%s: tool cancellation subscription probe timed out", self.id)
                    failed_event.set()
                    return
                while True:
                    message = sub.receive_with_timeout(200)
                    if message is not None and message.subject == TOOL_CANCELLED:
                        self._handle_tool_cancelled(message)
        except Exception:
            logger.exception("%s: tool cancellation listener failed", self.id)
            failed_event.set()
        finally:
            if sub is not None:
                sub.close()

    def run(self) -> None:
        if not self._start_cancellation_listener():
            logger.error("%s: refusing to advertise tool without a working cancellation channel", self.id)
            return
        try:
            self._announce_schema()
        except Exception as exc:
            logger.exception("%s: failed to announce tool schema; tool is unavailable: %s", self.id, exc)
        else:
            logger.info("%s ready", self.id)
        while True:
            try:
                envelope = self._sub.receive()
            except Exception as exc:
                logger.error("%s: receive error: %s", self.__class__.__name__, exc)
                continue
            if envelope.subject == TOOL_SCHEMA_REQUEST:
                if self.CONFIG_NAME:
                    ConfigManager.invalidate(self.CONFIG_NAME)
                try:
                    self._announce_schema()
                except Exception as exc:
                    logger.exception("%s: failed to refresh tool schema: %s", self.id, exc)
            elif envelope.subject == self._request_subject:
                cid = envelope.correlation_id or ""
                with self._cancel_lock:
                    self._active_query_id = str(
                        envelope.payload.get("query_id")
                        or envelope.metadata.get("query_id", "")
                    )
                    self._active_session_id = str(
                        envelope.payload.get("session_id")
                        or envelope.metadata.get("session_id", "")
                    )
                    self._active_tool_call_id = cid
                    self._active_cancel_event = threading.Event()
                    if cid in self._pending_cancelled:
                        pending_query_id = self._pending_cancelled.pop(cid)
                        if pending_query_id == self._active_query_id:
                            self._active_cancel_event.set()
                self._do_transition("REQUEST", correlation_id=cid)
                try:
                    self._handle_request(envelope)
                    self._do_transition("RESULT", correlation_id=cid)
                except Exception as exc:
                    logger.exception("%s: handler error", self.__class__.__name__)
                    # Always complete the synchronous dispatcher contract. A state
                    # transition alone is invisible to ToolDispatcher, which waits
                    # exclusively for tool.result.*.
                    try:
                        self._publish_result(f"[error: {self.TOOL_NAME} failed: {exc}]", cid)
                    except Exception:
                        logger.exception("%s: failed to publish error result", self.__class__.__name__)
                    self._do_transition("ERROR", error=str(exc), correlation_id=cid)
                finally:
                    with self._cancel_lock:
                        self._active_query_id = ""
                        self._active_session_id = ""
                        self._active_tool_call_id = ""
                        self._active_cancel_event = threading.Event()
            else:
                try:
                    self._handle_extra(envelope)
                except Exception:
                    logger.exception(
                        "%s: extra-event handler failed for %s",
                        self.__class__.__name__,
                        envelope.subject,
                    )
