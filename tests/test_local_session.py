"""Tests that LoCALSession accepts tool events correlated to their parent query."""

from collections import deque
import threading

from local.protocol.envelope import MessageEnvelope
from local.protocol.subjects import (
    CRITIQUE,
    QUERY_CANCELLED,
    QUERY_RECEIVED,
    RESPONSE_GENERATION,
    TOOL_RESULT_WEB_SEARCH,
    TRANSPORT_PROBE,
)
from local.session import local_session


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, envelope):
        self.messages.append(envelope)


class FakeSubscriber:
    publisher = None

    def __init__(self, _address, subscriptions, bind=False):
        self.probe_acknowledged = False
        self.messages = deque([
            MessageEnvelope.create(
                message_type="tool_result",
                subject=TOOL_RESULT_WEB_SEARCH,
                sender_id="web_search",
                payload={"result": "found"},
                correlation_id="tool-call-uuid",
                metadata={"query_id": "query-1"},
            ),
            MessageEnvelope.create(
                message_type="response",
                subject=RESPONSE_GENERATION,
                sender_id="generator",
                payload={"query_id": "query-1", "answer": "done"},
                correlation_id="query-1",
            ),
            MessageEnvelope.create(
                message_type="critique",
                subject=CRITIQUE,
                sender_id="critic",
                payload={"query_id": "query-1"},
                correlation_id="query-1",
            ),
        ])

    def receive_with_timeout(self, _timeout_ms):
        if not self.probe_acknowledged and self.publisher is not None:
            probe = next(
                (
                    message for message in reversed(self.publisher.messages)
                    if message.subject == TRANSPORT_PROBE
                ),
                None,
            )
            if probe is not None:
                self.probe_acknowledged = True
                return MessageEnvelope.create(
                    message_type="transport_probe",
                    subject=TRANSPORT_PROBE,
                    sender_id="proxy",
                    payload={},
                    correlation_id=probe.correlation_id,
                )
        return self.messages.popleft() if self.messages else None

    def close(self):
        pass


def _install_fake_bus(monkeypatch):
    publisher = FakePublisher()
    FakeSubscriber.publisher = publisher
    monkeypatch.setattr(local_session, "ZmqSubscriber", FakeSubscriber)
    return publisher


def test_stream_yields_tool_event_with_parent_query_id(monkeypatch):
    publisher = _install_fake_bus(monkeypatch)
    session = local_session.LoCALSession(publisher, session_id="session-1")

    events = list(session.stream("question", query_id="query-1"))

    assert [event.subject for event in events] == [
        TOOL_RESULT_WEB_SEARCH,
        RESPONSE_GENERATION,
        CRITIQUE,
    ]
    assert [message.subject for message in publisher.messages] == [
        TRANSPORT_PROBE,
        QUERY_RECEIVED,
    ]


def test_stream_emits_error_response_when_subscriber_setup_fails(monkeypatch):
    def fail_subscriber(*_args, **_kwargs):
        raise OSError("ZeroMQ proxy unavailable")

    monkeypatch.setattr(local_session, "ZmqSubscriber", fail_subscriber)
    session = local_session.LoCALSession(FakePublisher(), session_id="session-1")

    events = list(session.stream("question", query_id="query-setup-error"))

    assert len(events) == 1
    assert events[0].subject == RESPONSE_GENERATION
    assert events[0].payload["error"] is True
    assert events[0].payload["query_id"] == "query-setup-error"
    assert "ZeroMQ" in events[0].payload["answer"]


def test_stream_emits_error_response_when_query_publish_fails(monkeypatch):
    class FailingPublisher(FakePublisher):
        def publish(self, envelope):
            if envelope.subject == QUERY_RECEIVED:
                raise OSError("publisher socket closed")
            super().publish(envelope)

    publisher = FailingPublisher()
    FakeSubscriber.publisher = publisher
    monkeypatch.setattr(local_session, "ZmqSubscriber", FakeSubscriber)
    session = local_session.LoCALSession(publisher, session_id="session-1")

    events = list(session.stream("question", query_id="query-publish-error"))

    assert len(events) == 1
    assert events[0].subject == RESPONSE_GENERATION
    assert events[0].payload["error"] is True
    assert events[0].payload["query_id"] == "query-publish-error"
    assert "ZeroMQ" in events[0].payload["answer"]
    assert [message.subject for message in publisher.messages] == [TRANSPORT_PROBE]


def test_stream_emits_explicit_timeout_response(monkeypatch):
    publisher = _install_fake_bus(monkeypatch)
    session = local_session.LoCALSession(publisher, session_id="session-1")

    events = list(session.stream("question", query_id="query-timeout", timeout=0))

    assert len(events) == 1
    assert events[0].subject == RESPONSE_GENERATION
    assert events[0].payload["error"] is True
    assert "timed out" in events[0].payload["answer"]


def test_stream_returns_immediately_after_error_response_without_waiting_for_critique(monkeypatch):
    publisher = FakePublisher()

    class ErrorResponseSubscriber:
        def __init__(self, _address, subscriptions, bind=False):
            self.receive_count = 0

        def receive_with_timeout(self, _timeout_ms):
            self.receive_count += 1
            if self.receive_count == 1:
                probe = next(
                    message for message in reversed(publisher.messages)
                    if message.subject == TRANSPORT_PROBE
                )
                return MessageEnvelope.create(
                    message_type="transport_probe",
                    subject=TRANSPORT_PROBE,
                    sender_id="proxy",
                    payload={},
                    correlation_id=probe.correlation_id,
                )
            if self.receive_count == 2:
                return MessageEnvelope.create(
                    message_type="response",
                    subject=RESPONSE_GENERATION,
                    sender_id="generator",
                    payload={
                        "query": "question",
                        "answer": "[error: generation failed]",
                        "query_id": "query-error",
                        "error": True,
                    },
                    correlation_id="query-error",
                )
            return None

        def close(self):
            pass

    subscriber = ErrorResponseSubscriber("unused", [])
    monkeypatch.setattr(local_session, "ZmqSubscriber", lambda *_args, **_kwargs: subscriber)
    monkeypatch.setattr(local_session, "_CRITIQUE_TRAIL_SECONDS", 0.02)
    session = local_session.LoCALSession(publisher, session_id="session-1")

    events = list(session.stream("question", query_id="query-error"))

    assert len(events) == 1
    assert events[0].subject == RESPONSE_GENERATION
    assert events[0].payload["error"] is True
    assert subscriber.receive_count == 2
    assert [message.subject for message in publisher.messages] == [
        TRANSPORT_PROBE,
        QUERY_RECEIVED,
    ]


def test_session_observes_all_chat_tool_events_and_context_updates():
    from local.protocol.subjects import (
        AGENT_TRANSITION,
        TOOL_CALL_REMEMBER_THIS,
        TOOL_CALL_SET_THE_STAGE,
        TOOL_RESULT_REMEMBER_THIS,
        TOOL_RESULT_SET_THE_STAGE,
        USER_CONTEXT_UPDATED,
    )

    assert {
        AGENT_TRANSITION,
        TOOL_CALL_REMEMBER_THIS,
        TOOL_CALL_SET_THE_STAGE,
        TOOL_RESULT_REMEMBER_THIS,
        TOOL_RESULT_SET_THE_STAGE,
        USER_CONTEXT_UPDATED,
        TRANSPORT_PROBE,
    }.issubset(set(local_session.OBSERVE))
    assert local_session.OBSERVE[-1] == TRANSPORT_PROBE



def test_stream_stops_cleanly_when_cancelled(monkeypatch):
    cancel_event = threading.Event()
    subscriber_closed = threading.Event()

    class CancellingSubscriber:
        def __init__(self, _address, subscriptions, bind=False):
            pass

        def receive_with_timeout(self, _timeout_ms):
            cancel_event.set()
            return None

        def close(self):
            subscriber_closed.set()

    monkeypatch.setattr(local_session, "ZmqSubscriber", CancellingSubscriber)
    session = local_session.LoCALSession(FakePublisher(), session_id="session-1")

    events = list(session.stream(
        "question", query_id="query-1", timeout=10, cancel_event=cancel_event
    ))

    assert events == []
    assert subscriber_closed.is_set()


def test_stream_does_not_publish_if_already_cancelled():
    class RecordingPublisher:
        def __init__(self):
            self.published = False

        def publish(self, _envelope):
            self.published = True

    cancel_event = threading.Event()
    cancel_event.set()
    publisher = RecordingPublisher()
    session = local_session.LoCALSession(publisher, session_id="session-1")

    assert list(session.stream("question", cancel_event=cancel_event)) == []
    assert publisher.published is False



def test_stream_waits_for_probe_echo_before_sending_query(monkeypatch):
    publisher = FakePublisher()
    subscriber_closed = threading.Event()

    class DelayedSubscriber:
        def __init__(self, _address, subscriptions, bind=False):
            self.receives = 0

        def receive_with_timeout(self, _timeout_ms):
            self.receives += 1
            if self.receives < 3:
                return None
            probe = next(
                message for message in reversed(publisher.messages)
                if message.subject == TRANSPORT_PROBE
            )
            return MessageEnvelope.create(
                message_type="transport_probe",
                subject=TRANSPORT_PROBE,
                sender_id="proxy",
                payload={},
                correlation_id=probe.correlation_id,
            )

        def close(self):
            subscriber_closed.set()

    monkeypatch.setattr(local_session, "ZmqSubscriber", DelayedSubscriber)
    session = local_session.LoCALSession(publisher, session_id="session-1")

    events = list(session.stream("question", query_id="query-1", timeout=0.1))

    assert [message.subject for message in publisher.messages] == [
        TRANSPORT_PROBE,
        TRANSPORT_PROBE,
        TRANSPORT_PROBE,
        QUERY_RECEIVED,
        QUERY_CANCELLED,
    ]
    assert events and events[0].subject == TRANSPORT_PROBE
    assert subscriber_closed.is_set()


def test_stream_does_not_send_query_when_subscription_probe_times_out(monkeypatch):
    publisher = FakePublisher()
    subscriber_closed = threading.Event()

    class NoAckSubscriber:
        def __init__(self, _address, subscriptions, bind=False):
            pass

        def receive_with_timeout(self, _timeout_ms):
            return None

        def close(self):
            subscriber_closed.set()

    monkeypatch.setattr(local_session, "ZmqSubscriber", NoAckSubscriber)
    monkeypatch.setattr(local_session, "_SUBSCRIPTION_PROBE_TIMEOUT_SECONDS", 0.02)
    session = local_session.LoCALSession(publisher, session_id="session-1")

    events = list(session.stream("question", query_id="query-1"))

    assert events[0].subject == RESPONSE_GENERATION
    assert events[0].payload["error"] is True
    assert "subscription" in events[0].payload["answer"].lower()
    assert all(message.subject == TRANSPORT_PROBE for message in publisher.messages)
    assert subscriber_closed.is_set()



def test_stream_publishes_query_cancelled_when_client_disconnects(monkeypatch):
    publisher = FakePublisher()
    cancel_event = threading.Event()

    class CancellingSubscriber:
        def __init__(self, _address, subscriptions, bind=False):
            self.acknowledged = False

        def receive_with_timeout(self, _timeout_ms):
            if not self.acknowledged:
                probe = next(message for message in reversed(publisher.messages) if message.subject == TRANSPORT_PROBE)
                self.acknowledged = True
                return MessageEnvelope.create(
                    message_type="transport_probe", subject=TRANSPORT_PROBE,
                    sender_id="proxy", payload={}, correlation_id=probe.correlation_id,
                )
            cancel_event.set()
            return None

        def close(self):
            pass

    monkeypatch.setattr(local_session, "ZmqSubscriber", CancellingSubscriber)
    session = local_session.LoCALSession(publisher, session_id="session-cancel")

    assert list(session.stream("question", query_id="query-cancel", cancel_event=cancel_event)) == []
    cancelled = next(message for message in publisher.messages if message.subject == QUERY_CANCELLED)
    assert cancelled.payload["query_id"] == "query-cancel"
