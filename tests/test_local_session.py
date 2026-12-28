"""Tests that LoCALSession accepts tool events correlated to their parent query."""

from collections import deque

from local.protocol.envelope import MessageEnvelope
from local.protocol.subjects import CRITIQUE, RESPONSE_GENERATION, TOOL_RESULT_WEB_SEARCH
from local.session import local_session


class FakeSubscriber:
    def __init__(self, _address, subscriptions, bind=False):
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
        return self.messages.popleft() if self.messages else None

    def close(self):
        pass


class FakePublisher:
    def publish(self, _envelope):
        pass


def test_stream_yields_tool_event_with_parent_query_id(monkeypatch):
    monkeypatch.setattr(local_session, "ZmqSubscriber", FakeSubscriber)
    session = local_session.LoCALSession(FakePublisher(), session_id="session-1")

    events = list(session.stream("question", query_id="query-1"))

    assert [event.subject for event in events] == [
        TOOL_RESULT_WEB_SEARCH,
        RESPONSE_GENERATION,
        CRITIQUE,
    ]


def test_stream_emits_explicit_timeout_response(monkeypatch):
    monkeypatch.setattr(local_session, "ZmqSubscriber", FakeSubscriber)
    session = local_session.LoCALSession(FakePublisher(), session_id="session-1")

    events = list(session.stream("question", query_id="query-timeout", timeout=0))

    assert len(events) == 1
    assert events[0].subject == RESPONSE_GENERATION
    assert events[0].payload["error"] is True
    assert "timed out" in events[0].payload["answer"]
