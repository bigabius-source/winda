from __future__ import annotations

from collections import deque
import threading
from types import SimpleNamespace

from local.tools.tool_dispatcher import ToolDispatcher


class FakePublisher:
    def __init__(self):
        self.calls = []

    def publish(self, message, **kwargs):
        self.calls.append((message, kwargs))


class FakeSubscriber:
    def __init__(self, messages):
        self.messages = deque(messages)

    def receive_with_timeout(self, _timeout_ms):
        return self.messages.popleft() if self.messages else None


def _result(correlation_id: str, result: str, sources=None):
    return SimpleNamespace(
        correlation_id=correlation_id,
        payload={"result": result, "sources": sources or []},
        metadata={},
    )


def test_late_result_from_previous_tool_call_is_not_reused(monkeypatch):
    monkeypatch.setattr("local.participants.participant.get_config", lambda _name: {"id": "test"})
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._tool_timeout = 1
    dispatcher._pub = FakePublisher()
    dispatcher._result_sub = FakeSubscriber([])
    schemas = [{"function": {"name": "web_fetch"}}]

    # The subscriber sees an old response first, then the response to this call.
    dispatcher._result_sub = FakeSubscriber([
        _result("parent-query-id", "STALE_SEARCH_RESULT"),
    ])

    # Publish callback supplies the invocation ID used by the matching response.
    original_publish = dispatcher._pub.publish

    def publish(message, **kwargs):
        original_publish(message, **kwargs)
        dispatcher._result_sub.messages.append(
            _result(kwargs["correlation_id"], "CURRENT_FETCH_RESULT", [{"type": "web", "url": "https://example.com"}])
        )

    dispatcher._pub.publish = publish
    result, timed_out = dispatcher.execute(
        "web_fetch", {"url": "https://example.com"}, "parent-query-id", schemas
    )

    assert result == "CURRENT_FETCH_RESULT"
    assert timed_out is False
    assert len(dispatcher._pub.calls) == 1
    message, kwargs = dispatcher._pub.calls[0]
    assert message.tool == "web_fetch"
    assert kwargs["correlation_id"] != "parent-query-id"
    assert message.correlation_id == kwargs["correlation_id"]
    assert message.query_id == "parent-query-id"
    assert kwargs["metadata"]["query_id"] == "parent-query-id"
    assert dispatcher._last_sources == [{"type": "web", "url": "https://example.com"}]


def test_each_tool_invocation_publishes_a_new_call_id(monkeypatch):
    monkeypatch.setattr("local.participants.participant.get_config", lambda _name: {"id": "test"})
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._tool_timeout = 1
    dispatcher._pub = FakePublisher()
    dispatcher._result_sub = FakeSubscriber([])

    def publish(message, **kwargs):
        dispatcher._pub.calls.append((message, kwargs))
        dispatcher._result_sub.messages.append(
            _result(kwargs["correlation_id"], "ok")
        )

    dispatcher._pub.publish = publish
    schemas = [{"function": {"name": "web_search"}}]

    assert dispatcher.execute("web_search", {"query": "a"}, "same-query", schemas)[0] == "ok"
    assert dispatcher.execute("web_search", {"query": "b"}, "same-query", schemas)[0] == "ok"

    ids = [kwargs["correlation_id"] for _, kwargs in dispatcher._pub.calls]
    assert len(ids) == 2
    assert ids[0] != ids[1]


def test_normalize_preserves_exact_registered_name():
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    schemas = _schemas_for_normalization()
    assert dispatcher._normalize("web_search", schemas) == "web_search"


def test_normalize_uses_explicit_alias():
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    assert dispatcher._normalize("google_search", _schemas_for_normalization()) == "web_search"


def test_normalize_does_not_guess_from_substrings():
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    schemas = _schemas_for_normalization()
    assert dispatcher._normalize("web", schemas) == "web"
    assert dispatcher._normalize("search", schemas) == "search"


def _schemas_for_normalization():
    return [
        {"function": {"name": "web_search"}},
        {"function": {"name": "web_fetch"}},
    ]



def test_execute_propagates_session_id_in_metadata(monkeypatch):
    monkeypatch.setattr("local.participants.participant.get_config", lambda _name: {"id": "test"})
    publisher = FakePublisher()
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._tool_timeout = 30
    dispatcher._pub = publisher
    dispatcher._result_sub = FakeSubscriber([])
    original_publish = publisher.publish

    def publish(message, **kwargs):
        original_publish(message, **kwargs)
        dispatcher._result_sub.messages.append(
            _result(kwargs["correlation_id"], "ok")
        )

    dispatcher._pub.publish = publish
    dispatcher.execute(
        "web_search", {"query": "q"}, "parent-query",
        [{"function": {"name": "web_search"}}],
        session_id="session-1",
    )
    assert publisher.calls[0][1]["metadata"] == {
        "query_id": "parent-query", "session_id": "session-1",
    }


def test_execute_uses_per_call_timeout_override(monkeypatch):
    monkeypatch.setattr("local.participants.participant.get_config", lambda _name: {"id": "test"})
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._tool_timeout = 30
    dispatcher._pub = FakePublisher()
    dispatcher._result_sub = FakeSubscriber([])
    result, timed_out = dispatcher.execute(
        "web_search", {"query": "slow"}, "query-1",
        [{"function": {"name": "web_search"}}], timeout=0.1,
    )
    assert timed_out is True
    assert "0.1s" in result



def test_expired_request_deadline_skips_tool_without_publishing(monkeypatch):
    monkeypatch.setattr("local.participants.participant.get_config", lambda _name: {"id": "test"})
    monkeypatch.setattr("local.tools.tool_dispatcher.time.monotonic", lambda: 10.0)
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._tool_timeout = 30
    dispatcher._last_sources = []
    dispatcher._pub = FakePublisher()
    dispatcher._result_sub = FakeSubscriber([])

    result, timed_out = dispatcher.execute(
        "web_search", {"query": "late"}, "query-1",
        [{"function": {"name": "web_search"}}],
        deadline=9.0,
    )
    assert timed_out is True
    assert "deadline expired" in result
    assert dispatcher._pub.calls == []



def test_execute_skips_tool_when_client_cancelled(monkeypatch):
    monkeypatch.setattr("local.participants.participant.get_config", lambda _name: {"id": "test"})
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._tool_timeout = 30
    dispatcher._last_sources = []
    dispatcher._pub = FakePublisher()
    dispatcher._result_sub = FakeSubscriber([])
    cancel_event = threading.Event()
    cancel_event.set()

    result, timed_out = dispatcher.execute(
        "web_search", {"query": "cancelled"}, "query-1",
        [{"function": {"name": "web_search"}}],
        cancel_event=cancel_event,
    )

    assert timed_out is True
    assert "cancelled" in result
    assert dispatcher._pub.calls == []



def test_execute_publishes_cancellation_for_an_in_flight_tool(monkeypatch):
    monkeypatch.setattr("local.participants.participant.get_config", lambda _name: {"id": "test"})
    publisher = FakePublisher()
    cancel_event = threading.Event()

    class CancellingSubscriber:
        def receive_with_timeout(self, _timeout_ms):
            cancel_event.set()
            return None

    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._tool_timeout = 30
    dispatcher._pub = publisher
    dispatcher._result_sub = CancellingSubscriber()

    result, timed_out = dispatcher.execute(
        "web_search",
        {"query": "cancel me"},
        "parent-query",
        [{"function": {"name": "web_search"}}],
        session_id="session-1",
        cancel_event=cancel_event,
    )

    assert timed_out is True
    assert "cancelled" in result
    assert len(publisher.calls) == 2
    cancelled = publisher.calls[1][0]
    assert cancelled.subject == "tool.cancelled"
    assert cancelled.correlation_id == publisher.calls[0][1]["correlation_id"]
    assert cancelled.payload == {
        "tool": "web_search",
        "tool_call_id": cancelled.correlation_id,
        "query_id": "parent-query",
        "session_id": "session-1",
        "reason": "client_cancelled",
    }
