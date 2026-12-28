"""Tests for REST session history enrichment."""

import asyncio
import json

import pytest
from fastapi import HTTPException

from local.api import gateway


class FakeConversation:
    def __init__(self, history, exists=True):
        self.history = history
        self.exists = exists

    def has_session(self, session_id):
        return self.exists

    def get_history(self, session_id):
        return self.history

    def get_context_log(self, session_id):
        return {}

    def get_token_count(self, session_id):
        return 777


class FakeMemory:
    def get_session_engrams(self, session_id):
        return [
            {
                "id": "query-1",
                "metadata": {
                    "query_id": "query-1",
                    "critic_score": 5,
                    "critic_feedback": "Correct",
                    "thinking": "Reasoning",
                },
            },
            {
                "id": "query-orphan",
                "metadata": {"query_id": "query-orphan", "critic_score": 1},
            },
        ]


def test_get_session_matches_engram_by_query_id_and_restores_sources(monkeypatch):
    history = [
        {"role": "user", "content": "search this", "query_id": "query-1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": "this"}}}],
        },
        {
            "role": "tool",
            "name": "web_search",
            "content": "found",
            "sources": [{"type": "web", "url": "https://example.com"}],
        },
        {"role": "assistant", "content": "Here is the answer.", "query_id": "query-1", "model": "gemma4", "prompt_tokens": 123},
        {"role": "user", "content": "failed turn", "query_id": "query-2"},
        {"role": "assistant", "content": "The request failed."},
    ]
    monkeypatch.setattr(gateway, "_get_conv", lambda: FakeConversation(history))
    monkeypatch.setattr(gateway, "_memory_service", FakeMemory())

    response = asyncio.run(gateway.get_session("session-1"))
    payload = json.loads(response.body)
    assistant_messages = [m for m in payload["messages"] if m["role"] == "assistant"]

    assert assistant_messages[0]["query_id"] == "query-1"
    assert assistant_messages[0]["model"] == "gemma4"
    assert assistant_messages[0]["prompt_tokens"] == 123
    assert payload["token_count"] == 777
    assert assistant_messages[0]["critic_score"] == 5
    assert assistant_messages[0]["thinking"] == "Reasoning"
    assert assistant_messages[0]["sources"] == [{"type": "web", "url": "https://example.com"}]
    assert assistant_messages[1]["critic_score"] is None
    assert assistant_messages[1]["engram_id"] is None



def test_get_session_preserves_unmatched_tool_calls_before_next_user_turn(monkeypatch):
    history = [
        {"role": "user", "content": "search this", "query_id": "query-1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "web_search", "arguments": {"query": "this"}}}
            ],
        },
        {"role": "user", "content": "next question", "query_id": "query-2"},
    ]
    monkeypatch.setattr(gateway, "_get_conv", lambda: FakeConversation(history))
    monkeypatch.setattr(gateway, "_memory_service", FakeMemory())

    response = asyncio.run(gateway.get_session("session-1"))
    payload = json.loads(response.body)
    assistant_messages = [m for m in payload["messages"] if m["role"] == "assistant"]

    assert len(payload["messages"]) == 3
    assert assistant_messages[0]["tool_calls"] == [
        {
            "tool": "web_search",
            "args": {"query": "this"},
            "result": "",
            "sources": [],
        }
    ]
    assert payload["messages"][-1]["content"] == "next question"


def test_get_session_returns_404_for_unknown_session(monkeypatch):
    monkeypatch.setattr(gateway, "_get_conv", lambda: FakeConversation([], exists=False))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(gateway.get_session("missing"))
    assert exc.value.status_code == 404


def test_notification_subscriber_waits_for_its_own_probe_echo():
    from local.protocol.envelope import MessageEnvelope
    from local.protocol.subjects import TRANSPORT_PROBE
    import threading

    class Publisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

    class Subscriber:
        def __init__(self, publisher):
            self.publisher = publisher

        def receive_with_timeout(self, timeout_ms):
            probe = self.publisher.messages[-1]
            return MessageEnvelope.create(
                message_type="transport_probe",
                subject=TRANSPORT_PROBE,
                sender_id="proxy",
                payload={"session_id": "session-1"},
                correlation_id=probe.correlation_id,
                metadata={"session_id": "session-1"},
            )

    publisher = Publisher()
    subscriber = Subscriber(publisher)
    assert gateway._wait_for_notification_subscription(
        subscriber, publisher, "session-1", threading.Event()
    )
    assert publisher.messages[0].subject == TRANSPORT_PROBE


def test_notification_subscriber_does_not_accept_an_unrelated_probe(monkeypatch):
    from local.protocol.envelope import MessageEnvelope
    from local.protocol.subjects import TRANSPORT_PROBE
    import threading

    class Publisher:
        def publish(self, message):
            self.message = message

    class Subscriber:
        def receive_with_timeout(self, timeout_ms):
            return MessageEnvelope.create(
                message_type="transport_probe",
                subject=TRANSPORT_PROBE,
                sender_id="another-listener",
                payload={"session_id": "session-1"},
                correlation_id="different-probe",
                metadata={"session_id": "session-1"},
            )

    ticks = iter([0.0, 4.0])
    monkeypatch.setattr(gateway.time, "monotonic", lambda: next(ticks))
    publisher = Publisher()
    assert not gateway._wait_for_notification_subscription(
        Subscriber(), publisher, "session-1", threading.Event()
    )



def test_session_timeout_accounts_for_all_permitted_tool_calls():
    timeout = gateway._session_timeout_for(
        {
            "max_tool_iterations": 5,
            "max_tool_calls_per_query": 10,
            "tool_timeout": 120,
            "ollama_timeout": 120,
        },
        {
            "provider": "noapi_google",
            "timeout": 30,
            "manual_captcha_timeout": 300,
        },
    )

    # 5 Ollama generations + 10 worst-case Google calls + fixed transport buffer.
    assert timeout == 4260.0
