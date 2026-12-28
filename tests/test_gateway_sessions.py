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

    assert assistant_messages[0]["query_id"] == "query-1"\n    assert assistant_messages[0]["model"] == "gemma4"\n    assert assistant_messages[0]["prompt_tokens"] == 123\n    assert payload["token_count"] == 777\n    assert assistant_messages[0]["critic_score"] == 5
    assert assistant_messages[0]["thinking"] == "Reasoning"
    assert assistant_messages[0]["sources"] == [{"type": "web", "url": "https://example.com"}]
    assert assistant_messages[1]["critic_score"] is None
    assert assistant_messages[1]["engram_id"] is None


def test_get_session_returns_404_for_unknown_session(monkeypatch):
    monkeypatch.setattr(gateway, "_get_conv", lambda: FakeConversation([], exists=False))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(gateway.get_session("missing"))
    assert exc.value.status_code == 404
