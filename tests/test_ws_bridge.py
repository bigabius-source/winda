"""Tests for WebSocket translation of tool events."""

from local.protocol.envelope import MessageEnvelope
from local.api.ws_bridge import translate


def test_tool_events_use_parent_query_id_from_metadata():
    call = MessageEnvelope.create(
        message_type="tool_call",
        subject="tool.call.web_search",
        sender_id="generator",
        payload={"args": {"query": "example"}},
        correlation_id="tool-call-uuid",
        metadata={"query_id": "user-query-id"},
    )
    result = MessageEnvelope.create(
        message_type="tool_result",
        subject="tool.result.web_search",
        sender_id="web_search",
        payload={"result": "found", "sources": [{"url": "https://example.com"}]},
        correlation_id="tool-call-uuid",
        metadata={"query_id": "user-query-id"},
    )

    start_event = translate(call)
    result_event = translate(result)

    assert start_event["type"] == "tool_start"
    assert start_event["query_id"] == "user-query-id"
    assert result_event["type"] == "tool_result"
    assert result_event["query_id"] == "user-query-id"
    assert result_event["sources"] == [{"url": "https://example.com"}]
