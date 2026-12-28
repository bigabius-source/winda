"""BaseTool must always return a result to its synchronous dispatcher."""
from unittest.mock import MagicMock, patch

import pytest

from local.protocol.envelope import MessageEnvelope
from local.tools.web_search_tool import WebSearchTool


def test_handler_exception_publishes_correlated_tool_error_result():
    config = {
        "provider": "mock",
        "searxng_url": "http://127.0.0.1:8080",
        "max_results": 3,
        "timeout": 5,
    }
    with patch("local.tools.base_tool.make_participant_bus") as make_bus, \
         patch("local.tools.base_tool.get_config", return_value={"id": "test-tool"}), \
         patch("local.tools.web_search_tool.get_config", return_value=config):
        publisher, subscriber = MagicMock(), MagicMock()
        make_bus.return_value = (publisher, subscriber)
        tool = WebSearchTool()
        tool._pub, tool._sub = publisher, subscriber

    envelope = MessageEnvelope.create(
        message_type="tool_request",
        subject="tool.call.web_search",
        sender_id="generator",
        payload={"tool": "web_search", "args": {"query": "query"}, "query_id": "parent-query", "session_id": "session-1"},
        correlation_id="tool-call-id",
        metadata={"query_id": "parent-query"},
    )
    subscriber.receive.side_effect = [envelope, KeyboardInterrupt()]

    with patch.object(tool, "_announce_schema"), patch.object(
        tool, "_handle_request", side_effect=RuntimeError("handler exploded")
    ):
        with pytest.raises(KeyboardInterrupt):
            tool.run()

    result_call = next(
        call for call in publisher.publish.call_args_list
        if getattr(call.args[0], "subject", "") == "tool.result.web_search"
    )
    result = result_call.args[0]
    assert result.correlation_id == "tool-call-id"
    assert result.result.startswith("[error: web_search failed:")
    assert result_call.kwargs.get("metadata") == {"query_id": "parent-query", "session_id": "session-1"}
