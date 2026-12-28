"""BaseTool must always return a result to its synchronous dispatcher."""
from unittest.mock import MagicMock, patch

import pytest

from local.protocol.envelope import MessageEnvelope
from local.protocol.subjects import (
    LIBRARY_COLLECTION_CREATED,
    TOOL_CALL_SEARCH_DOCUMENTS,
    TOOL_CANCELLED,
)
from local.tools.search_library_tool import SearchLibraryTool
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

    with patch.object(tool, "_start_cancellation_listener"), patch.object(
        tool, "_announce_schema"
    ), patch.object(tool, "_handle_request", side_effect=RuntimeError("handler exploded")):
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


def test_extra_event_handler_exception_does_not_stop_tool_loop():
    with patch("local.tools.base_tool.make_participant_bus") as make_bus:
        publisher, subscriber = MagicMock(), MagicMock()
        make_bus.return_value = (publisher, subscriber)
        tool = SearchLibraryTool(document_service=MagicMock())
        tool._pub, tool._sub = publisher, subscriber

    extra_event = MessageEnvelope.create(
        message_type="library_collection_created",
        subject=LIBRARY_COLLECTION_CREATED,
        sender_id="document_service",
        payload={"collection": "new"},
    )
    request = MessageEnvelope.create(
        message_type="tool_request",
        subject=TOOL_CALL_SEARCH_DOCUMENTS,
        sender_id="generator",
        payload={"args": {"query": "find something"}, "query_id": "parent-query"},
        correlation_id="tool-call-id",
    )
    subscriber.receive.side_effect = [extra_event, request, KeyboardInterrupt()]

    with patch.object(tool, "_start_cancellation_listener"), patch.object(
        tool,
        "_announce_schema",
        side_effect=[None, RuntimeError("schema refresh failed")],
    ):
        with patch("local.config_loader.ConfigManager.invalidate"):
            with patch.object(tool, "_handle_request") as handle_request:
                with pytest.raises(KeyboardInterrupt):
                    tool.run()

    handle_request.assert_called_once_with(request)




def test_base_tool_sets_active_cancellation_event_for_matching_tool_call():
    config = {
        "provider": "mock",
        "searxng_url": "http://127.0.0.1:8080",
        "max_results": 3,
        "timeout": 5,
    }
    with patch("local.tools.base_tool.make_participant_bus") as make_bus, \
         patch("local.tools.base_tool.get_config", return_value={"id": "test-tool"}), \
         patch("local.tools.web_search_tool.get_config", return_value=config):
        make_bus.return_value = (MagicMock(), MagicMock())
        tool = WebSearchTool()

    tool._active_query_id = "parent-query"
    tool._active_tool_call_id = "tool-call-1"
    envelope = MessageEnvelope.create(
        message_type="tool_cancelled",
        subject=TOOL_CANCELLED,
        sender_id="dispatcher",
        payload={
            "tool": "web_search",
            "tool_call_id": "tool-call-1",
            "query_id": "parent-query",
            "reason": "client_cancelled",
        },
        correlation_id="tool-call-1",
    )

    tool._handle_tool_cancelled(envelope)

    assert tool._active_cancel_event.is_set()



def test_base_tool_does_not_advertise_when_cancellation_listener_is_unavailable():
    config = {
        "provider": "mock",
        "searxng_url": "http://127.0.0.1:8080",
        "max_results": 3,
        "timeout": 5,
    }
    with patch("local.tools.base_tool.make_participant_bus") as make_bus:
        with patch("local.tools.base_tool.get_config", return_value={"id": "test-tool"}):
            with patch("local.tools.web_search_tool.get_config", return_value=config):
                make_bus.return_value = (MagicMock(), MagicMock())
                tool = WebSearchTool()

    with patch.object(tool, "_start_cancellation_listener", return_value=False):
        with patch.object(tool, "_announce_schema") as announce:
            tool.run()

    announce.assert_not_called()
