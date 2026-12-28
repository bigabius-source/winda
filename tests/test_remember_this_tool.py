"""Tests for RememberThisTool bus metadata."""

from unittest.mock import MagicMock, patch

from local.protocol.envelope import MessageEnvelope
from local.protocol.messages import UserContextUpdated
from local.tools.remember_this_tool import RememberThisTool


def test_user_context_updated_carries_parent_query_and_session_ids():
    memory = MagicMock()
    with patch("local.tools.base_tool.make_participant_bus", return_value=(MagicMock(), MagicMock())):
        tool = RememberThisTool(memory_service=memory)
    tool._active_query_id = "query-42"
    tool._active_session_id = "session-7"

    envelope = MessageEnvelope.create(
        message_type="tool_request",
        subject="tool.call.remember_this",
        sender_id="generator",
        payload={"args": {"fact": "Use concise answers.", "reason": "Preference"}},
        correlation_id="tool-call-uuid",
        metadata={"user_id": "alice"},
    )
    tool._handle_request(envelope)

    context_call = next(
        call for call in tool._pub.publish.call_args_list
        if isinstance(call.args[0], UserContextUpdated)
    )
    assert context_call.kwargs["correlation_id"] == "tool-call-uuid"
    assert context_call.kwargs["user_id"] == "alice"
    assert context_call.kwargs["metadata"] == {
        "query_id": "query-42",
        "session_id": "session-7",
    }
