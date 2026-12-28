"""WebSocket bridge tests for search intervention and compaction notifications."""
from local.api.ws_bridge import translate
from local.protocol.envelope import MessageEnvelope
from local.protocol.subjects import COMPACTION_RESULT, TOOL_ACTIVITY_WEB_SEARCH


def _envelope(subject, payload, *, query_id="query-1"):
    return MessageEnvelope.create(
        message_type="notification",
        subject=subject,
        sender_id="test",
        payload=payload,
        correlation_id="tool-call-1",
        metadata={"query_id": query_id, "session_id": "session-1"},
    )


def test_google_captcha_intervention_is_forwarded_with_parent_query_id():
    event = translate(_envelope(
        TOOL_ACTIVITY_WEB_SEARCH,
        {
            "tool": "web_search",
            "event": "captcha_required",
            "data": {
                "status": "captcha_required",
                "message": "Complete CAPTCHA in the browser.",
            },
        },
    ))
    assert event == {
        "type": "search_intervention",
        "status": "captcha_required",
        "message": "Complete CAPTCHA in the browser.",
        "query_id": "query-1",
        "session_id": "session-1",
    }


def test_compaction_result_is_forwarded_to_frontend():
    event = translate(_envelope(
        COMPACTION_RESULT,
        {
            "session_id": "session-1",
            "tokens_before": 1000,
            "tokens_after": 400,
            "summary": "Earlier context",
            "error": "",
        },
    ))
    assert event["type"] == "compaction_result"
    assert event["session_id"] == "session-1"
    assert event["tokens_after"] == 400


def test_chat_observe_is_the_deduplicated_union_of_session_and_async_subjects():
    from local.protocol.subject_groups import CHAT_NOTIFICATIONS, CHAT_OBSERVE, SESSION_OBSERVE

    expected = list(dict.fromkeys([*SESSION_OBSERVE, *CHAT_NOTIFICATIONS]))
    assert CHAT_OBSERVE == expected
