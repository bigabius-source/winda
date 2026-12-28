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


def test_session_scoped_compaction_notification_is_not_forwarded_to_other_session():
    from local.api.ws_bridge import translate_for_session

    envelope = _envelope(
        COMPACTION_RESULT,
        {
            "session_id": "session-1",
            "tokens_before": 1000,
            "tokens_after": 400,
            "summary": "Private summary from session one",
            "error": "",
        },
    )

    assert translate_for_session(envelope, "session-2") is None
    assert translate_for_session(envelope, "session-1")["summary"] == "Private summary from session one"


def test_session_scoped_search_intervention_is_not_forwarded_to_other_session():
    from local.api.ws_bridge import translate_for_session

    envelope = _envelope(
        TOOL_ACTIVITY_WEB_SEARCH,
        {
            "tool": "web_search",
            "event": "captcha_required",
            "data": {"status": "captcha_required", "message": "Complete CAPTCHA."},
        },
    )

    assert translate_for_session(envelope, "session-2") is None
    assert translate_for_session(envelope, "session-1")["type"] == "search_intervention"


def test_global_library_notifications_remain_available_to_every_session():
    from local.api.ws_bridge import translate_for_session
    from local.protocol.subjects import LIBRARY_INGEST_STARTED

    envelope = MessageEnvelope.create(
        message_type="notification",
        subject=LIBRARY_INGEST_STARTED,
        sender_id="library",
        payload={"filename": "notes.pdf", "collection": "library"},
    )

    event = translate_for_session(envelope, "session-2")
    assert event["type"] == "library_ingest_started"
    assert event["filename"] == "notes.pdf"



def test_query_scoped_stream_events_include_parent_query_and_session_ids():
    from local.protocol.subjects import GENERATION_THINKING, TOOL_CALL_WEB_SEARCH, TOOL_RESULT_WEB_SEARCH

    thinking = translate(_envelope(
        GENERATION_THINKING,
        {"chunk": "thinking", "session_id": "session-1"},
    ))
    tool_start = translate(_envelope(
        TOOL_CALL_WEB_SEARCH,
        {"args": {"query": "q"}},
    ))
    tool_result = translate(_envelope(
        TOOL_RESULT_WEB_SEARCH,
        {"result": "found", "sources": []},
    ))

    for event in (thinking, tool_start, tool_result):
        assert event["query_id"] == "query-1"
        assert event["session_id"] == "session-1"
