import pytest

from local.protocol.envelope import MessageEnvelope
from local.protocol.messages import MemoryContext, QueryReceived
from local.protocol.subjects import MEMORY_CONTEXT, QUERY_RECEIVED


def _envelope(subject, payload):
    return MessageEnvelope.create(
        message_type="query",
        subject=subject,
        sender_id="test",
        payload=payload,
    )


@pytest.mark.parametrize("subject,parser,payload", [
    (
        QUERY_RECEIVED,
        QueryReceived.from_envelope,
        {"query": "hello", "session_id": "s1", "query_id": "q1"},
    ),
    (
        MEMORY_CONTEXT,
        MemoryContext.from_envelope,
        {
            "query": "hello",
            "session_id": "s1",
            "query_id": "q1",
            "capsules": [],
        },
    ),
])
def test_missing_deadline_remains_backward_compatible(subject, parser, payload):
    assert parser(_envelope(subject, payload)).deadline is None


@pytest.mark.parametrize("deadline", [12, 12.5, 0, -1])
def test_finite_numeric_deadline_is_preserved(deadline):
    payload = {
        "query": "hello",
        "session_id": "s1",
        "query_id": "q1",
        "deadline": deadline,
    }
    parsed = QueryReceived.from_envelope(_envelope(QUERY_RECEIVED, payload))
    assert parsed.deadline == float(deadline)


@pytest.mark.parametrize("deadline", [
    "12.5",
    True,
    False,
    float("nan"),
    float("inf"),
    -float("inf"),
    10 ** 400,
])
@pytest.mark.parametrize("subject,parser,payload", [
    (
        QUERY_RECEIVED,
        QueryReceived.from_envelope,
        {"query": "hello", "session_id": "s1", "query_id": "q1"},
    ),
    (
        MEMORY_CONTEXT,
        MemoryContext.from_envelope,
        {
            "query": "hello",
            "session_id": "s1",
            "query_id": "q1",
            "capsules": [],
        },
    ),
])
def test_malformed_deadline_is_rejected(subject, parser, payload, deadline):
    payload = {**payload, "deadline": deadline}
    with pytest.raises(ValueError, match="deadline must be a finite number"):
        parser(_envelope(subject, payload))
