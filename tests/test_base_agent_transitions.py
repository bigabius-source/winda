"""Tests for BaseAgent correlation-aware transition events."""

from enum import Enum
from unittest.mock import MagicMock

from local.agents.base_agent import BaseAgent
from local.protocol.envelope import MessageEnvelope


class _State(Enum):
    IDLE = "idle"
    RUNNING = "running"


class _Action(Enum):
    START = "start"


class _StateMachine:
    def __init__(self):
        self.state = _State.IDLE

    def transition(self, _action):
        self.state = _State.RUNNING
        return self.state


class _TestAgent(BaseAgent):
    def __init__(self):
        self._pub = MagicMock()
        self._sm = _StateMachine()

    @property
    def id(self):
        return "generator_agent"

    def _dispatch(self, _envelope):
        self._do_transition(_Action.START)


def test_transition_carries_parent_query_session_and_user_context():
    agent = _TestAgent()
    envelope = MessageEnvelope.create(
        message_type="query",
        subject="memory.context",
        sender_id="test",
        payload={"query_id": "query-42", "session_id": "session-7", "user_id": "alice"},
        correlation_id="query-42",
        metadata={"session_id": "session-7", "user_id": "alice"},
    )

    agent._dispatch_safely(envelope)

    kwargs = agent._pub.publish.call_args.kwargs
    assert kwargs["correlation_id"] == "query-42"
    assert kwargs["session_id"] == "session-7"
    assert kwargs["user_id"] == "alice"
    assert kwargs["metadata"] == {"query_id": "query-42"}
