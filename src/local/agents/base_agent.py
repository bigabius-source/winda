"""BaseAgent — common behaviour for all LoCAL2 system-triggered agents."""
from __future__ import annotations

import logging
from abc import abstractmethod
from typing import Any

from local.participants.participant import Participant
from local.protocol.envelope import MessageEnvelope
from local.protocol.messages import AgentTransition

logger = logging.getLogger(__name__)


class BaseAgent(Participant):
    """Abstract base for all system-triggered LoCAL2 agents.

    Subclasses must:
    - declare ``CONFIG_NAME`` as a class variable (required by Participant)
    - set ``self._pub``, ``self._sub``, and ``self._sm`` in ``__init__``
    - implement ``_dispatch()`` to route envelopes to their handlers

    ``run()`` provides the standard receive loop. ``GeneratorAgent`` overrides
    it for startup sequencing; other agents inherit it directly.
    """

    _pub: Any
    _sub: Any
    _sm: Any

    def run(self) -> None:
        """Block on the bus and dispatch each envelope; log receive errors."""
        logger.info("%s ready", self.id)
        while True:
            try:
                envelope = self._sub.receive()
            except Exception as exc:
                logger.error("%s: receive error: %s", self.__class__.__name__, exc)
                continue
            self._dispatch_safely(envelope)

    def _dispatch_safely(self, envelope: MessageEnvelope) -> None:
        """Keep one malformed event from terminating the agent receive loop."""
        payload = getattr(envelope, "payload", None)
        metadata = getattr(envelope, "metadata", None)
        if not isinstance(payload, dict):
            payload = {}
        if not isinstance(metadata, dict):
            metadata = {}
        previous_context = getattr(self, "_active_dispatch_context", None)
        self._active_dispatch_context = {
            "query_id": str(metadata.get("query_id") or payload.get("query_id") or ""),
            "session_id": str(payload.get("session_id") or metadata.get("session_id") or ""),
            "user_id": str(payload.get("user_id") or metadata.get("user_id") or "default"),
        }
        try:
            self._dispatch(envelope)
        except Exception as exc:
            logger.error(
                "%s: dispatch error for %s: %s",
                self.__class__.__name__,
                getattr(envelope, "subject", "<unknown>"),
                exc,
                exc_info=True,
            )
        finally:
            self._active_dispatch_context = previous_context

    @abstractmethod
    def _dispatch(self, envelope: MessageEnvelope) -> None:
        """Route an incoming envelope to the appropriate handler."""
        ...

    def _do_transition(self, action: Any) -> None:
        """Execute a state machine transition and publish AGENT_TRANSITION.

        Wrapped in try/except — transition logging must never propagate and
        interrupt the agent's main work. Calls ``_after_transition()`` after
        a successful transition so subclasses can add side-effects (e.g.
        ``GeneratorAgent`` uses it to publish a status snapshot).
        """
        from_state = self._sm.state
        to_state = self._sm.transition(action)
        context = getattr(self, "_active_dispatch_context", None) or {}
        query_id = context.get("query_id", "")
        try:
            self._pub.publish(
                AgentTransition(
                    agent=self.id,
                    from_state=from_state.value,
                    action=action.value,
                    to=to_state.value,
                ),
                sender_id=self.id,
                correlation_id=query_id,
                session_id=context.get("session_id", ""),
                user_id=context.get("user_id", "default"),
                metadata={"query_id": query_id} if query_id else None,
            )
        except Exception:
            pass
        self._after_transition()

    def _after_transition(self) -> None:
        """Hook called after every transition. Default: no-op."""
