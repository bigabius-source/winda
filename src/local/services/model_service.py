"""ModelService — meta-model operations: auto-compaction decision + execution.

Subscribes to:
  response.generation  — watches prompt_tokens; auto-triggers compaction.request
                         when threshold is crossed
  compaction.request   — executes compaction: summarises history and replaces it

Reads model/params fresh from config/generator.yaml on each compaction so that
model changes (via config.reload) take effect without a restart.
"""
from __future__ import annotations

import logging
import uuid

import ollama

from local.config_loader import get_config
from local.participants.base_service import BaseService
from local.protocol.envelope import MessageEnvelope
from local.protocol.messages import CompactionRequest as CompactionRequestMsg, CompactionResult
from local.protocol.subjects import (
    COMPACTION_REQUEST,
    RESPONSE_GENERATION,
)
from local.services.conversation_service import ConversationService
from local.transport.bus_config import make_participant_bus

logger = logging.getLogger(__name__)


class ModelService(BaseService):
    """Standalone bus participant for meta-model operations.

    Handles the auto-compaction decision (from response.generation token counts)
    and compaction execution (from compaction.request). Both operations read
    config fresh so model/parameter changes take effect on the next call.
    """

    CONFIG_NAME = "compaction"

    def __init__(self, conversation_service: ConversationService, model: str | None = None) -> None:
        self._conv = conversation_service
        self._model_override = model
        self._pub, self._sub = make_participant_bus([RESPONSE_GENERATION, COMPACTION_REQUEST])

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _handle(self, envelope: MessageEnvelope) -> None:
        if envelope.subject == RESPONSE_GENERATION:
            self._maybe_request_compaction(envelope)
        elif envelope.subject == COMPACTION_REQUEST:
            self._compact(envelope)

    # ------------------------------------------------------------------
    # Auto-compaction decision
    # ------------------------------------------------------------------

    def _maybe_request_compaction(self, envelope: MessageEnvelope) -> None:
        cfg = get_config("compaction") or {}
        threshold = cfg["threshold"]
        if not threshold:
            return

        gen_cfg = get_config("generator") or {}
        num_ctx = gen_cfg.get("num_ctx_max") or gen_cfg.get("num_ctx") or 16384
        prompt_tokens: int = envelope.payload.get("prompt_tokens", 0)
        session_id: str | None = envelope.payload.get("session_id")

        if prompt_tokens >= threshold * num_ctx:
            logger.info(
                "ModelService: auto-compacting session %s (%d / %d tokens, threshold %.0f%%)",
                (session_id or "")[:8], prompt_tokens, num_ctx, threshold * 100,
            )
            self._pub.publish(
                CompactionRequestMsg(session_id=session_id or "", auto=True),
                sender_id=self.id,
            )

    # ------------------------------------------------------------------
    # Compaction execution
    # ------------------------------------------------------------------

    def _compact(self, envelope: MessageEnvelope) -> None:
        """Run compaction and always report ordinary failures to the requester."""
        session_id = envelope.payload.get("session_id") or ""
        corr_id = envelope.correlation_id or str(uuid.uuid4())
        try:
            with self._conv.session_operation(session_id):
                self._compact_impl(envelope)
        except Exception as exc:
            logger.exception("ModelService: compaction failed for session %s", session_id[:8])
            self._pub.publish(
                CompactionResult(
                    session_id=session_id,
                    error=f"compaction failed: {exc}",
                ),
                sender_id=self.id,
                correlation_id=corr_id,
            )

    def _compact_impl(self, envelope: MessageEnvelope) -> None:
        """Summarise a session's history and replace it with summary + tail turns.

        Reads model and options fresh from config so that a model switch
        (via PUT /api/settings/generator) takes effect on the next compaction.
        """
        session_id: str | None = envelope.payload.get("session_id")
        corr_id = envelope.correlation_id or str(uuid.uuid4())

        gen_cfg = get_config("generator") or {}
        model = self._model_override or gen_cfg.get("model") or (gen_cfg.get("models") or {}).get("default")
        if not model:
            raise ValueError("No generator model configured (expected model or models.default).")
        cmp_cfg = get_config("compaction") or {}
        options = {
            "num_ctx": cmp_cfg.get("num_ctx") or gen_cfg.get("num_ctx_max") or gen_cfg.get("num_ctx") or 16384,
            "temperature": gen_cfg.get("temperature", 1.0),
        }
        ollama_timeout = float(gen_cfg.get("ollama_timeout", 120))
        tail_turns = max(1, min(20, int(cmp_cfg.get("tail_turns", 4))))

        history, history_revision = self._conv.get_history_snapshot(session_id)
        tokens_before = self._conv.get_token_count(session_id)

        if not history:
            self._pub.publish(
                CompactionResult(session_id=session_id or "", error="no history to compact"),
                sender_id=self.id,
                correlation_id=corr_id,
            )
            return

        # A turn starts at a user message and includes every assistant/tool
        # message up to (but not including) the next user message. Never split
        # an assistant tool_call from its tool result or final answer.
        turn_starts = [
            index for index, message in enumerate(history)
            if message.get("role") == "user"
        ]
        if len(turn_starts) <= tail_turns:
            self._pub.publish(
                CompactionResult(
                    session_id=session_id or "",
                    error="not enough completed turns to compact while retaining the configured tail",
                ),
                sender_id=self.id,
                correlation_id=corr_id,
            )
            return

        tail_start = turn_starts[-tail_turns]
        summary_history = history[:tail_start]
        tail_messages = [dict(message) for message in history[tail_start:]]

        summary_prefix = cmp_cfg["summary_prefix"]
        convo_text = []
        for message in summary_history:
            role = message.get("role", "")
            content = message.get("content") or ""
            if role == "system" and content:
                convo_text.append(f"SUMMARY: {content}")
            elif role in ("user", "assistant", "tool") and content:
                convo_text.append(f"{role.upper()}: {content}")
            tool_calls = message.get("tool_calls") or []
            for tool_call in tool_calls:
                function = tool_call.get("function") or {}
                name = function.get("name", "tool")
                arguments = function.get("arguments") or {}
                convo_text.append(f"ASSISTANT TOOL CALL: {name} {arguments}")
        summary_input = "\n\n".join(convo_text)

        compaction_system = cmp_cfg["system_prompt"].strip()

        client = ollama.Client(timeout=ollama_timeout)
        try:
            resp = client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": compaction_system},
                    {"role": "user", "content": summary_input},
                ],
                stream=False,
                think=bool(gen_cfg.get("think", True)),
                options=options,
            )
        finally:
            close_client = getattr(client, "close", None)
            if callable(close_client):
                try:
                    close_client()
                except Exception:
                    logger.debug("ModelService: closing compaction Ollama client failed", exc_info=True)
        summary_text = (resp.message.content or "").strip()
        if not summary_text:
            raise RuntimeError("The model returned an empty compaction summary.")

        new_messages = [{"role": "system", "content": f"{summary_prefix} {summary_text}"}] + tail_messages
        total_chars = sum(len(m.get("content") or "") for m in new_messages)
        tokens_estimated_after = total_chars // 4

        if not self._conv.replace_messages_if_revision(
            session_id, new_messages, history_revision, token_count=tokens_estimated_after
        ):
            logger.info(
                "ModelService: skipped stale compaction for session %s; history changed during summarization",
                (session_id or "")[:8],
            )
            self._pub.publish(
                CompactionResult(
                    session_id=session_id or "",
                    error="history changed during compaction; retry with the latest history",
                ),
                sender_id=self.id,
                correlation_id=corr_id,
            )
            return

        self._pub.publish(
            CompactionResult(
                session_id=session_id or "",
                tokens_before=tokens_before,
                tokens_after=tokens_estimated_after,
                summary=summary_text,
            ),
            sender_id=self.id,
            correlation_id=corr_id,
        )
        logger.info(
            "ModelService: compacted session %s — %d → ~%d tokens",
            (session_id or "")[:8], tokens_before, tokens_estimated_after,
        )
