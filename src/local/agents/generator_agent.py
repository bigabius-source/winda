"""GeneratorAgent — core LLM agent for LoCAL2.

Subscribes to query.received and tool.schema. Maintains per-session conversation history.
Calls ollama.chat() directly (not via OllamaBackend) so response["message"]
is accessible for history appending and tool call inspection.

Tool schemas are populated dynamically as tools announce themselves on tool.schema.
Tool calls are dispatched synchronously via ToolDispatcher, which owns the bus I/O.
"""
from __future__ import annotations

import logging
import math
import socket
import threading
import time
import uuid
from collections import OrderedDict
from itertools import chain

from local.agents.base_agent import BaseAgent
from local.agents.generator_actions import GeneratorAction
from local.agents.generator_states import GeneratorState
from local.agents.generator_transitions import GeneratorStateMachine
from local.agents.ollama_types import OllamaToolCall, clean_for_history, make_assistant_msg, make_tool_result_msg
from local.config_loader import ConfigManager, get_config
from local.protocol.envelope import MessageEnvelope
from local.protocol.messages import (
    AnswerDialog, CritiqueResult, GenerationThinking, GenerationToken,
    ConfigReload, GeneratorStatus, MemoryContext, ResponseGeneration, ToolSchemaRequest,
)
from local.protocol.subjects import (
    CONFIG_RELOAD, CRITIQUE, GENERATION_TOKEN, MEMORY_CONTEXT, QUERY_CANCELLED,
    TOOL_SCHEMA, TRANSPORT_PROBE,
)
from local.protocol.types import Attachment
from local.services.conversation_service import ConversationService
from local.tools.tool_dispatcher import ToolDispatcher, normalize_tool_name
from local.transport.bus_config import PROXY_BACKEND_ADDR, PROXY_FRONTEND_ADDR, make_participant_bus
from local.transport.zmq_pubsub import ZmqPublisher, ZmqSubscriber

logger = logging.getLogger(__name__)

_MAX_SESSION_CACHE_ENTRIES = 50  # Keep session-scoped agent state in line with ConversationService.


def _positive_float(value, default: float) -> float:
    try:
        parsed = float(value)
        return parsed if parsed > 0 and math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


class GeneratorAgent(BaseAgent):
    """Core LLM agent for LoCAL2.

    Maintains per-session conversation history, dispatches tool calls over
    the bus, and streams thinking tokens to the UI.
    """

    CONFIG_NAME = "generator"

    def __init__(
        self,
        model: str | None = None,
        temperature: float | None = None,
        conversation_service=None,
        tool_dispatcher=None,
    ) -> None:
        """Initialize the GeneratorAgent.

        All parameters fall back to ``config/generator.yaml`` when ``None``.

        Args:
            model: Ollama model name (e.g. ``"gemma4:e2b"``).
            temperature: Sampling temperature (0.0 = deterministic).
            conversation_service: Injected for testing; defaults to a fresh
                ``ConversationService``.
            tool_dispatcher: Injected for testing; handles synchronous tool I/O.
        """
        cfg = get_config("generator")
        sys_cfg = get_config("system") or {}
        self._models: dict = cfg.get("models") or {"default": cfg.get("model", "")}
        self._model: str = model or self._models.get("default", "")
        self._active_model: str = self._model
        self._options: dict = {
            "num_ctx": cfg.get("num_ctx") or cfg.get("num_ctx_max") or 16384,
            "temperature": temperature if temperature is not None else cfg["temperature"],
            "top_p": cfg.get("top_p", 0.95),
            "top_k": cfg.get("top_k", 64),
        }
        self._system_prompt: str = cfg.get("system_prompt") or ""
        self._native_system_prompt: str = cfg.get("native_system_prompt") or ""
        self._native_tool_names: set = set(cfg.get("native_tools") or ["web_search", "web_fetch"])
        self._post_tool_prefill: str = cfg.get("post_tool_think_prefill", "")
        self._max_tool_iters: int = cfg["max_tool_iterations"]
        self._max_tool_calls: int = max(
            1, int(_positive_float(cfg.get("max_tool_calls_per_query", 10), 10.0))
        )
        self._tool_timeout: float = _positive_float(cfg.get("tool_timeout", 40), 40.0)
        self._ollama_timeout: float = _positive_float(cfg.get("ollama_timeout", 120), 120.0)
        self._think: bool = bool(cfg.get("think", True))
        self._ollama_client = None
        self._tool_schemas: list = cfg.get("tools") or []
        self._instance_id: str = sys_cfg.get("instance_id") or socket.gethostname()
        self._token_count: int = 0
        self._active_persona: OrderedDict[str, str] = OrderedDict()  # session_id -> active persona mode
        self._last_critique: OrderedDict[str, dict] = OrderedDict()  # session_id -> latest critique
        self._critique_inject_min_score: int = cfg.get("critique_inject_min_score", 5)
        self._capsule_feedback_chars: int = cfg.get("capsule_feedback_chars", 300)
        self._conv = conversation_service or ConversationService()
        self._tool_dispatcher = tool_dispatcher or ToolDispatcher(self._tool_timeout)
        self._sm = GeneratorStateMachine()
        self._cancel_lock = threading.Lock()
        self._active_query_id = ""
        self._active_cancel_event = threading.Event()
        self._active_ollama_client = None
        self._pending_cancelled: OrderedDict[str, None] = OrderedDict()
        self._pub, self._sub = make_participant_bus([MEMORY_CONTEXT, TOOL_SCHEMA, CONFIG_RELOAD, CRITIQUE])

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        logger.info(
            "generator model=%s  num_ctx=%s  temperature=%s",
            self._model, self._options["num_ctx"], self._options["temperature"],
        )
        if not self._start_cancellation_listener():
            logger.error("GeneratorAgent: refusing to process queries without a working cancellation channel")
            return
        self._request_schemas()
        self._publish_status()
        while True:
            try:
                envelope = self._sub.receive()
            except Exception as exc:
                logger.error("GeneratorAgent: receive error: %s", exc)
                continue
            self._dispatch_safely(envelope)

    def _start_cancellation_listener(self) -> bool:
        ready_event = threading.Event()
        failed_event = threading.Event()
        threading.Thread(
            target=self._listen_for_cancellations,
            args=(ready_event, failed_event),
            name=f"{self.id}-cancellations",
            daemon=True,
        ).start()
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if ready_event.wait(0.1):
                return True
            if failed_event.is_set():
                return False
        return False

    def _listen_for_cancellations(
        self,
        ready_event: threading.Event,
        failed_event: threading.Event,
    ) -> None:
        """Listen independently with a thread-owned publisher while generation blocks."""
        sub = None
        publisher = None
        try:
            sub = ZmqSubscriber(
                PROXY_BACKEND_ADDR,
                [QUERY_CANCELLED, TRANSPORT_PROBE],
                bind=False,
            )
            publisher = ZmqPublisher(PROXY_FRONTEND_ADDR, bind=False)
            # Allow the PUB socket's connection and subscription propagation to settle.
            time.sleep(0.1)
            probe_id = uuid.uuid4().hex
            probe = MessageEnvelope.create(
                message_type="transport_probe",
                subject=TRANSPORT_PROBE,
                sender_id=self.id,
                payload={},
                correlation_id=probe_id,
            )
            ready_deadline = time.monotonic() + 3.0
            while time.monotonic() < ready_deadline and not ready_event.is_set():
                publisher.publish(probe)
                message = sub.receive_with_timeout(100)
                if message is None:
                    continue
                if message.subject == TRANSPORT_PROBE and message.correlation_id == probe_id:
                    ready_event.set()
                elif message.subject == QUERY_CANCELLED:
                    self._handle_query_cancelled(message)
            if not ready_event.is_set():
                logger.error("GeneratorAgent: cancellation subscription probe timed out")
                failed_event.set()
                return
            while True:
                message = sub.receive_with_timeout(200)
                if message is not None and message.subject == QUERY_CANCELLED:
                    self._handle_query_cancelled(message)
        except Exception:
            logger.exception("GeneratorAgent: cancellation listener failed")
            failed_event.set()
        finally:
            try:
                if publisher is not None:
                    publisher.close()
            finally:
                if sub is not None:
                    sub.close()

    def _handle_query_cancelled(self, envelope: MessageEnvelope) -> None:
        query_id = str(envelope.payload.get("query_id") or envelope.correlation_id or "")
        if not query_id:
            return
        client = None
        with self._cancel_lock:
            if query_id == self._active_query_id:
                self._active_cancel_event.set()
                client = self._active_ollama_client
            else:
                self._pending_cancelled[query_id] = None
                self._pending_cancelled.move_to_end(query_id)
                while len(self._pending_cancelled) > 128:
                    self._pending_cancelled.popitem(last=False)
        if client is not None:
            try:
                client.close()
            except Exception:
                logger.debug("GeneratorAgent: closing cancelled Ollama client failed", exc_info=True)

    def _begin_query(self, query_id: str) -> None:
        with self._cancel_lock:
            self._active_query_id = query_id
            self._active_cancel_event.clear()
            if query_id in self._pending_cancelled:
                self._pending_cancelled.pop(query_id, None)
                self._active_cancel_event.set()

    def _end_query(self, query_id: str) -> None:
        client = None
        with self._cancel_lock:
            if self._active_query_id == query_id:
                self._active_query_id = ""
                self._active_cancel_event.clear()
                client = self._active_ollama_client
                self._active_ollama_client = None
        if client is not None:
            try:
                client.close()
            except Exception:
                logger.debug("GeneratorAgent: closing request Ollama client failed", exc_info=True)

    def _dispatch(self, envelope: MessageEnvelope) -> None:
        if envelope.subject == MEMORY_CONTEXT:
            try:
                self._handle_query(envelope)
            except Exception as exc:
                logger.error("GeneratorAgent: unhandled error: %s", exc, exc_info=True)
                if self._sm.state != GeneratorState.IDLE:
                    self._sm.reset()
        elif envelope.subject == TOOL_SCHEMA:
            self._register_tool_schema(envelope.payload.get("schema", {}))
        elif envelope.subject == CRITIQUE:
            self._handle_critique(envelope)
        elif envelope.subject == CONFIG_RELOAD:
            self._handle_config_reload(envelope)

    # ------------------------------------------------------------------
    # Query handling
    # ------------------------------------------------------------------

    def _handle_query(self, envelope: MessageEnvelope) -> None:
        session_id = envelope.payload.get("session_id") or ""
        query_id = str(envelope.payload.get("query_id") or envelope.correlation_id or "")
        self._begin_query(query_id)
        try:
            with self._conv.session_operation(session_id):
                self._handle_query_locked(envelope)
        finally:
            self._end_query(query_id)

    def _handle_query_locked(self, envelope: MessageEnvelope) -> None:
        msg = MemoryContext.from_envelope(envelope)
        if self._active_cancel_event.is_set():
            logger.info("GeneratorAgent: skipping cancelled query %s before generation", msg.query_id)
            return
        query: str = msg.query
        session_id: str | None = msg.session_id or None
        original_query_id: str = msg.query_id or str(uuid.uuid4())
        attachments: list = msg.attachments
        capsules: list = msg.capsules
        candidates: list = msg.candidates
        user_id: str = msg.user_id or "default"
        native: bool = msg.native

        query_id = original_query_id
        correlation_id = envelope.correlation_id or query_id

        has_images = any(a.get("type") == "image" for a in attachments if isinstance(a, dict))
        active_model = self._models.get("vision", self._model) if has_images else self._model
        self._active_model = active_model

        self._do_transition(GeneratorAction.RECEIVE)

        try:
            self._conv.write_context_biscuit(query_id, {
                "capsules": capsules if not native else [],
                "pinned_facts": msg.pinned_facts if not native else [],
            }, session_id=session_id or "")
            messages = self._build_messages(
                query, session_id, attachments, capsules=capsules,
                native=native, pinned_facts=msg.pinned_facts,
            )
            initial_len = len(messages)
            self._do_transition(GeneratorAction.START_GENERATION)
        except Exception as exc:
            logger.error("GeneratorAgent: request preparation failed: %s", exc, exc_info=True)
            self._do_transition(GeneratorAction.FAIL)
            self._pub.publish(
                ResponseGeneration(
                    query=query,
                    answer="[error: request preparation failed.]",
                    thinking="", tool_calls=[], session_id=session_id or "",
                    query_id=query_id, error=True, model=active_model,
                    user_id=user_id,
                ),
                sender_id=self.id, correlation_id=correlation_id, session_id=session_id or "",
                user_id=user_id,
            )
            self._active_model = self._model
            self._do_transition(GeneratorAction.RESET)
            return

        tool_schemas = (
            [s for s in self._tool_schemas if s.get("function", {}).get("name") in self._native_tool_names]
            if native else self._tool_schemas
        )
        try:
            answer, thinking, tool_call_log, prompt_tokens = self._generate(
                messages, correlation_id, session_id, query_id, model=active_model,
                tool_schemas=tool_schemas, user_id=user_id, deadline=msg.deadline,
                cancel_event=self._active_cancel_event,
            )
            generation_error = not bool((answer or "").strip())
            if generation_error:
                answer = (
                    f"[error: Model did not produce a final answer after "
                    f"{self._max_tool_iters} tool iterations.]"
                )
                if messages and messages[-1].get("role") == "assistant" and not messages[-1].get("tool_calls"):
                    messages[-1]["content"] = answer
                else:
                    messages.append(make_assistant_msg(answer, None, None))
        except Exception as exc:
            logger.error("GeneratorAgent: generation failed: %s", exc, exc_info=True)
            # Keep the user's prompt and any text already streamed to the UI.
            # _generate appends a partial assistant message before propagating
            # a streaming exception; clean_for_history strips internal thinking.
            failed_turn = [clean_for_history(m) for m in messages[initial_len - 1:]]
            for saved_message in failed_turn:
                if saved_message.get("role") == "user":
                    saved_message["query_id"] = query_id
                    break
            if failed_turn:
                self._conv.append_messages(session_id, failed_turn, user_id=user_id)
            partial_answer = next(
                (m.get("content", "") for m in reversed(failed_turn) if m.get("role") == "assistant"),
                "",
            )
            self._do_transition(GeneratorAction.FAIL)
            self._pub.publish(
                ResponseGeneration(
                    query=query, answer=partial_answer,
                    thinking="", tool_calls=[], session_id=session_id or "",
                    query_id=query_id, error=True, model=active_model,
                    user_id=user_id,
                ),
                sender_id=self.id, correlation_id=correlation_id, session_id=session_id or "",
                user_id=user_id,
            )
            self._active_model = self._model
            self._do_transition(GeneratorAction.RESET)
            return

        for tc in tool_call_log:
            if tc.get("tool") == "persona":
                mode = (tc.get("args") or {}).get("mode", "")
                if mode and session_id:
                    self._remember_session_state(self._active_persona, session_id, mode)

        new_messages = [clean_for_history(m) for m in messages[initial_len - 1:]]
        for saved_message in new_messages:
            if saved_message.get("role") == "user":
                saved_message["query_id"] = query_id
                break
        final_assistant = next(
            (
                saved_message for saved_message in reversed(new_messages)
                if saved_message.get("role") == "assistant"
                and not saved_message.get("tool_calls")
            ),
            None,
        )
        if final_assistant is not None:
            final_assistant["query_id"] = query_id
            final_assistant["model"] = active_model
            final_assistant["prompt_tokens"] = prompt_tokens
        logger.debug("GeneratorAgent: append_messages session_id=%s n=%d", session_id, len(new_messages))
        self._conv.append_messages(session_id, new_messages, user_id=user_id)
        self._conv.set_token_count(session_id, prompt_tokens)
        self._token_count = prompt_tokens
        self._do_transition(GeneratorAction.PUBLISH)

        self._pub.publish(
            ResponseGeneration(
                query=query, answer=answer, thinking=thinking,
                tool_calls=tool_call_log, session_id=session_id or "",
                query_id=query_id, prompt_tokens=prompt_tokens, model=active_model,
                capsules=capsules, candidates=candidates,
                pinned_facts=msg.pinned_facts if not native else [],
                error=generation_error,
                user_id=user_id,
            ),
            sender_id=self.id, correlation_id=correlation_id, session_id=session_id or "", user_id=user_id,
        )
        self._pub.publish(
            AnswerDialog(
                query=query, answer=answer,
                session_id=session_id or "", query_id=query_id, user_id=user_id,
            ),
            sender_id=self.id, correlation_id=correlation_id, session_id=session_id or "", user_id=user_id,
        )

        self._active_model = self._model
        self._do_transition(GeneratorAction.RESET)

    def _build_messages(
        self,
        query: str,
        session_id: str | None,
        attachments: list[dict] | None = None,
        capsules: list | None = None,
        native: bool = False,
        pinned_facts: list[dict] | None = None,
    ) -> list[dict]:
        """Build the messages array for ``ollama.chat()`` from history + new query.

        Message order: system prompt (if configured), session history, new
        user turn. Attachment text is prepended to the user message content;
        images are passed as base64 strings in the ``"images"`` key.

        Args:
            query: The user's raw query text.
            session_id: Active session for history lookup. ``None`` produces
                a stateless single-turn call with no history.
            attachments: List of dicts with keys ``type`` (``"text"`` or
                ``"image"``), ``name``, and ``data``. Text is truncated to
                ``max_attachment_chars`` from config (default 8000).

        Returns:
            A messages list suitable for ``ollama.chat(messages=...)``.
        """
        history = [
            {key: value for key, value in item.items() if key != "query_id"}
            for item in self._conv.get_history(session_id)
        ]
        compaction_cfg = get_config("compaction") or {}
        summary_prefix = str(compaction_cfg.get("summary_prefix") or "[SUMMARY]")
        summary_parts: list[str] = []
        while history and history[0].get("role") == "system":
            summary = (history.pop(0).get("content") or "").strip()
            if summary:
                summary_parts.append(summary)
        # Migrate summaries written by older versions as assistant messages.
        if (
            history
            and history[0].get("role") == "assistant"
            and str(history[0].get("content") or "").startswith(summary_prefix)
        ):
            summary = (history.pop(0).get("content") or "").strip()
            if summary:
                summary_parts.append(summary)
        messages: list[dict] = []
        if native:
            system_text = self._native_system_prompt
        else:
            active_persona = self._active_persona.get(session_id or "")
            if active_persona is not None:
                self._active_persona.move_to_end(session_id or "")
            persona_clause = f" Your current persona is {active_persona}." if active_persona else ""
            system_text = self._system_prompt.replace("{persona_clause}", persona_clause)
            if pinned_facts:
                facts_text = "\n".join(f"- {f['fact']}" for f in pinned_facts if f.get("fact"))
                system_text += f"\n\n[Things to always remember about the user:]\n{facts_text}"
            if capsules:
                lines = []
                for c in capsules:
                    meta = c.get("metadata", {})
                    line = f"- {c['content']}"
                    score = meta.get("critic_score")
                    feedback = (meta.get("critic_feedback") or "").strip()
                    if score is not None and feedback:
                        line += f"\n  [Score {score}/5: {feedback[:self._capsule_feedback_chars]}]"
                    lines.append(line)
                system_text += f"\n\n[Relevant prior sessions:]\n" + "\n".join(lines)
            critique = self._last_critique.get(session_id or "")
            if critique is not None:
                self._last_critique.move_to_end(session_id or "")
            if critique and critique["score"] < self._critique_inject_min_score:
                system_text += (
                    f"\n\n[Feedback on your previous response"
                    f" ({critique['rubric_name']} rubric, score {critique['score']}/5):]"
                    f"\n{critique['feedback']}"
                )
        if summary_parts:
            system_text += "\n\n" + "\n\n".join(summary_parts)
        if system_text:
            messages.append({"role": "system", "content": system_text})
        messages.extend(history)

        max_chars: int = int(get_config("generator").get("max_attachment_chars", 8000))
        content_parts: list[str] = []
        image_b64s: list[str] = []
        for att in (attachments or []):
            a = Attachment.from_dict(att) if isinstance(att, dict) else att
            if a.type == "text":
                content_parts.append(f'[Attached: {a.name}]\n{a.data[:max_chars]}')
            elif a.type == "image":
                image_b64s.append(a.data)
        content_parts.append(query)

        user_msg: dict = {"role": "user", "content": "\n\n".join(content_parts)}
        if image_b64s:
            user_msg["images"] = image_b64s
        messages.append(user_msg)
        return messages

    def _get_ollama_client(self, timeout: float | None = None):
        """Return a cached client or a request-scoped client with the remaining budget."""
        if timeout is not None:
            import ollama
            return ollama.Client(timeout=max(0.1, timeout))
        if self._ollama_client is None:
            import ollama
            self._ollama_client = ollama.Client(timeout=self._ollama_timeout)
        return self._ollama_client

    def _generate(
        self,
        messages: list[dict],
        correlation_id: str,
        session_id: str | None = None,
        query_id: str = "",
        model: str = "",
        tool_schemas: list | None = None,
        user_id: str = "default",
        deadline: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, str, list[dict], int]:
        """Run the Ollama streaming chat loop with tool call dispatch.

        Streams thinking chunks to the bus as they arrive. On each tool call,
        dispatches via ``_execute_tool()``, appends the result as a ``"tool"``
        role message, and continues the loop. Stops when the model produces a
        plain-text turn or ``max_tool_iterations`` is reached.

        Args:
            messages: Full messages array (history + new user turn). Modified
                in-place — assistant and tool turns are appended each iteration
                and later persisted by the caller via ``ConversationService``.
            correlation_id: Forwarded to all bus events published during this
                generation (thinking chunks, tool requests).
            session_id: Included in bus event payloads for UI routing.
            query_id: Included in bus event payloads for memory linking.

        Returns:
            A 4-tuple ``(answer, thinking, tool_call_log, prompt_tokens)``:

            - ``answer``: Final assistant text; empty if ``max_tool_iterations``
              exhausted without a text turn.
            - ``thinking``: All concatenated thinking tokens from this generation.
            - ``tool_call_log``: List of ``{tool, args, result}`` dicts, one per
              tool call.
            - ``prompt_tokens``: ``prompt_eval_count`` from the last Ollama chunk
              (0 if unavailable).
        """
        raw_msg: dict = {}
        tool_call_log: list[dict] = []
        accumulated_thinking: str = ""
        prompt_tokens: int = 0
        tool_calls_executed = 0

        for _ in range(self._max_tool_iters):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Request cancelled by the client.")
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("Request deadline exceeded before Ollama generation.")
            ollama_timeout = None if remaining is None else min(remaining, self._ollama_timeout)
            ollama_client = self._get_ollama_client(timeout=ollama_timeout)
            if deadline is not None:
                with self._cancel_lock:
                    self._active_ollama_client = ollama_client
            iter_content = ""
            iter_thinking = ""
            iter_tool_calls = None
            last_chunk = None

            call_messages = messages
            if tool_call_log and self._post_tool_prefill:
                call_messages = messages + [{"role": "assistant", "content": self._post_tool_prefill}]

            active_schemas = tool_schemas if tool_schemas is not None else self._tool_schemas
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Request cancelled by the client.")

                def _start_stream(think_enabled: bool):
                    return iter(ollama_client.chat(
                        model=model or self._model,
                        messages=call_messages,
                        tools=active_schemas or None,
                        think=think_enabled,
                        stream=True,
                        options=self._options,
                    ))

                try:
                    stream = _start_stream(self._think)
                    first_chunk = next(stream, None)
                except Exception as exc:
                    error_text = str(exc).lower()
                    unsupported_thinking = (
                        "does not support thinking" in error_text
                        or "doesn't support thinking" in error_text
                        or "think is not supported" in error_text
                    )
                    if not self._think or not unsupported_thinking:
                        raise
                    logger.warning(
                        "GeneratorAgent: model %s does not support thinking; retrying without it",
                        model or self._model,
                    )
                    stream = _start_stream(False)
                    first_chunk = next(stream, None)

                chunks = chain((first_chunk,), stream) if first_chunk is not None else stream
                for chunk in chunks:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Request cancelled by the client.")
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Request deadline exceeded during Ollama streaming.")
                    last_chunk = chunk
                    if chunk.message.thinking:
                        iter_thinking += chunk.message.thinking
                        accumulated_thinking += chunk.message.thinking
                        self._pub.publish(
                            GenerationThinking(
                                chunk=chunk.message.thinking,
                                session_id=session_id or "", query_id=query_id,
                            ),
                            sender_id=self.id, correlation_id=correlation_id, session_id=session_id or "",
                        )
                    if chunk.message.content:
                        iter_content += chunk.message.content
                        self._pub.publish(
                            GenerationToken(
                                chunk=chunk.message.content,
                                session_id=session_id or "", query_id=query_id,
                            ),
                            sender_id=self.id, correlation_id=correlation_id, session_id=session_id or "",
                        )
                    if chunk.message.tool_calls:
                        iter_tool_calls = chunk.message.tool_calls
            except Exception:
                # Preserve only completed text, never an incomplete tool call.
                if iter_content:
                    messages.append(make_assistant_msg(iter_content, None, None))
                raise
            finally:
                if deadline is not None:
                    with self._cancel_lock:
                        if self._active_ollama_client is ollama_client:
                            self._active_ollama_client = None
                    try:
                        ollama_client.close()
                    except Exception:
                        logger.debug("GeneratorAgent: closing request Ollama client failed", exc_info=True)

            if last_chunk is not None:
                raw_prompt_tokens = getattr(last_chunk, "prompt_eval_count", 0)
                prompt_tokens = (
                    raw_prompt_tokens
                    if isinstance(raw_prompt_tokens, int) and raw_prompt_tokens >= 0
                    else 0
                )

            raw_msg = make_assistant_msg(iter_content, iter_thinking or None, iter_tool_calls)
            messages.append(raw_msg)

            tool_calls: list = iter_tool_calls or []
            if not tool_calls:
                break

            for tc in tool_calls:
                call = OllamaToolCall.from_any(tc)
                self._do_transition(GeneratorAction.DISPATCH_TOOL)
                self._do_transition(GeneratorAction.AWAIT_RESULT)
                if tool_calls_executed >= self._max_tool_calls:
                    result = (
                        f"[error: maximum tool calls per query ({self._max_tool_calls}) "
                        "reached; this tool call was not executed]"
                    )
                    timed_out = False
                    sources = []
                    logger.warning(
                        "GeneratorAgent: tool-call limit (%d) reached; skipping %s",
                        self._max_tool_calls,
                        call.name,
                    )
                else:
                    tool_calls_executed += 1
                    try:
                        result, timed_out = self._tool_dispatcher.execute(
                            call.name, call.arguments, query_id, self._tool_schemas, user_id=user_id,
                            timeout=self._tool_timeout_for(call.name), session_id=session_id,
                            deadline=deadline, cancel_event=cancel_event,
                        )
                    except Exception as exc:
                        # Complete the tool-call pair with an explicit error result;
                        # the model can then recover instead of leaving orphaned calls.
                        logger.exception("GeneratorAgent: tool %s failed", call.name)
                        result, timed_out = f"[error: tool {call.name} failed: {exc}]", False
                    sources = getattr(self._tool_dispatcher, "_last_sources", [])
                    if not isinstance(sources, list):
                        sources = []
                if timed_out:
                    self._do_transition(GeneratorAction.TOOL_TIMEOUT)
                else:
                    self._do_transition(GeneratorAction.TOOL_RESULT)
                tool_call_log.append({
                    "tool": call.name,
                    "args": call.arguments,
                    "result": str(result),
                    "sources": sources,
                })
                messages.append(make_tool_result_msg(call.name, str(result), sources=sources))

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Request cancelled by the client.")
        answer = (raw_msg.get("content") or "").strip()
        thinking = accumulated_thinking.strip()
        if not answer and tool_call_log:
            logger.warning(
                "GeneratorAgent: max_tool_iterations (%d) exhausted without a final text answer",
                self._max_tool_iters,
            )
        return answer, thinking, tool_call_log, prompt_tokens

    def _tool_timeout_for(self, tool_name: str) -> float:
        """Use the CAPTCHA wait budget only for web_search, not every tool."""
        timeout = self._tool_timeout
        normalized_tool_name = normalize_tool_name(tool_name, self._tool_schemas)
        if normalized_tool_name == "web_search":
            search_cfg = get_config("web_search") or {}
            if search_cfg.get("provider", "noapi_google") in (
                "noapi_google", "google", "google_browser"
            ):
                google_timeout = _positive_float(search_cfg.get("timeout", 30), 30.0)
                # Existing user configs can retain the old 300s setting. Keep
                # the runtime cap in sync with WebSearchTool so DDGS gets time
                # to return before ToolDispatcher cancels the call.
                captcha_timeout = min(
                    _positive_float(search_cfg.get("manual_captcha_timeout", 120), 120.0),
                    120.0,
                )
                if search_cfg.get("fallback_provider", "ddgs") == "searxng":
                    fallback_budget = google_timeout
                else:
                    fallback_timeout = _positive_float(
                        search_cfg.get("fallback_timeout", 12), 12.0
                    )
                    backend_value = str(
                        search_cfg.get(
                            "ddgs_backend", "bing,brave,duckduckgo,yandex"
                        )
                    ).strip().lower()
                    backend_count = (
                        10 if backend_value == "auto"
                        else len([item for item in backend_value.split(",") if item.strip()])
                    )
                    backend_count = max(1, backend_count)
                    try:
                        max_results = max(1, int(search_cfg.get("max_results", 5)))
                    except (TypeError, ValueError):
                        max_results = 5
                    # DDGS runs ceil(max_results / 10) + 1 providers at once.
                    workers = min(backend_count, max(1, (max_results + 9) // 10 + 1))
                    batches = (backend_count + workers - 1) // workers
                    fallback_budget = fallback_timeout * batches
                # Google has a hard deadline of 2*navigation + CAPTCHA + 30s.
                # Reserve the complete DDGS budget plus a generous scheduling/
                # publication margin; otherwise ToolDispatcher cancels the tool
                # just as it is switching to the backup provider.
                timeout = max(
                    timeout,
                    google_timeout * 2 + captcha_timeout + fallback_budget + 90.0,
                )
        return timeout

    def _handle_config_reload(self, envelope: MessageEnvelope | None = None) -> None:
        """Reload generator settings only when its section changed."""
        if envelope is not None:
            target = ConfigReload.from_envelope(envelope).target
            if target and target not in ("generator", "web_search"):
                return
        ConfigManager.invalidate("generator")
        ConfigManager.invalidate("web_search")
        cfg = get_config("generator") or {}

        if cfg.get("models"):
            self._models = cfg["models"]
        elif cfg.get("model"):
            self._models = {"default": cfg["model"]}
        self._model = self._models.get("default") or self._model
        self._active_model = self._model

        self._options["num_ctx"] = (
            cfg.get("num_ctx") or cfg.get("num_ctx_max") or self._options.get("num_ctx", 131072)
        )
        self._options["temperature"] = cfg.get("temperature", self._options.get("temperature", 1.0))
        self._options["top_p"] = cfg.get("top_p", self._options.get("top_p", 0.95))
        self._options["top_k"] = cfg.get("top_k", self._options.get("top_k", 64))
        self._max_tool_iters = int(cfg.get("max_tool_iterations", self._max_tool_iters))
        self._tool_timeout = _positive_float(cfg.get("tool_timeout", self._tool_timeout), self._tool_timeout)
        if hasattr(self._tool_dispatcher, "_tool_timeout"):
            self._tool_dispatcher._tool_timeout = self._tool_timeout
        self._native_system_prompt = cfg.get("native_system_prompt", self._native_system_prompt) or ""
        self._native_tool_names = set(cfg.get("native_tools") or self._native_tool_names)
        self._post_tool_prefill = cfg.get("post_tool_think_prefill", self._post_tool_prefill)
        self._tool_schemas = cfg.get("tools") or self._tool_schemas
        self._think = bool(cfg.get("think", self._think))
        new_ollama_timeout = _positive_float(cfg.get("ollama_timeout", self._ollama_timeout), self._ollama_timeout)
        if new_ollama_timeout != self._ollama_timeout:
            self._ollama_timeout = new_ollama_timeout
            self._ollama_client = None
        if "system_prompt" in cfg:
            self._system_prompt = cfg.get("system_prompt") or ""

        logger.info("GeneratorAgent: config reloaded — model=%s", self._model)
        self._publish_status()

    def _handle_critique(self, envelope: MessageEnvelope) -> None:
        msg = CritiqueResult.from_envelope(envelope)
        if not msg.session_id or msg.score is None:
            return
        self._remember_session_state(
            self._last_critique,
            msg.session_id,
            {
                "score": msg.score,
                "feedback": msg.feedback,
                "rubric_name": msg.rubric_name,
            },
        )

    @staticmethod
    def _remember_session_state(cache: OrderedDict, session_id: str, value) -> None:
        """Store recent per-session state without retaining evicted sessions forever."""
        cache[session_id] = value
        cache.move_to_end(session_id)
        while len(cache) > _MAX_SESSION_CACHE_ENTRIES:
            cache.popitem(last=False)

    def _after_transition(self) -> None:
        self._publish_status()

    def _publish_status(self) -> None:
        """Publish a full generator state snapshot on generator.status."""
        tool_names = [
            s.get("function", {}).get("name", "")
            for s in self._tool_schemas
            if s.get("function", {}).get("name")
        ]
        self._pub.publish(
            GeneratorStatus(
                instance_id=self._instance_id,
                model=self._active_model,
                temperature=self._options.get("temperature", 0.0),
                num_ctx=self._options.get("num_ctx", 0),
                state=self._sm.state.value,
                token_count=self._token_count,
                tool_names=tool_names,
                system_prompt=self._system_prompt,
            ),
            sender_id=self.id,
        )

    def _request_schemas(self) -> None:
        self._pub.publish(ToolSchemaRequest(), sender_id=self.id)

    def _register_tool_schema(self, schema: dict) -> None:
        """Add or replace a tool schema in the registry."""
        name = schema.get("function", {}).get("name", "")
        if not name:
            return
        self._tool_schemas = [s for s in self._tool_schemas if s.get("function", {}).get("name") != name]
        self._tool_schemas.append(schema)
        logger.info("GeneratorAgent: registered tool %r (total: %d)", name, len(self._tool_schemas))
        self._publish_status()


