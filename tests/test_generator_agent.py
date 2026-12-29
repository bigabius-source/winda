"""Unit tests for GeneratorAgent — no live Ollama required."""

import threading
from unittest.mock import MagicMock, patch
import pytest

from local.agents.generator_actions import GeneratorAction
from local.agents.generator_agent import GeneratorAgent
from local.agents.generator_states import GeneratorState
from local.protocol.envelope import MessageEnvelope
from local.protocol.subjects import CRITIQUE, QUERY_CANCELLED, TRANSPORT_PROBE
from local.services.conversation_service import ConversationService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ollama_response(content: str, thinking: str = "", tool_calls=None):
    """Return a one-item iterable that mimics ollama.chat(stream=True).

    Each item is a chunk with .message.content, .message.thinking,
    .message.tool_calls matching what the streaming API yields.
    A single chunk with all content simulates a complete response.
    """
    chunk = MagicMock()
    chunk.message.content = content
    chunk.message.thinking = thinking or None
    chunk.message.tool_calls = tool_calls or None
    return [chunk]


def _make_agent(model="test-model", system_prompt="", tool_schemas=None) -> GeneratorAgent:
    """Create a GeneratorAgent with patched bus connections."""
    with patch("local.agents.generator_agent.make_participant_bus") as mock_bus, \
         patch("local.agents.generator_agent.get_config") as mock_cfg:
        mock_cfg.return_value = {
            "model": model,
            "num_ctx": 8192,
            "temperature": 0.7,
            "max_tool_iterations": 5,
            "tool_timeout": 20,
            "max_attachment_chars": 32000,
            "system_prompt": system_prompt,
            "tools": tool_schemas or [],
        }
        mock_pub = MagicMock()
        mock_sub = MagicMock()
        mock_bus.return_value = (mock_pub, mock_sub)
        mock_dispatcher = MagicMock()
        mock_dispatcher.execute.return_value = ("", False)
        agent = GeneratorAgent(model=model, conversation_service=ConversationService(persist_path=":memory:"), tool_dispatcher=mock_dispatcher)
        agent._pub = mock_pub
        agent._sub = mock_sub
        agent._ollama_client = MagicMock()
    return agent


def test_tool_timeout_covers_manual_google_captcha_window():
    agent = _make_agent()
    agent._tool_schemas = [{"function": {"name": "web_search"}}]
    # Only the Google search call gets the manual CAPTCHA wait budget.
    assert agent._tool_timeout == 20
    assert agent._tool_timeout_for("web_search") == 294
    assert agent._tool_timeout_for("web_fetch") == 20


@pytest.mark.parametrize("alias", ["google_search", "search_web"])
def test_google_search_alias_timeout_covers_manual_captcha_window(alias):
    agent = _make_agent()
    agent._tool_schemas = [{"function": {"name": "web_search"}}]
    search_config = {
        "provider": "noapi_google",
        "timeout": 30,
        "manual_captcha_timeout": 300,
    }
    with patch(
        "local.agents.generator_agent.get_config",
        return_value=search_config,
    ):
        assert agent._tool_timeout_for(alias) == 294


# ---------------------------------------------------------------------------
# _build_messages
# ---------------------------------------------------------------------------

class TestBuildMessages:
    def test_first_turn_no_system(self):
        agent = _make_agent()
        msgs = agent._build_messages("hello", session_id="s1")
        assert msgs == [{"role": "user", "content": "hello"}]

    def test_first_turn_with_system_prompt(self):
        agent = _make_agent(system_prompt="You are helpful.")
        msgs = agent._build_messages("hello", session_id="s1")
        assert msgs[0] == {"role": "system", "content": "You are helpful."}
        assert msgs[-1] == {"role": "user", "content": "hello"}

    def test_multi_turn_history_included(self):
        agent = _make_agent()
        agent._conv.append_turn("s1", "what is 2+2?", "4")
        msgs = agent._build_messages("and times 3?", session_id="s1")
        assert msgs[0] == {"role": "user", "content": "what is 2+2?"}
        assert msgs[1] == {"role": "assistant", "content": "4"}
        assert msgs[-1] == {"role": "user", "content": "and times 3?"}

    def test_system_prompt_added_even_with_history(self):
        agent = _make_agent(system_prompt="You are helpful.")
        agent._conv.append_turn("s1", "prior", "answer")
        msgs = agent._build_messages("follow-up", session_id="s1")
        assert msgs[0] == {"role": "system", "content": "You are helpful."}
        assert msgs[1] == {"role": "user", "content": "prior"}
        assert msgs[-1] == {"role": "user", "content": "follow-up"}

    def test_no_session_id_no_history(self):
        agent = _make_agent()
        msgs = agent._build_messages("hello", session_id=None)
        assert msgs == [{"role": "user", "content": "hello"}]

    def test_no_attachments_unchanged(self):
        agent = _make_agent()
        msgs = agent._build_messages("hello", session_id=None, attachments=[])
        assert msgs == [{"role": "user", "content": "hello"}]

    def test_text_attachment_prepended(self):
        agent = _make_agent()
        att = {"type": "text", "name": "notes.txt", "data": "secret phrase xyz"}
        msgs = agent._build_messages("What does the file say?", session_id=None, attachments=[att])
        user_msg = msgs[-1]
        assert user_msg["role"] == "user"
        assert "[Attached: notes.txt]" in user_msg["content"]
        assert "secret phrase xyz" in user_msg["content"]
        assert "What does the file say?" in user_msg["content"]
        assert "images" not in user_msg

    def test_text_attachment_truncated_to_max_chars(self):
        agent = _make_agent()
        long_text = "x" * 20000
        att = {"type": "text", "name": "big.txt", "data": long_text}
        with patch("local.agents.generator_agent.get_config") as mock_cfg:
            mock_cfg.return_value = {"max_attachment_chars": 100}
            msgs = agent._build_messages("query", session_id=None, attachments=[att])
        content = msgs[-1]["content"]
        assert "x" * 100 in content
        assert "x" * 101 not in content

    def test_image_attachment_goes_to_images_field(self):
        agent = _make_agent()
        att = {"type": "image", "name": "photo.png", "data": "base64data=="}
        msgs = agent._build_messages("What do you see?", session_id=None, attachments=[att])
        user_msg = msgs[-1]
        assert user_msg["images"] == ["base64data=="]
        assert user_msg["content"] == "What do you see?"

    def test_mixed_text_and_image_attachments(self):
        agent = _make_agent()
        atts = [
            {"type": "text",  "name": "notes.txt", "data": "some context"},
            {"type": "image", "name": "diagram.png", "data": "imgdata=="},
        ]
        msgs = agent._build_messages("Explain this", session_id=None, attachments=atts)
        user_msg = msgs[-1]
        assert "[Attached: notes.txt]" in user_msg["content"]
        assert "some context" in user_msg["content"]
        assert "Explain this" in user_msg["content"]
        assert user_msg["images"] == ["imgdata=="]

    def test_error_attachments_skipped(self):
        agent = _make_agent()
        atts = [{"type": "error", "name": "bad.zip"}]
        msgs = agent._build_messages("hello", session_id=None, attachments=atts)
        user_msg = msgs[-1]
        assert user_msg["content"] == "hello"
        assert "images" not in user_msg


# ---------------------------------------------------------------------------
# _generate (mocked ollama.chat)
# ---------------------------------------------------------------------------

class TestGenerate:
    def test_retries_without_thinking_when_model_rejects_it(self):
        agent = _make_agent()
        agent._ollama_client.chat.side_effect = [
            RuntimeError("model does not support thinking"),
            _make_ollama_response("Recovered"),
        ]

        answer, _, _, _ = agent._generate(
            [{"role": "user", "content": "hello"}], "think-fallback"
        )

        assert answer == "Recovered"
        assert [call.kwargs["think"] for call in agent._ollama_client.chat.call_args_list] == [True, False]

    def test_ollama_client_uses_finite_timeout(self):
        agent = _make_agent()
        agent._ollama_client = None
        with patch("ollama.Client") as client_factory:
            client = agent._get_ollama_client()
        client_factory.assert_called_once_with(timeout=120.0)
        assert client is client_factory.return_value

    def test_simple_answer(self):
        agent = _make_agent()
        mock_resp = _make_ollama_response("Paris", thinking="France → Paris")
        with patch.object(agent._ollama_client, "chat", return_value=mock_resp):
            answer, thinking, tool_calls, _ = agent._generate(
                [{"role": "user", "content": "Capital of France?"}], "corr-1"
            )
        assert answer == "Paris"
        assert thinking == "France → Paris"
        assert tool_calls == []

    def test_thinking_empty_when_none(self):
        agent = _make_agent()
        # thinking=None in model_dump() — raw_msg.get("thinking") returns None
        mock_resp = _make_ollama_response("42", thinking="")
        with patch.object(agent._ollama_client, "chat", return_value=mock_resp):
            _, thinking, _, _ = agent._generate(
                [{"role": "user", "content": "?"}], "corr-2"
            )
        assert thinking == ""

    def test_state_machine_returns_to_generating_after_generate(self):
        agent = _make_agent()
        agent._sm._state = GeneratorState.GENERATING
        mock_resp = _make_ollama_response("hello")
        with patch.object(agent._ollama_client, "chat", return_value=mock_resp):
            agent._generate([{"role": "user", "content": "hi"}], "c")
        assert agent._sm.state == GeneratorState.GENERATING


# ---------------------------------------------------------------------------
# _handle_query (integration — mocked ollama + bus)
# ---------------------------------------------------------------------------

class TestHandleQuery:
    def _make_query_envelope(self, query, session_id="sess-1", query_id="qid-1"):
        from local.protocol.envelope import MessageEnvelope
        return MessageEnvelope.create(
            message_type="query",
            subject="query.received",
            sender_id="test",
            payload={"query": query, "session_id": session_id, "query_id": query_id},
            correlation_id=query_id,
            metadata={"session_id": session_id},
        )

    def test_publishes_response_generation(self):
        agent = _make_agent()
        mock_resp = _make_ollama_response("4", thinking="trivial")
        with patch.object(agent._ollama_client, "chat", return_value=mock_resp):
            agent._handle_query(self._make_query_envelope("what is 2+2?"))

        publish_calls = agent._pub.publish.call_args_list
        subjects = [c.args[0].subject for c in publish_calls]
        assert "response.generation" in subjects
        assert "answer.dialog" in subjects

    def test_response_generation_payload(self):
        agent = _make_agent()
        mock_resp = _make_ollama_response("4", thinking="2+2=4")
        with patch.object(agent._ollama_client, "chat", return_value=mock_resp):
            agent._handle_query(self._make_query_envelope("what is 2+2?"))

        rg_call = next(
            c for c in agent._pub.publish.call_args_list
            if c.args[0].subject == "response.generation"
        )
        msg = rg_call.args[0]
        assert msg.answer == "4"
        assert msg.thinking == "2+2=4"
        assert msg.tool_calls == []

    def test_conversation_history_updated(self):
        agent = _make_agent()
        mock_resp = _make_ollama_response("Jane Austen")
        with patch.object(agent._ollama_client, "chat", return_value=mock_resp):
            agent._handle_query(self._make_query_envelope(
                "Who wrote Pride and Prejudice?", session_id="s-hist"
            ))
        history = agent._conv.get_history("s-hist")
        assert history[0] == {"role": "user", "content": "Who wrote Pride and Prejudice?", "query_id": "qid-1"}
        assert history[1] == {"role": "assistant", "content": "Jane Austen", "query_id": "qid-1", "model": "test-model", "prompt_tokens": 0}

    def test_exhausting_tool_iterations_publishes_visible_error(self):
        agent = _make_agent()
        tc = [{"function": {"name": "web_search", "arguments": {"query": "repeat"}}}]
        tool_resp = _make_ollama_response("", tool_calls=tc)
        with patch.object(agent._ollama_client, "chat", side_effect=[tool_resp] * agent._max_tool_iters):
            agent._handle_query(self._make_query_envelope("question", session_id="s-empty-answer"))

        response = next(
            call.args[0] for call in agent._pub.publish.call_args_list
            if call.args[0].subject == "response.generation"
        )
        assert response.error is True
        assert response.answer.startswith("[error:")
        assert agent._conv.get_history("s-empty-answer")[-1]["content"].startswith("[error:")

    def test_tool_call_exchange_saved_in_history(self):
        """Tool calls and results from turn 1 must appear in history for turn 2."""
        agent = _make_agent()
        tc = [{"function": {"name": "web_search", "arguments": {"query": "Jane Austen"}}}]
        tool_resp = _make_ollama_response("", tool_calls=tc)
        final_resp = _make_ollama_response("Jane Austen was born in 1775.")
        with patch.object(agent._ollama_client, "chat", side_effect=[tool_resp, final_resp]):
            with patch.object(agent._tool_dispatcher, "execute", return_value=("result: Jane Austen born 1775", False)) as execute_mock:
                agent._handle_query(self._make_query_envelope("When was Jane Austen born?", session_id="s-tool"))
        assert execute_mock.call_args.args[2] == "qid-1"
        assert execute_mock.call_args.kwargs["timeout"] == 294
        assert execute_mock.call_args.kwargs["session_id"] == "s-tool"
        history = agent._conv.get_history("s-tool")
        roles = [m["role"] for m in history]
        # Must contain: user, assistant (tool call), tool result, assistant (final answer)
        assert roles == ["user", "assistant", "tool", "assistant"]
        assert history[0]["content"] == "When was Jane Austen born?"
        assert history[-1]["content"] == "Jane Austen was born in 1775."
        # Thinking must be stripped from stored assistant turns
        assert all("thinking" not in m for m in history)

    @pytest.mark.parametrize("failure_point", ["context_biscuit", "message_build"])
    def test_preparation_failure_publishes_error_response(self, failure_point):
        agent = _make_agent()
        envelope = self._make_query_envelope("question", session_id="s-preparation-error")

        if failure_point == "context_biscuit":
            patcher = patch.object(
                agent._conv, "write_context_biscuit",
                side_effect=OSError("context store unavailable"),
            )
        else:
            patcher = patch.object(
                agent, "_build_messages",
                side_effect=ValueError("invalid attachment metadata"),
            )

        with patcher:
            agent._handle_query(envelope)

        response = next(
            call.args[0] for call in agent._pub.publish.call_args_list
            if call.args[0].subject == "response.generation"
        )
        assert response.error is True
        assert response.answer == "[error: request preparation failed.]"
        assert response.query_id == "qid-1"
        assert response.session_id == "s-preparation-error"
        assert agent._sm.state == GeneratorState.IDLE

    def test_state_machine_returns_to_idle(self):
        agent = _make_agent()
        mock_resp = _make_ollama_response("ok")
        with patch.object(agent._ollama_client, "chat", return_value=mock_resp):
            agent._handle_query(self._make_query_envelope("hi"))
        assert agent._sm.state == GeneratorState.IDLE

    def test_error_resets_state_machine(self):
        agent = _make_agent()
        with patch.object(agent._ollama_client, "chat", side_effect=RuntimeError("connection refused")):
            agent._handle_query(self._make_query_envelope("hi"))
        assert agent._sm.state == GeneratorState.IDLE

    def test_error_publishes_response_generation(self):
        agent = _make_agent()
        with patch.object(agent._ollama_client, "chat", side_effect=RuntimeError("timeout")):
            agent._handle_query(self._make_query_envelope("hi"))
        subjects = [c.args[0].subject for c in agent._pub.publish.call_args_list]
        assert "response.generation" in subjects


# ---------------------------------------------------------------------------
# _publish_status
# ---------------------------------------------------------------------------

class TestPublishStatus:
    def test_publishes_generator_status_subject(self):
        agent = _make_agent()
        agent._pub.publish.reset_mock()
        agent._publish_status()
        subjects = [c.args[0].subject for c in agent._pub.publish.call_args_list]
        assert "generator.status" in subjects

    def test_payload_contains_required_fields(self):
        agent = _make_agent(model="test-model", system_prompt="Be helpful.")
        agent._publish_status()
        status_call = next(
            c for c in agent._pub.publish.call_args_list
            if c.args[0].subject == "generator.status"
        )
        msg = status_call.args[0]
        assert msg.model == "test-model"
        assert msg.state == "idle"
        assert msg.system_prompt == "Be helpful."
        assert msg.instance_id
        assert msg.num_ctx
        assert msg.temperature is not None
        assert msg.token_count is not None
        assert msg.tool_names is not None

    def test_tool_names_reflect_registered_schemas(self):
        agent = _make_agent()
        agent._tool_schemas = [
            {"function": {"name": "web_search"}},
            {"function": {"name": "search_memory"}},
        ]
        agent._publish_status()
        status_call = next(
            c for c in agent._pub.publish.call_args_list
            if c.args[0].subject == "generator.status"
        )
        assert set(status_call.args[0].tool_names) == {"web_search", "search_memory"}

    def test_instance_id_from_config(self):
        with patch("local.agents.generator_agent.make_participant_bus") as mock_bus, \
             patch("local.agents.generator_agent.get_config") as mock_cfg:
            def _cfg(name):
                if name == "system":
                    return {"instance_id": "my-test-instance"}
                return {"model": "m", "num_ctx": 8192, "temperature": 0.1,
                        "max_tool_iterations": 5, "tool_timeout": 20,
                        "max_attachment_chars": 32000, "system_prompt": "", "tools": []}
            mock_cfg.side_effect = _cfg
            mock_pub = MagicMock()
            mock_bus.return_value = (mock_pub, MagicMock())
            agent = GeneratorAgent(conversation_service=ConversationService(persist_path=":memory:"))
            agent._pub = mock_pub
        assert agent._instance_id == "my-test-instance"

    def test_instance_id_falls_back_to_hostname(self):
        import socket
        with patch("local.agents.generator_agent.make_participant_bus") as mock_bus, \
             patch("local.agents.generator_agent.get_config") as mock_cfg:
            def _cfg(name):
                if name == "system":
                    return {}   # no instance_id key
                return {"model": "m", "num_ctx": 8192, "temperature": 0.1,
                        "max_tool_iterations": 5, "tool_timeout": 20,
                        "max_attachment_chars": 32000, "system_prompt": "", "tools": []}
            mock_cfg.side_effect = _cfg
            mock_pub = MagicMock()
            mock_bus.return_value = (mock_pub, MagicMock())
            agent = GeneratorAgent(conversation_service=ConversationService(persist_path=":memory:"))
        assert agent._instance_id == socket.gethostname()

    def test_status_published_on_tool_registration(self):
        agent = _make_agent()
        agent._pub.publish.reset_mock()
        agent._register_tool_schema({"function": {"name": "web_search", "description": "search"}})
        subjects = [c.args[0].subject for c in agent._pub.publish.call_args_list]
        assert "generator.status" in subjects


class TestPinnedFactsIsolation:
    def test_build_messages_uses_only_facts_passed_for_current_request(self):
        agent = _make_agent(system_prompt="Be helpful.")
        alice = [{"fact": "Alice private detail", "reason": ""}]
        bob = [{"fact": "Bob private detail", "reason": ""}]

        alice_messages = agent._build_messages("hi", None, pinned_facts=alice)
        bob_messages = agent._build_messages("hi", None, pinned_facts=bob)

        assert "Alice private detail" in alice_messages[0]["content"]
        assert "Bob private detail" not in alice_messages[0]["content"]
        assert "Bob private detail" in bob_messages[0]["content"]
        assert "Alice private detail" not in bob_messages[0]["content"]


class TestSessionStateCaches:
    def test_persona_cache_is_bounded_and_refreshes_recent_sessions(self, monkeypatch):
        import local.agents.generator_agent as generator_module

        monkeypatch.setattr(generator_module, "_MAX_SESSION_CACHE_ENTRIES", 2)
        agent = _make_agent(system_prompt="You are helpful.{persona_clause}")
        agent._remember_session_state(agent._active_persona, "s1", "persona-one")
        agent._remember_session_state(agent._active_persona, "s2", "persona-two")

        messages = agent._build_messages("hello", session_id="s1")
        assert "persona-one" in messages[0]["content"]

        agent._remember_session_state(agent._active_persona, "s3", "persona-three")

        assert list(agent._active_persona) == ["s1", "s3"]
        assert "s2" not in agent._active_persona

    def test_critique_cache_is_bounded_and_refreshes_recent_sessions(self, monkeypatch):
        import local.agents.generator_agent as generator_module

        monkeypatch.setattr(generator_module, "_MAX_SESSION_CACHE_ENTRIES", 2)
        agent = _make_agent(system_prompt="You are helpful.")
        for session_id in ("s1", "s2"):
            envelope = MessageEnvelope.create(
                message_type="critique",
                subject=CRITIQUE,
                sender_id="critic",
                payload={
                    "score": 2,
                    "feedback": f"feedback-{session_id}",
                    "query": "question",
                    "answer": "answer",
                    "session_id": session_id,
                    "query_id": f"query-{session_id}",
                    "rubric_name": "quality",
                },
            )
            agent._handle_critique(envelope)

        agent._build_messages("next question", session_id="s1")
        agent._handle_critique(MessageEnvelope.create(
            message_type="critique",
            subject=CRITIQUE,
            sender_id="critic",
            payload={
                "score": 2,
                "feedback": "feedback-s3",
                "query": "question",
                "answer": "answer",
                "session_id": "s3",
                "query_id": "query-s3",
                "rubric_name": "quality",
            },
        ))

        assert list(agent._last_critique) == ["s1", "s3"]
        assert "s2" not in agent._last_critique


class TestConfigReload:
    def test_partial_config_preserves_existing_temperature_and_model(self):
        agent = _make_agent(model="existing-model")
        original_temperature = agent._options["temperature"]

        with patch("local.agents.generator_agent.get_config", return_value={"top_p": 0.8}):
            agent._handle_config_reload()

        assert agent._model == "existing-model"
        assert agent._options["temperature"] == original_temperature
        assert agent._options["top_p"] == 0.8
        assert agent._tool_timeout_for("web_search") == 294

    def test_reload_updates_tool_limits_and_native_prompts(self):
        agent = _make_agent(model="existing-model")
        cfg = {
            "tool_timeout": 5,
            "max_tool_iterations": 2,
            "native_system_prompt": "Native prompt",
            "post_tool_think_prefill": "think",
            "native_tools": ["web_fetch"],
        }
        with patch("local.agents.generator_agent.get_config", return_value=cfg):
            agent._handle_config_reload()

        assert agent._tool_timeout == 5
        assert agent._tool_dispatcher._tool_timeout == 5
        assert agent._max_tool_iters == 2
        assert agent._native_system_prompt == "Native prompt"
        assert agent._post_tool_prefill == "think"
        assert agent._native_tool_names == {"web_fetch"}


class TestDispatchResilience:
    def test_unexpected_dispatch_error_does_not_escape_receive_loop(self):
        agent = _make_agent()
        with patch.object(agent, "_dispatch", side_effect=RuntimeError("bad event")):
            agent._dispatch_safely(MagicMock(subject="config.reload"))


class TestInterruptedGeneration:
    def test_partial_stream_is_persisted_with_user_message(self):
        agent = _make_agent()

        def broken_stream(**kwargs):
            first = MagicMock()
            first.message.content = "partial answer"
            first.message.thinking = None
            first.message.tool_calls = None
            yield first
            raise RuntimeError("connection dropped")

        with patch.object(agent._ollama_client, "chat", side_effect=broken_stream):
            agent._handle_query(TestHandleQuery()._make_query_envelope("question", session_id="s-partial"))

        history = agent._conv.get_history("s-partial")
        assert history == [
            {"role": "user", "content": "question", "query_id": "qid-1"},
            {"role": "assistant", "content": "partial answer"},
        ]
        assert agent._sm.state == GeneratorState.IDLE
        response = next(
            c.args[0] for c in agent._pub.publish.call_args_list
            if c.args[0].subject == "response.generation"
        )
        assert response.error is True
        assert response.answer == "partial answer"

    def test_failure_before_first_token_still_preserves_user_prompt(self):
        agent = _make_agent()
        with patch.object(agent._ollama_client, "chat", side_effect=RuntimeError("connection refused")):
            agent._handle_query(TestHandleQuery()._make_query_envelope("question", session_id="s-no-token"))

        assert agent._conv.get_history("s-no-token") == [
            {"role": "user", "content": "question", "query_id": "qid-1"},
        ]

    def test_vision_model_is_reset_after_generation_failure(self):
        agent = _make_agent()
        agent._models["vision"] = "test-vision-model"
        envelope = TestHandleQuery()._make_query_envelope("describe this image", session_id="s-vision-fail")
        envelope.payload["attachments"] = [
            {"type": "image", "name": "image.png", "data": "aGVsbG8="}
        ]

        with patch.object(agent._ollama_client, "chat", side_effect=RuntimeError("vision model unavailable")):
            agent._handle_query(envelope)

        response = next(
            call.args[0] for call in agent._pub.publish.call_args_list
            if call.args[0].subject == "response.generation"
        )
        assert response.model == "test-vision-model"
        assert response.error is True
        assert agent._active_model == agent._model

    def test_tool_dispatch_exception_is_saved_as_tool_result(self):
        agent = _make_agent()
        tc = [{"function": {"name": "lookup", "arguments": {}}}]
        tool_response = _make_ollama_response("", tool_calls=tc)
        final_response = _make_ollama_response("Recovered answer")
        agent._tool_dispatcher.execute.side_effect = RuntimeError("tool crashed")
        with patch.object(agent._ollama_client, "chat", side_effect=[tool_response, final_response]):
            agent._handle_query(TestHandleQuery()._make_query_envelope("question", session_id="s-tool-error"))

        history = agent._conv.get_history("s-tool-error")
        assert [m["role"] for m in history] == ["user", "assistant", "tool", "assistant"]
        assert history[2]["content"].startswith("[error: tool lookup failed:")
        assert history[-1]["content"] == "Recovered answer"



def test_generate_rejects_expired_request_deadline(monkeypatch):
    import local.agents.generator_agent as generator_module

    agent = _make_agent()
    monkeypatch.setattr(generator_module.time, "monotonic", lambda: 10.0)
    with pytest.raises(TimeoutError, match="deadline exceeded"):
        agent._generate([], "correlation-1", deadline=9.0)



def test_query_cancellation_interrupts_the_active_request():
    agent = _make_agent()
    agent._begin_query("query-cancel")

    envelope = MessageEnvelope.create(
        message_type="query_cancelled",
        subject=QUERY_CANCELLED,
        sender_id="local-session",
        payload={"query_id": "query-cancel"},
        correlation_id="query-cancel",
    )
    agent._handle_query_cancelled(envelope)

    assert agent._active_cancel_event.is_set()



@pytest.mark.parametrize("summary_role", ["system", "assistant"])
def test_build_messages_folds_current_and_legacy_compaction_summaries_into_system(summary_role, monkeypatch):
    agent = _make_agent(system_prompt="Be helpful.")
    agent._conv.get_history = MagicMock(return_value=[
        {"role": summary_role, "content": "[SUMMARY] Earlier conversation"},
        {"role": "user", "content": "Recent question"},
        {"role": "assistant", "content": "Recent answer"},
    ])

    def config(name):
        if name == "compaction":
            return {"summary_prefix": "[SUMMARY]"}
        return {"max_attachment_chars": 8000}

    monkeypatch.setattr("local.agents.generator_agent.get_config", config)
    messages = agent._build_messages("Follow up", session_id="session-1")

    assert messages[0]["role"] == "system"
    assert "Be helpful." in messages[0]["content"]
    assert "[SUMMARY] Earlier conversation" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "Recent question"}
    assert messages[2] == {"role": "assistant", "content": "Recent answer"}
    assert not any(
        message.get("role") == "assistant"
        and (message.get("content") or "").startswith("[SUMMARY]")
        for message in messages
    )



def test_cancellation_listener_uses_a_thread_owned_publisher(monkeypatch):
    agent = GeneratorAgent.__new__(GeneratorAgent)
    monkeypatch.setattr(
        "local.participants.participant.get_config",
        lambda _name: {"id": "generator-test"},
    )
    agent._pub = MagicMock()
    agent._handle_query_cancelled = MagicMock()

    class FakePublisher:
        def __init__(self):
            self.messages = []
            self.closed = False

        def publish(self, message):
            self.messages.append(message)

        def close(self):
            self.closed = True

    publisher = FakePublisher()

    class FakeSubscriber:
        def __init__(self):
            self.calls = 0
            self.closed = False

        def receive_with_timeout(self, _timeout_ms):
            self.calls += 1
            if self.calls == 1:
                probe = publisher.messages[0]
                return MessageEnvelope.create(
                    message_type="transport_probe",
                    subject=TRANSPORT_PROBE,
                    sender_id="proxy",
                    payload={},
                    correlation_id=probe.correlation_id,
                )
            raise RuntimeError("stop listener test")

        def close(self):
            self.closed = True

    subscriber = FakeSubscriber()
    monkeypatch.setattr(
        "local.agents.generator_agent.ZmqSubscriber",
        lambda *args, **kwargs: subscriber,
    )
    monkeypatch.setattr(
        "local.agents.generator_agent.ZmqPublisher",
        lambda *args, **kwargs: publisher,
    )
    monkeypatch.setattr("local.agents.generator_agent.time.sleep", lambda _seconds: None)
    ready = threading.Event()
    failed = threading.Event()

    agent._listen_for_cancellations(ready, failed)

    assert ready.is_set()
    assert len(publisher.messages) == 1
    assert publisher.messages[0].subject == TRANSPORT_PROBE
    agent._pub.publish.assert_not_called()
    assert publisher.closed is True
    assert subscriber.closed is True
    assert failed.is_set()



def test_generator_refuses_to_process_queries_without_cancellation_listener():
    agent = _make_agent()
    with patch.object(agent, "_start_cancellation_listener", return_value=False):
        with patch.object(agent, "_request_schemas") as request_schemas:
            with patch.object(agent, "_publish_status") as publish_status:
                agent.run()

    request_schemas.assert_not_called()
    publish_status.assert_not_called()



def test_generate_enforces_total_tool_call_limit_across_iterations():
    agent = _make_agent()
    agent._sm._state = GeneratorState.GENERATING
    agent._max_tool_iters = 3
    agent._max_tool_calls = 2
    calls = [
        {"function": {"name": "lookup", "arguments": {"item": "one"}}},
        {"function": {"name": "lookup", "arguments": {"item": "two"}}},
    ]
    responses = [
        _make_ollama_response("", tool_calls=calls),
        _make_ollama_response("", tool_calls=calls),
        _make_ollama_response("Final answer"),
    ]
    messages = [{"role": "user", "content": "question"}]
    with patch.object(agent._ollama_client, "chat", side_effect=responses):
        with patch.object(agent._tool_dispatcher, "execute", return_value=("ok", False)) as execute:
            answer, _, tool_log, _ = agent._generate(messages, "query-id")

    assert answer == "Final answer"
    assert execute.call_count == 2
    assert len(tool_log) == 4
    assert tool_log[2]["result"].startswith("[error: maximum tool calls per query (2)")
    assert tool_log[3]["result"].startswith("[error: maximum tool calls per query (2)")



def test_generate_disables_ollama_thinking_when_setting_is_false():
    agent = _make_agent()
    agent._think = False
    response = _make_ollama_response("Direct answer")
    ollama_client = MagicMock()
    ollama_client.chat.return_value = response
    with patch.object(agent, "_get_ollama_client", return_value=ollama_client):
        answer, thinking, _, _ = agent._generate(
            [{"role": "user", "content": "hello"}], "think-disabled"
        )

    assert answer == "Direct answer"
    assert thinking == ""
    assert ollama_client.chat.call_args.kwargs["think"] is False


def test_config_reload_applies_disabled_thinking_setting():
    agent = _make_agent()
    agent._think = True
    with patch(
        "local.agents.generator_agent.get_config",
        return_value={"think": False},
    ):
        agent._handle_config_reload()

    assert agent._think is False
