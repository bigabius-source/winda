"""Unit tests for MemoryAgent — MemoryService, OllamaBackend, and bus are fully mocked."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, call, patch

import pytest

from local.agents.memory_agent import MemoryAgent
from local.agents.memory_agent_actions import MemoryAgentAction
from local.agents.memory_agent_states import MemoryAgentState
from local.agents.memory_agent_transitions import MemoryAgentStateMachine


def _make_agent() -> tuple[MemoryAgent, MagicMock, MagicMock]:
    mock_memory = MagicMock()
    mock_memory.search_episodic.return_value = []
    mock_llm = MagicMock()
    with patch("local.agents.memory_agent.make_participant_bus", return_value=(MagicMock(), MagicMock())):
        agent = MemoryAgent(memory_service=mock_memory, llm=mock_llm)
    return agent, mock_memory, mock_llm


def _make_envelope(query: str, answer: str, error: bool = False, query_id: str = "") -> MagicMock:
    env = MagicMock()
    env.subject = "response.generation"
    env.payload = {"query": query, "answer": answer, "error": error, "query_id": query_id}
    env.metadata = {}
    return env


class TestBackgroundDispatch:
    def test_generation_is_queued_without_blocking_dispatch(self):
        agent, memory, llm = _make_agent()
        llm.chat.return_value = ('{"intent": "fact", "entities": []}', "")
        agent._dispatch(_make_envelope("Q", "A"))
        assert agent._background_queue.maxsize == 128
        assert agent._background_queue.qsize() == 1
        llm.chat.assert_not_called()
        queued = agent._background_queue.get_nowait()
        agent._handle_generation(queued)
        agent._background_queue.task_done()
        memory.write_episodic.assert_called_once()


# ------------------------------------------------------------------
# State machine
# ------------------------------------------------------------------

class TestStateMachine:
    def test_initial_state_is_idle(self):
        sm = MemoryAgentStateMachine()
        assert sm.state == MemoryAgentState.IDLE

    def test_start_ingest_transitions_to_ingesting(self):
        sm = MemoryAgentStateMachine()
        sm.transition(MemoryAgentAction.START_INGEST)
        assert sm.state == MemoryAgentState.INGESTING

    def test_complete_transitions_back_to_idle(self):
        sm = MemoryAgentStateMachine()
        sm.transition(MemoryAgentAction.START_INGEST)
        sm.transition(MemoryAgentAction.COMPLETE)
        assert sm.state == MemoryAgentState.IDLE

    def test_invalid_transition_raises(self):
        sm = MemoryAgentStateMachine()
        with pytest.raises(ValueError, match="Illegal transition"):
            sm.transition(MemoryAgentAction.COMPLETE)  # invalid from IDLE

    def test_update_score_path(self):
        sm = MemoryAgentStateMachine()
        sm.transition(MemoryAgentAction.UPDATE_SCORE)
        assert sm.state == MemoryAgentState.UPDATING_SCORE
        sm.transition(MemoryAgentAction.COMPLETE)
        assert sm.state == MemoryAgentState.IDLE


# ------------------------------------------------------------------
# Ingest happy path
# ------------------------------------------------------------------

class TestIngestHappyPath:
    def test_calls_write_episodic_with_query_and_answer(self):
        agent, mock_memory, mock_llm = _make_agent()
        mock_llm.chat.return_value = ('{"intent": "fact", "entities": ["Python"]}', "")
        agent._handle_generation(_make_envelope("what is Python?", "A language."))
        mock_memory.write_episodic.assert_called_once()
        args = mock_memory.write_episodic.call_args
        assert args.args[0] == "what is Python?"
        assert args.args[1] == "A language."

    def test_metadata_includes_intent_and_entities(self):
        agent, mock_memory, mock_llm = _make_agent()
        mock_llm.chat.return_value = ('{"intent": "fact", "entities": ["Python", "Alice"]}', "")
        agent._handle_generation(_make_envelope("Q", "A"))
        meta = mock_memory.write_episodic.call_args.kwargs.get("metadata") or \
               mock_memory.write_episodic.call_args.args[2]
        assert meta["intent"] == "fact"
        assert "Python" in meta["entities"]

    def test_state_returns_to_idle_after_ingest(self):
        agent, mock_memory, mock_llm = _make_agent()
        mock_llm.chat.return_value = ('{"intent": "fact", "entities": []}', "")
        agent._handle_generation(_make_envelope("Q", "A"))
        assert agent._sm.state == MemoryAgentState.IDLE

    def test_passes_query_id_to_write_episodic(self):
        agent, mock_memory, mock_llm = _make_agent()
        mock_llm.chat.return_value = ('{"intent": "fact", "entities": []}', "")
        agent._handle_generation(_make_envelope("Q", "A", query_id="test-qid-abc"))
        kwargs = mock_memory.write_episodic.call_args.kwargs
        assert kwargs.get("query_id") == "test-qid-abc"


# ------------------------------------------------------------------
# Classification failures — engram still written
# ------------------------------------------------------------------

class TestClassificationFallback:
    def test_writes_engram_when_llm_returns_empty(self):
        agent, mock_memory, mock_llm = _make_agent()
        mock_llm.chat.return_value = ("", "")
        agent._handle_generation(_make_envelope("Q", "A"))
        mock_memory.write_episodic.assert_called_once()

    def test_writes_engram_when_json_is_malformed(self):
        agent, mock_memory, mock_llm = _make_agent()
        mock_llm.chat.return_value = ("not json at all", "")
        agent._handle_generation(_make_envelope("Q", "A"))
        mock_memory.write_episodic.assert_called_once()

    def test_writes_engram_when_classification_model_raises(self):
        agent, mock_memory, mock_llm = _make_agent()
        mock_llm.chat.side_effect = RuntimeError("classification model unavailable")

        agent._handle_generation(_make_envelope("Q", "A", query_id="query-1"))

        mock_memory.write_episodic.assert_called_once()
        assert mock_memory.write_episodic.call_args.kwargs["query_id"] == "query-1"

    def test_bad_classification_still_records_user_scope(self):
        agent, mock_memory, mock_llm = _make_agent()
        mock_llm.chat.return_value = ("", "")
        agent._handle_generation(_make_envelope("Q", "A"))
        meta = mock_memory.write_episodic.call_args.args[2] \
               if len(mock_memory.write_episodic.call_args.args) > 2 \
               else mock_memory.write_episodic.call_args.kwargs.get("metadata", {})
        assert meta == {"user_id": "default"}

    def test_unknown_intent_value_passes_through(self):
        agent, _, mock_llm = _make_agent()
        mock_llm.chat.return_value = ('{"intent": "unknown_garbage", "entities": []}', "")
        result = agent._classify("Q", "A")
        assert result["intent"] == "unknown_garbage"

    def test_state_returns_to_idle_after_write_failure(self):
        agent, mock_memory, mock_llm = _make_agent()
        mock_llm.chat.return_value = ('{"intent": "fact", "entities": []}', "")
        mock_memory.write_episodic.side_effect = RuntimeError("db down")
        agent._handle_generation(_make_envelope("Q", "A"))
        assert agent._sm.state == MemoryAgentState.IDLE


# ------------------------------------------------------------------
# Skip conditions
# ------------------------------------------------------------------

def _make_critique_envelope(query_id: str = "qid-1", score=4) -> MagicMock:
    env = MagicMock()
    env.subject = "critique.result"
    env.payload = {"query_id": query_id, "score": score, "feedback": "Good answer."}
    return env


# ------------------------------------------------------------------
# _handle_critique
# ------------------------------------------------------------------

class TestHandleCritique:
    def test_calls_update_engram_score_with_correct_args(self):
        agent, mock_memory, _ = _make_agent()
        agent._handle_critique(_make_critique_envelope("qid-42", score=4))
        mock_memory.update_engram_score.assert_called_once_with(
            "qid-42", 4, "Good answer.", rubric_name="", rubric_text="",
            queue_if_missing=agent._write_enabled,
        )

    def test_does_not_queue_missing_score_when_episodic_writes_are_disabled(self):
        agent, mock_memory, _ = _make_agent()
        agent._write_enabled = False

        agent._handle_critique(_make_critique_envelope())

        mock_memory.update_engram_score.assert_called_once_with(
            "qid-1", 4, "Good answer.", rubric_name="", rubric_text="",
            queue_if_missing=False,
        )

    def test_skips_when_score_is_none(self):
        agent, mock_memory, _ = _make_agent()
        agent._handle_critique(_make_critique_envelope("qid-1", score=None))
        mock_memory.update_engram_score.assert_not_called()

    def test_skips_when_query_id_missing(self):
        agent, mock_memory, _ = _make_agent()
        agent._handle_critique(_make_critique_envelope(query_id="", score=3))
        mock_memory.update_engram_score.assert_not_called()

    def test_state_returns_to_idle_after_update(self):
        agent, _, _ = _make_agent()
        agent._handle_critique(_make_critique_envelope())
        assert agent._sm.state == MemoryAgentState.IDLE

    def test_state_returns_to_idle_on_update_failure(self):
        agent, mock_memory, _ = _make_agent()
        mock_memory.update_engram_score.side_effect = RuntimeError("db error")
        agent._handle_critique(_make_critique_envelope())
        assert agent._sm.state == MemoryAgentState.IDLE


class TestOptionalIngestEnhancementFailures:
    def test_summary_failure_falls_back_to_original_exchange(self):
        agent, mock_memory, _ = _make_agent()
        with patch.object(agent, "_classify", return_value={"intent": "fact", "entities": []}), \
             patch.object(agent, "_summarize", side_effect=RuntimeError("summary unavailable")):
            agent._handle_generation(_make_envelope("Q", "A"))

        mock_memory.write_episodic.assert_called_once()
        assert mock_memory.write_episodic.call_args.kwargs["summary"] is None

    def test_duplicate_lookup_failure_does_not_block_ingest(self):
        agent, mock_memory, _ = _make_agent()
        mock_memory.search_episodic.side_effect = RuntimeError("temporary lookup failure")
        with patch.object(agent, "_classify", return_value={}), \
             patch.object(agent, "_summarize", return_value=None):
            agent._handle_generation(_make_envelope("Q", "A"))

        mock_memory.write_episodic.assert_called_once()
        mock_memory.delete_episodic.assert_not_called()

    def test_merge_failure_preserves_existing_engram(self):
        agent, mock_memory, _ = _make_agent()
        mock_memory.search_episodic.return_value = [{
            "id": "existing-query",
            "content": "older memory",
            "similarity": 0.99,
        }]
        with patch.object(agent, "_classify", return_value={}), \
             patch.object(agent, "_summarize", return_value=None), \
             patch.object(agent, "_merge", side_effect=RuntimeError("merge unavailable")):
            agent._handle_generation(_make_envelope("Q", "A", query_id="new-query"))

        mock_memory.write_episodic.assert_called_once()
        assert mock_memory.write_episodic.call_args.kwargs["summary"] is None
        mock_memory.delete_episodic.assert_not_called()


class TestSkipConditions:
    def test_skips_error_responses(self):
        agent, mock_memory, mock_llm = _make_agent()
        agent._handle_generation(_make_envelope("Q", "A", error=True))
        mock_memory.write_episodic.assert_not_called()
        mock_llm.chat.assert_not_called()

    def test_skips_empty_query(self):
        agent, mock_memory, _ = _make_agent()
        agent._handle_generation(_make_envelope("", "A"))
        mock_memory.write_episodic.assert_not_called()

    def test_skips_empty_answer(self):
        agent, mock_memory, _ = _make_agent()
        agent._handle_generation(_make_envelope("Q", ""))
        mock_memory.write_episodic.assert_not_called()


# ------------------------------------------------------------------
# Classification logic
# ------------------------------------------------------------------

class TestClassify:
    def test_extracts_intent_and_entities(self):
        agent, _, mock_llm = _make_agent()
        mock_llm.chat.return_value = ('{"intent": "procedure", "entities": ["Docker", "FastAPI"]}', "")
        result = agent._classify("how do I run this?", "Use docker compose up.")
        assert result["intent"] == "procedure"
        assert "Docker" in result["entities"]

    def test_handles_json_embedded_in_prose(self):
        agent, _, mock_llm = _make_agent()
        mock_llm.chat.return_value = ('Here is the result: {"intent": "fact", "entities": []} done.', "")
        result = agent._classify("Q", "A")
        assert result["intent"] == "fact"

    def test_returns_empty_dict_on_no_json(self):
        agent, _, mock_llm = _make_agent()
        mock_llm.chat.return_value = ("I cannot classify this.", "")
        result = agent._classify("Q", "A")
        assert result == {}


class TestSimilarityThresholds:
    def test_min_similarity_uses_raw_cosine_not_boosted_score(self):
        from local.protocol.messages import QueryReceived

        agent, memory, _ = _make_agent()
        agent._min_similarity = 0.75
        agent._base_cap = 4
        memory.search_episodic.return_value = [
            {
                "id": "boosted-below-threshold",
                "content": "weak semantic match",
                "score": 0.86,
                "similarity": 0.70,
            },
            {
                "id": "genuine-match",
                "content": "good semantic match",
                "score": 0.82,
                "similarity": 0.82,
            },
        ]
        query = QueryReceived(query="hello", session_id="s1", query_id="q1", user_id="default")
        envelope = query.to_envelope(
            sender_id="test", correlation_id="q1", session_id="s1", user_id="default",
        )

        agent._handle_query_received(envelope)

        published = agent._pub.publish.call_args.args[0]
        assert [item["id"] for item in published.capsules] == ["genuine-match"]
        assert [item["id"] for item in published.candidates] == ["boosted-below-threshold"]

    def test_dedup_threshold_uses_nearest_raw_similarity(self):
        agent, memory, llm = _make_agent()
        agent._dedup_threshold = 0.90
        llm.chat.return_value = ('{"intent": "fact", "entities": []}', "")
        memory.search_episodic.return_value = [{
            "id": "boosted-but-not-near",
            "content": "different engram",
            "score": 1.05,
            "similarity": 0.85,
        }]

        agent._handle_generation(_make_envelope("Q", "A"))

        memory.search_episodic.assert_called_once_with(
            "Q", n=1, user_id="default", sort_by_similarity=True,
        )
        memory.delete_episodic.assert_not_called()
        memory.write_episodic.assert_called_once()

    def test_duplicate_delivery_does_not_delete_existing_engram(self):
        agent, memory, llm = _make_agent()
        query_id = "stable-query-id"
        llm.chat.return_value = ('{"intent": "fact", "entities": []}', "")
        memory.search_episodic.return_value = [{
            "id": query_id,
            "content": "existing engram",
            "similarity": 0.99,
        }]

        with patch.object(agent, "_summarize", return_value=None):
            with patch.object(agent, "_merge") as merge:
                agent._handle_generation(_make_envelope("Q", "A", query_id=query_id))

        memory.write_episodic.assert_called_once()
        memory.delete_episodic.assert_not_called()
        merge.assert_not_called()

    def test_near_duplicate_with_different_query_id_is_replaced(self):
        agent, memory, llm = _make_agent()
        llm.chat.return_value = ('{"intent": "fact", "entities": []}', "")
        memory.search_episodic.return_value = [{
            "id": "old-query-id",
            "content": "older engram",
            "similarity": 0.99,
        }]

        with patch.object(agent, "_summarize", return_value=None):
            with patch.object(agent, "_merge", return_value="merged summary"):
                agent._handle_generation(_make_envelope("Q", "A", query_id="new-query-id"))

        memory.write_episodic.assert_called_once()
        assert memory.write_episodic.call_args.kwargs["query_id"] == "new-query-id"
        assert memory.write_episodic.call_args.kwargs["summary"] == "merged summary"
        memory.delete_episodic.assert_called_once_with("old-query-id")

    def test_high_confidence_cap_uses_raw_similarity(self):
        from local.protocol.messages import QueryReceived

        agent, memory, _ = _make_agent()
        agent._min_similarity = 0.75
        agent._high_confidence_threshold = 0.90
        agent._base_cap = 2
        memory.search_episodic.return_value = [
            {"id": "first", "score": 0.99, "similarity": 0.86},
            {"id": "second", "score": 0.98, "similarity": 0.88},
            {"id": "third-by-score", "score": 0.95, "similarity": 0.82},
            {"id": "high-cosine", "score": 0.91, "similarity": 0.94},
        ]
        query = QueryReceived(query="hello", session_id="s1", query_id="q1", user_id="default")
        envelope = query.to_envelope(
            sender_id="test", correlation_id="q1", session_id="s1", user_id="default",
        )

        agent._handle_query_received(envelope)

        published = agent._pub.publish.call_args.args[0]
        assert [item["id"] for item in published.capsules] == [
            "first", "second", "high-cosine",
        ]


class TestPinnedFactsRelay:
    def test_query_retrieves_pinned_facts_for_requesting_user(self):
        from local.protocol.messages import QueryReceived
        from local.protocol.envelope import MessageEnvelope

        agent, memory, _ = _make_agent()
        memory.list_pinned.return_value = [{"fact": "Alice's private fact", "reason": ""}]
        query = QueryReceived(
            query="hello", session_id="s1", query_id="q1", user_id="alice"
        )
        envelope = query.to_envelope(sender_id="test", correlation_id="q1", session_id="s1", user_id="alice")
        agent._handle_query_received(envelope)

        memory.list_pinned.assert_called_once_with(user_id="alice")
        published = agent._pub.publish.call_args.args[0]
        assert published.pinned_facts == [{"fact": "Alice's private fact", "reason": ""}]
        assert published.user_id == "alice"

    def test_native_query_does_not_load_pinned_facts(self):
        from local.protocol.messages import QueryReceived

        agent, memory, _ = _make_agent()
        query = QueryReceived(
            query="hello", session_id="s1", query_id="q1", user_id="alice", native=True
        )
        envelope = query.to_envelope(sender_id="test", correlation_id="q1", session_id="s1", user_id="alice")
        agent._handle_query_received(envelope)
        memory.list_pinned.assert_not_called()
        published = agent._pub.publish.call_args.args[0]
        assert published.pinned_facts == []


class TestMemoryContextPinnedFactsParsing:
    def test_from_envelope_preserves_user_scoped_pinned_facts(self):
        from local.protocol.messages import MemoryContext
        from local.protocol.envelope import MessageEnvelope

        envelope = MessageEnvelope.create(
            message_type="memory_context",
            subject="memory.context",
            sender_id="memory-agent",
            payload={
                "query": "hello",
                "session_id": "s1",
                "query_id": "q1",
                "capsules": [],
                "pinned_facts": [{"fact": "private", "reason": ""}],
                "user_id": "alice",
            },
            correlation_id="q1",
            metadata={"user_id": "alice"},
        )
        message = MemoryContext.from_envelope(envelope)
        assert message.user_id == "alice"
        assert message.pinned_facts == [{"fact": "private", "reason": ""}]
