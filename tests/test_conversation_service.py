"""Unit tests for ConversationService — no disk I/O (all :memory:)."""

import time
import pytest

from local.services.conversation_service import ConversationService


def _svc() -> ConversationService:
    return ConversationService(persist_path=":memory:")


def test_default_history_uses_stable_data_dir_when_no_legacy_file(tmp_path, monkeypatch):
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    data_dir = tmp_path / "user-data"
    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("LOCAL2_DATA_DIR", str(data_dir))

    svc = ConversationService()

    assert svc._persist_path == data_dir / ".conversation_history.json"


def test_default_history_preserves_legacy_working_directory_file(tmp_path, monkeypatch):
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    legacy = work_dir / ".conversation_history.json"
    legacy.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("LOCAL2_DATA_DIR", str(tmp_path / "user-data"))

    svc = ConversationService()

    assert svc._persist_path == legacy


# ---------------------------------------------------------------------------
# Basic history API
# ---------------------------------------------------------------------------

class TestGetHistory:
    def test_unknown_session_returns_empty(self):
        svc = _svc()
        assert svc.get_history("no-such-session") == []

    def test_none_session_returns_empty(self):
        svc = _svc()
        assert svc.get_history(None) == []

    def test_append_turn_and_retrieve(self):
        svc = _svc()
        svc.append_turn("s1", "hello", "hi there")
        hist = svc.get_history("s1")
        assert hist == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]

    def test_append_messages_and_retrieve(self):
        svc = _svc()
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        svc.append_messages("s1", msgs)
        assert svc.get_history("s1") == msgs

    def test_transcript_is_not_replaced_by_model_compaction(self):
        svc = _svc()
        svc.append_messages("s1", [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
        ])
        svc.replace_messages("s1", [
            {"role": "assistant", "content": "[SUMMARY] first question and answer"},
        ])
        assert svc.get_history("s1") == [
            {"role": "assistant", "content": "[SUMMARY] first question and answer"},
        ]
        assert svc.get_transcript("s1") == [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
        ]

    def test_returns_copy_not_reference(self):
        svc = _svc()
        svc.append_turn("s1", "q", "a")
        hist = svc.get_history("s1")
        hist.clear()
        assert len(svc.get_history("s1")) == 2


# ---------------------------------------------------------------------------
# list_sessions
# ---------------------------------------------------------------------------

class TestListSessions:
    def test_empty_returns_empty(self):
        svc = _svc()
        assert svc.list_sessions() == []

    def test_single_session_listed(self):
        svc = _svc()
        svc.append_turn("s1", "what is 2+2?", "4")
        sessions = svc.list_sessions()
        assert len(sessions) == 1
        s = sessions[0]
        assert s["session_id"] == "s1"
        assert s["title"] == "what is 2+2?"
        assert s["message_count"] == 2

    def test_sorted_newest_first(self):
        svc = _svc()
        svc.append_turn("old", "first question", "answer")
        time.sleep(0.01)
        svc.append_turn("new", "second question", "answer")
        sessions = svc.list_sessions()
        assert sessions[0]["session_id"] == "new"
        assert sessions[1]["session_id"] == "old"

    def test_title_from_first_user_message(self):
        svc = _svc()
        long_q = "a" * 80
        svc.append_turn("s1", long_q, "ok")
        s = svc.list_sessions()[0]
        assert s["title"] == "a" * 60

    def test_metadata_fields_present(self):
        svc = _svc()
        svc.append_turn("s1", "hi", "hello")
        s = svc.list_sessions()[0]
        assert "started_at" in s
        assert "last_active" in s
        assert s["started_at"] > 0
        assert s["last_active"] >= s["started_at"]

    def test_message_count_includes_all_roles(self):
        svc = _svc()
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "thinking..."},
            {"role": "tool", "content": "result"},
            {"role": "assistant", "content": "final"},
        ]
        svc.append_messages("s1", msgs)
        assert svc.list_sessions()[0]["message_count"] == 4


# ---------------------------------------------------------------------------
# delete_session
# ---------------------------------------------------------------------------

class TestDeleteSession:
    def test_delete_removes_session(self):
        svc = _svc()
        svc.append_turn("s1", "hi", "hello")
        svc.delete_session("s1")
        assert svc.get_history("s1") == []
        assert svc.list_sessions() == []

    def test_delete_nonexistent_is_noop(self):
        svc = _svc()
        svc.delete_session("no-such")  # must not raise

    def test_delete_only_removes_target(self):
        svc = _svc()
        svc.append_turn("s1", "q1", "a1")
        svc.append_turn("s2", "q2", "a2")
        svc.delete_session("s1")
        assert svc.get_history("s1") == []
        assert len(svc.get_history("s2")) == 2


    def test_delete_keeps_one_lock_for_operations_already_waiting(self):
        import threading

        svc = _svc()
        svc.append_turn("s1", "q", "a")

        class TicketLock:
            def __init__(self):
                self.condition = threading.Condition()
                self.next_ticket = 0
                self.serving = 0
                self.is_locked = False
                self.ticket_started = [threading.Event() for _ in range(4)]

            def __enter__(self):
                with self.condition:
                    ticket = self.next_ticket
                    self.next_ticket += 1
                    self.ticket_started[ticket].set()
                    while ticket != self.serving or self.is_locked:
                        self.condition.wait()
                    self.is_locked = True
                return self

            def __exit__(self, *_exc):
                with self.condition:
                    self.is_locked = False
                    self.serving += 1
                    self.condition.notify_all()

            def locked(self):
                with self.condition:
                    return self.is_locked

        lock = TicketLock()
        svc._operation_locks["s1"] = lock
        first_entered = threading.Event()
        release_first = threading.Event()
        waiter_entered = threading.Event()
        release_waiter = threading.Event()
        fourth_entered = threading.Event()
        release_fourth = threading.Event()
        delete_body_entered = threading.Event()
        release_delete = threading.Event()

        original_delete = svc._delete_session_locked

        def delayed_delete(session_id):
            original_delete(session_id)
            delete_body_entered.set()
            assert release_delete.wait(2)

        svc._delete_session_locked = delayed_delete

        def hold_first():
            with svc.session_operation("s1"):
                first_entered.set()
                assert release_first.wait(2)

        def wait_for_delete():
            svc.delete_session("s1")

        def hold_waiter():
            with svc.session_operation("s1"):
                waiter_entered.set()
                assert release_waiter.wait(2)

        def hold_fourth():
            with svc.session_operation("s1"):
                fourth_entered.set()
                assert release_fourth.wait(2)

        first = threading.Thread(target=hold_first)
        delete = threading.Thread(target=wait_for_delete)
        waiter = threading.Thread(target=hold_waiter)
        fourth = threading.Thread(target=hold_fourth)

        first.start()
        assert first_entered.wait(1)
        delete.start()
        assert lock.ticket_started[1].wait(1)
        waiter.start()
        assert lock.ticket_started[2].wait(1)

        with svc._lock:
            assert svc._operation_lock_users["s1"] == 3

        release_first.set()
        assert delete_body_entered.wait(1)
        with svc._lock:
            assert svc._operation_locks["s1"] is lock
            assert svc._operation_lock_users["s1"] == 2

        release_delete.set()
        assert waiter_entered.wait(1)
        with svc._lock:
            assert svc._operation_locks["s1"] is lock
            assert svc._operation_lock_users["s1"] == 1

        fourth.start()
        assert lock.ticket_started[3].wait(1)
        assert not fourth_entered.is_set()
        release_waiter.set()
        assert fourth_entered.wait(1)
        release_fourth.set()

        for thread in (first, delete, waiter, fourth):
            thread.join(timeout=2)
            assert not thread.is_alive()

        assert svc.get_history("s1") == []
        assert "s1" not in svc._operation_locks
        assert "s1" not in svc._operation_lock_users


# ---------------------------------------------------------------------------
# Schema migration (old list format)
# ---------------------------------------------------------------------------

class TestSchemaMigration:
    def test_old_format_migrated_on_load(self, tmp_path):
        import json
        hist_file = tmp_path / "history.json"
        old_data = {
            "session-abc": [
                {"role": "user", "content": "what is Python?"},
                {"role": "assistant", "content": "A programming language."},
            ]
        }
        hist_file.write_text(json.dumps(old_data))

        svc = ConversationService(persist_path=str(hist_file))
        msgs = svc.get_history("session-abc")
        assert len(msgs) == 2
        assert msgs[0] == {"role": "user", "content": "what is Python?"}

    def test_old_format_gets_title(self, tmp_path):
        import json
        hist_file = tmp_path / "history.json"
        old_data = {
            "s1": [{"role": "user", "content": "explain gravity"}, {"role": "assistant", "content": "ok"}]
        }
        hist_file.write_text(json.dumps(old_data))

        svc = ConversationService(persist_path=str(hist_file))
        sessions = svc.list_sessions()
        assert sessions[0]["title"] == "explain gravity"

    def test_new_format_load_initializes_visible_transcript(self, tmp_path):
        import json
        hist_file = tmp_path / "history.json"
        history = [
            {"role": "user", "content": "before compaction"},
            {"role": "assistant", "content": "answer"},
        ]
        hist_file.write_text(json.dumps({
            "s1": {
                "messages": history,
                "started_at": 1.0,
                "last_active": 2.0,
                "title": "before compaction",
            }
        }))
        svc = ConversationService(persist_path=str(hist_file))
        assert svc.get_transcript("s1") == history

    def test_new_format_loaded_correctly(self, tmp_path):
        import json
        hist_file = tmp_path / "history.json"
        ts = 1700000000.0
        new_data = {
            "s1": {
                "messages": [{"role": "user", "content": "hello"}],
                "started_at": ts,
                "last_active": ts + 60,
                "title": "hello",
            }
        }
        hist_file.write_text(json.dumps(new_data))

        svc = ConversationService(persist_path=str(hist_file))
        s = svc.list_sessions()[0]
        assert s["title"] == "hello"
        assert s["started_at"] == ts
        assert s["last_active"] == ts + 60


# ---------------------------------------------------------------------------
# token_count
# ---------------------------------------------------------------------------

class TestTokenCount:
    def test_default_is_zero(self):
        svc = _svc()
        svc.append_turn("s1", "hi", "hello")
        assert svc.get_token_count("s1") == 0

    def test_set_and_get(self):
        svc = _svc()
        svc.append_turn("s1", "hi", "hello")
        svc.set_token_count("s1", 42000)
        assert svc.get_token_count("s1") == 42000

    def test_none_session_returns_zero(self):
        svc = _svc()
        assert svc.get_token_count(None) == 0

    def test_unknown_session_returns_zero(self):
        svc = _svc()
        assert svc.get_token_count("no-such") == 0

    def test_set_none_session_is_noop(self):
        svc = _svc()
        svc.set_token_count(None, 9999)  # must not raise

    def test_overwrite(self):
        svc = _svc()
        svc.append_turn("s1", "hi", "hello")
        svc.set_token_count("s1", 1000)
        svc.set_token_count("s1", 2000)
        assert svc.get_token_count("s1") == 2000


# ---------------------------------------------------------------------------
# replace_messages
# ---------------------------------------------------------------------------

class TestReplaceMessages:
    def test_replaces_history(self):
        svc = _svc()
        svc.append_turn("s1", "original", "answer")
        new_msgs = [{"role": "assistant", "content": "[SUMMARY] summary here"}]
        svc.replace_messages("s1", new_msgs)
        assert svc.get_history("s1") == new_msgs

    def test_none_session_is_noop(self):
        svc = _svc()
        svc.replace_messages(None, [{"role": "user", "content": "x"}])  # must not raise

    def test_creates_session_if_missing(self):
        svc = _svc()
        msgs = [{"role": "assistant", "content": "[SUMMARY] hi"}]
        svc.replace_messages("brand-new", msgs)
        assert svc.get_history("brand-new") == msgs

    def test_returns_copy_not_reference(self):
        svc = _svc()
        msgs = [{"role": "assistant", "content": "summary"}]
        svc.replace_messages("s1", msgs)
        msgs.clear()
        assert len(svc.get_history("s1")) == 1

    def test_updates_last_active(self):
        svc = _svc()
        svc.append_turn("s1", "hi", "hello")
        before = svc.list_sessions()[0]["last_active"]
        time.sleep(0.01)
        svc.replace_messages("s1", [{"role": "assistant", "content": "summary"}])
        after = svc.list_sessions()[0]["last_active"]
        assert after >= before


# ---------------------------------------------------------------------------
# clear()
# ---------------------------------------------------------------------------

class TestClear:
    def test_clear_removes_history(self):
        svc = _svc()
        svc.append_turn("s1", "hi", "hello")
        svc.clear("s1")
        assert svc.get_history("s1") == []

    def test_clear_none_is_noop(self):
        svc = _svc()
        svc.clear(None)  # must not raise



# ---------------------------------------------------------------------------
# Persistence encoding and context biscuit cleanup
# ---------------------------------------------------------------------------

class TestPersistenceEncoding:
    def test_round_trips_unicode_history(self, tmp_path):
        history_file = tmp_path / "history.json"
        svc = ConversationService(persist_path=str(history_file))
        svc.append_turn("s1", "Привет 🌍 你好", "Ответ ✓")

        loaded = ConversationService(persist_path=str(history_file))
        assert loaded.get_history("s1") == [
            {"role": "user", "content": "Привет 🌍 你好"},
            {"role": "assistant", "content": "Ответ ✓"},
        ]


class TestContextBiscuitCleanup:
    def test_delete_session_removes_biscuits(self):
        svc = _svc()
        svc.append_turn("s1", "q", "a")
        svc.write_context_biscuit("q1", {"capsules": ["x"]}, session_id="s1")

        svc.delete_session("s1")

        assert svc.get_context_log("s1") == {}

    def test_clear_session_removes_biscuits(self):
        svc = _svc()
        svc.append_turn("s1", "q", "a")
        svc.write_context_biscuit("q1", {"capsules": ["x"]}, session_id="s1")

        svc.clear("s1")

        assert svc.get_context_log("s1") == {}

    def test_session_eviction_removes_biscuits(self, monkeypatch):
        import local.services.conversation_service as conversation_module

        monkeypatch.setattr(conversation_module, "_MAX_SESSIONS", 1)
        svc = _svc()
        svc.append_turn("s1", "q1", "a1")
        svc.write_context_biscuit("q1", {"capsules": ["x"]}, session_id="s1")

        svc.append_turn("s2", "q2", "a2")

        assert svc.get_context_log("s1") == {}

    @pytest.mark.parametrize("session_id", ["s1", ""])
    def test_context_biscuits_are_bounded_for_session_and_stateless_queries(
        self, session_id, monkeypatch
    ):
        import local.services.conversation_service as conversation_module

        monkeypatch.setattr(conversation_module, "_MAX_CONTEXT_BISCUITS_PER_SESSION", 3)
        svc = _svc()

        for index in range(5):
            query_id = f"q{index}"
            svc.write_context_biscuit(
                query_id,
                {"capsules": [f"capsule-{index}"]},
                session_id=session_id,
            )

        context_log = svc.get_context_log(session_id)
        assert list(context_log) == ["q2", "q3", "q4"]
        assert svc.get_context_biscuit("q1", session_id=session_id) is None
        assert svc.get_context_biscuit("q4", session_id=session_id) == {
            "capsules": ["capsule-4"]
        }


class TestToolHistoryTrimming:
    def test_trimming_keeps_complete_tool_exchanges(self):
        svc = _svc()
        for i in range(22):
            svc.append_messages(
                "s-tools",
                [
                    {"role": "user", "content": f"question {i}"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": str(i)}}}],
                    },
                    {"role": "tool", "name": "web_search", "content": f"result {i}"},
                    {"role": "assistant", "content": f"answer {i}"},
                ],
            )

        history = svc.get_history("s-tools")

        assert len([m for m in history if m["role"] == "user"]) == 20
        assert history[0] == {"role": "user", "content": "question 2"}
        for index, message in enumerate(history):
            if message["role"] == "tool":
                previous = history[index - 1]
                assert previous["role"] == "assistant"
                assert previous.get("tool_calls")

    def test_trimming_preserves_compaction_summary(self):
        svc = _svc()
        svc.replace_messages("s-summary", [{"role": "assistant", "content": "Earlier conversation summary"}])
        for i in range(21):
            svc.append_messages(
                "s-summary",
                [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i}"}],
            )

        history = svc.get_history("s-summary")

        assert history[0]["content"] == "Earlier conversation summary"
        assert history[1] == {"role": "user", "content": "question 1"}


class TestHistoryRevision:
    def test_snapshot_revision_changes_after_append(self):
        svc = _svc()
        svc.append_turn("s1", "old question", "old answer")
        snapshot, revision = svc.get_history_snapshot("s1")
        svc.append_turn("s1", "new question", "new answer")

        assert not svc.replace_messages_if_revision(
            "s1", [{"role": "assistant", "content": "stale summary"}], revision
        )
        assert svc.get_history("s1")[-2:] == [
            {"role": "user", "content": "new question"},
            {"role": "assistant", "content": "new answer"},
        ]

    def test_compaction_replacement_updates_token_count_atomically(self):
        svc = _svc()
        svc.append_turn("s1", "question", "answer")
        _, revision = svc.get_history_snapshot("s1")
        summary = [{"role": "assistant", "content": "summary"}]

        assert svc.replace_messages_if_revision("s1", summary, revision, token_count=123)
        assert svc.get_history("s1") == summary
        assert svc.get_token_count("s1") == 123

    def test_snapshot_of_missing_session_cannot_create_it(self):
        svc = _svc()
        history, revision = svc.get_history_snapshot("missing")
        assert history == []
        assert revision == -1
        assert not svc.replace_messages_if_revision("missing", [], revision)
        assert svc.list_sessions() == []
    



def test_compaction_replaces_model_history_but_preserves_visible_transcript(tmp_path):
    history_path = tmp_path / "history.json"
    service = ConversationService(persist_path=str(history_path))
    original = [
        {"role": "user", "content": "first question", "query_id": "q1"},
        {"role": "assistant", "content": "first answer", "query_id": "q1"},
        {"role": "user", "content": "second question", "query_id": "q2"},
        {"role": "assistant", "content": "second answer", "query_id": "q2"},
    ]
    service.append_messages("session-1", original)
    _, revision = service.get_history_snapshot("session-1")
    compacted = [
        {"role": "assistant", "content": "Summary of first turn"},
        *original[2:],
    ]

    assert service.replace_messages_if_revision("session-1", compacted, revision)
    assert service.get_history("session-1") == compacted
    assert service.get_transcript("session-1") == original

    reloaded = ConversationService(persist_path=str(history_path))
    assert reloaded.get_history("session-1") == compacted
    assert reloaded.get_transcript("session-1") == original
