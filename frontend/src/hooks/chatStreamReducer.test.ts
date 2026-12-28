import { describe, expect, it } from "vitest";
import {
  chatStreamReducer,
  initialChatStreamState,
  type ChatStreamAction,
  type ChatStreamState,
} from "./chatStreamReducer";

function assertInvariant(state: ChatStreamState) {
  expect(state.status === "streaming").toBe(state.streaming !== null);
}

describe("chatStreamReducer", () => {
  it("status === 'streaming' iff streaming !== null across a representative action sequence", () => {
    const sequence: ChatStreamAction[] = [
      // new query arrives
      { type: "query_sent", message: { id: "q1", role: "user", content: "hello" } },
      // model starts thinking
      { type: "thinking_chunk", query_id: "q1", chunk: "Let me think…" },
      { type: "thinking_chunk", query_id: "q1", chunk: " about that." },
      // tool call
      { type: "tool_start", query_id: "q1", tool: "web_search", args: { query: "hello" }, ts: "2024-01-01T00:00:00Z" },
      { type: "tool_result", query_id: "q1", tool: "web_search", result: "some result", sources: [], ts: "2024-01-01T00:00:01Z" },
      // response finalises the turn
      { type: "response", query_id: "q1", answer: "Here is my answer", thinking: "", tool_calls: [], session_id: "s1", prompt_tokens: 100 },
      // critique arrives after response (status should still be idle)
      { type: "critique", query_id: "q1", score: 4, feedback: "Good", rubric_name: "", rubric_text: "" },
      // history load resets everything
      { type: "load_history", messages: [] },
    ];

    let state = initialChatStreamState;
    assertInvariant(state);
    for (const action of sequence) {
      state = chatStreamReducer(state, action);
      assertInvariant(state);
    }
  });

  it("attaches tool sources to the final message without duplicating them", () => {
    const source = { type: "library" as const, snippet: "Example", source_file: "example.pdf" };
    let state = initialChatStreamState;
    state = chatStreamReducer(state, {
      type: "query_sent",
      message: { id: "q2", role: "user", content: "search" },
    });
    state = chatStreamReducer(state, {
      type: "tool_result",
      query_id: "q2",
      tool: "web_search",
      result: "found",
      sources: [source],
      ts: "2026-01-01T00:00:00Z",
    });
    state = chatStreamReducer(state, {
      type: "response",
      query_id: "q2",
      answer: "Here is the result",
      thinking: "",
      tool_calls: [{ tool: "web_search", args: {}, result: "found", sources: [source] }],
      session_id: "s1",
      prompt_tokens: 10,
    });

    expect(state.messages[1].sources).toEqual([source]);
  });
  it("clears an interrupted streaming turn after the WebSocket closes", () => {
    let state = chatStreamReducer(initialChatStreamState, {
      type: "query_sent",
      query_id: "query-disconnected",
      message: {
        id: "user-disconnected",
        query_id: "query-disconnected",
        role: "user",
        content: "question in progress",
      },
    });
    state = chatStreamReducer(state, {
      type: "thinking_chunk",
      query_id: "query-disconnected",
      chunk: "thinking",
    });

    state = chatStreamReducer(state, { type: "connection_lost" });

    expect(state.status).toBe("idle");
    expect(state.streaming).toBeNull();
    expect(state.queryId).toBeNull();
    expect(state.generatorState).toBe("idle");
    expect(state.toast).toContain("Connection lost");
    expect(state.messages[state.messages.length - 1]?.role).toBe("notice");
    assertInvariant(state);
  });

  it("does not add a disconnect notice when no response is active", () => {
    const next = chatStreamReducer(initialChatStreamState, { type: "connection_lost" });
    expect(next).toBe(initialChatStreamState);
  });
});

describe("search and compaction notifications", () => {
  it("shows the manual Google verification instruction", () => {
    const next = chatStreamReducer(initialChatStreamState, {
      type: "search_intervention",
      status: "captcha_required",
      message: "Complete CAPTCHA in the visible browser.",
      query_id: "query-1",
      session_id: "session-1",
    });
    expect(next.toast).toBe("⟳ Complete CAPTCHA in the visible browser.");
  });

  it("updates token count and reports a successful compaction", () => {
    const next = chatStreamReducer(initialChatStreamState, {
      type: "compaction_result",
      session_id: "session-1",
      tokens_before: 1000,
      tokens_after: 400,
      summary: "Earlier context",
      error: "",
    });
    expect(next.tokenCount).toBe(400);
    expect(next.toast).toContain("1,000");
    expect(next.toast).toContain("400");
  });

  it("does not change token count on compaction failure", () => {
    const previous = { ...initialChatStreamState, tokenCount: 900 };
    const next = chatStreamReducer(previous, {
      type: "compaction_result",
      session_id: "session-1",
      tokens_before: 1000,
      tokens_after: 0,
      summary: "",
      error: "history changed",
    });
    expect(next.tokenCount).toBe(900);
    expect(next.toast).toContain("history changed");
  });
});



describe("stale query event isolation", () => {
  it("ignores an earlier response after a newer query has started", () => {
    let state = chatStreamReducer(initialChatStreamState, {
      type: "query_sent",
      query_id: "query-new",
      message: { id: "user-new", query_id: "query-new", role: "user", content: "new question" },
    });
    state = chatStreamReducer(state, {
      type: "thinking_chunk",
      query_id: "query-new",
      chunk: "working",
    });
    const activeState = state;

    state = chatStreamReducer(state, {
      type: "response",
      query_id: "query-old",
      answer: "late old answer",
      thinking: "",
      tool_calls: [],
      session_id: "session-1",
      prompt_tokens: 20,
    });

    expect(state).toBe(activeState);
    expect(state.status).toBe("streaming");
    expect(state.streaming?.query_id).toBe("query-new");
    expect(state.messages.some((message) => message.content === "late old answer")).toBe(false);
  });

  it("ignores tool events from a previous query while the current query is streaming", () => {
    let state = chatStreamReducer(initialChatStreamState, {
      type: "query_sent",
      query_id: "query-new",
      message: { id: "user-new", role: "user", content: "new question" },
    });
    const activeState = state;

    state = chatStreamReducer(state, {
      type: "tool_result",
      query_id: "query-old",
      tool: "web_search",
      result: "stale result",
      sources: [],
      ts: "2026-12-28T00:00:00Z",
    });

    expect(state).toBe(activeState);
    expect(state.pendingToolCalls).toHaveLength(0);
  });
});
