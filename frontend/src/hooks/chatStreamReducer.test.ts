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

});