import { beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
  effectDependencies: [] as unknown[],
  onMessage: vi.fn(),
  dispatch: vi.fn(),
  sendJson: vi.fn(),
  handler: null as null | ((data: unknown) => void),
}));

vi.mock("react", () => ({
  useCallback: (callback: unknown) => callback,
  useEffect: (effect: unknown, dependencies: readonly unknown[]) => {
    mocks.effectDependencies = [...dependencies];
    (effect as () => (() => void) | void)();
  },
  useReducer: (_reducer: unknown, initialState: unknown) => [initialState, mocks.dispatch],
  useRef: (current: unknown) => ({ current }),
}));

vi.mock("./useWebSocket", () => ({
  useWebSocket: () => ({
    sendJson: mocks.sendJson,
    onMessage: mocks.onMessage,
  }),
}));

vi.mock("../utils/uuid", () => ({
  randomUUID: () => "generated-id",
}));

import { useChatStream } from "./useChatStream";

describe("useChatStream", () => {
  beforeEach(() => {
    mocks.effectDependencies = [];
    mocks.onMessage.mockReset();
    mocks.dispatch.mockReset();
    mocks.sendJson.mockReset();
    mocks.handler = null;
    mocks.onMessage.mockImplementation((handler: (data: unknown) => void) => {
      mocks.handler = handler;
      return vi.fn();
    });
  });

  it("rebinds session-filtered notifications when the active session changes", () => {
    useChatStream("session-new");
    expect(mocks.effectDependencies).toContain("session-new");
  });

  it("ignores events tagged with a different session ID", () => {
    useChatStream("session-new");
    mocks.handler?.({
      type: "response",
      session_id: "session-old",
      query_id: "query-old",
      answer: "stale",
      thinking: "",
      tool_calls: [],
      prompt_tokens: 0,
    });
    expect(mocks.dispatch).not.toHaveBeenCalled();

    const event = {
      type: "response",
      session_id: "session-new",
      query_id: "query-new",
      answer: "current",
      thinking: "",
      tool_calls: [],
      prompt_tokens: 0,
    };
    mocks.handler?.(event);
    expect(mocks.dispatch).toHaveBeenCalledWith(event);
  });

  it("sends a stable parent query ID with the query", () => {
    const stream = useChatStream("session-new");
    stream.sendQuery("hello");

    const payload = mocks.sendJson.mock.calls[0][0] as Record<string, unknown>;
    expect(payload).toEqual({ query: "hello", query_id: "generated-id" });
    expect(mocks.dispatch).toHaveBeenCalledWith(expect.objectContaining({
      type: "query_sent",
      query_id: "generated-id",
    }));
  });
});
