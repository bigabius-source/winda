import { beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
  effectDependencies: [] as unknown[],
  readyState: "connecting" as "connecting" | "open" | "closed",
  onMessage: vi.fn(),
  dispatch: vi.fn(),
  sendJson: vi.fn(),
  handlers: [] as Array<(data: unknown) => void>,
  refs: [] as Array<{ current: unknown }>,
  refIndex: 0,
  uuidCalls: 0,
}));

vi.mock("react", () => ({
  useCallback: (callback: unknown) => callback,
  useEffect: (effect: unknown, dependencies: readonly unknown[]) => {
    mocks.effectDependencies = [...dependencies];
    (effect as () => (() => void) | void)();
  },
  useReducer: (_reducer: unknown, initialState: unknown) => [initialState, mocks.dispatch],
  useRef: (current: unknown) => {
    const index = mocks.refIndex++;
    const ref = mocks.refs[index] ?? { current };
    ref.current = current;
    mocks.refs[index] = ref;
    return ref;
  },
}));

vi.mock("./useWebSocket", () => ({
  useWebSocket: () => ({
    readyState: mocks.readyState,
    sendJson: mocks.sendJson,
    onMessage: mocks.onMessage,
  }),
}));

vi.mock("../utils/uuid", () => ({
  randomUUID: () => {
    mocks.uuidCalls += 1;
    return `generated-${mocks.uuidCalls}`;
  },
}));

import { useChatStream } from "./useChatStream";

describe("useChatStream", () => {
  beforeEach(() => {
    mocks.effectDependencies = [];
    mocks.readyState = "connecting";
    mocks.onMessage.mockReset();
    mocks.dispatch.mockReset();
    mocks.sendJson.mockReset();
    mocks.handlers = [];
    mocks.refs = [];
    mocks.refIndex = 0;
    mocks.uuidCalls = 0;
    mocks.onMessage.mockImplementation((handler: (data: unknown) => void) => {
      mocks.handlers.push(handler);
      return vi.fn();
    });
  });

  it("rebinds session-filtered notifications when the active session changes", () => {
    useChatStream("session-new");
    expect(mocks.effectDependencies).toContain("session-new");
  });

  it("rejects an old socket event immediately after the active session changes", () => {
    useChatStream("session-old");
    const oldSocketHandler = mocks.handlers[0];

    // React preserves hook refs across renders; reset the mock's hook cursor.
    mocks.refIndex = 0;
    useChatStream("session-new");
    const currentSocketHandler = mocks.handlers[1];

    oldSocketHandler({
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
    currentSocketHandler(event);
    expect(mocks.dispatch).toHaveBeenCalledWith(event);
  });

  it("resets an interrupted stream when the WebSocket closes", () => {
    mocks.readyState = "closed";
    useChatStream("session-new");
    expect(mocks.dispatch).toHaveBeenCalledWith({ type: "connection_lost" });
  });

  it("sends a stable parent query ID with the query", () => {
    const stream = useChatStream("session-new");
    stream.sendQuery("hello");

    const payload = mocks.sendJson.mock.calls[0][0] as Record<string, unknown>;
    expect(payload).toEqual({ query: "hello", query_id: "generated-1" });
    expect(mocks.dispatch).toHaveBeenCalledWith(expect.objectContaining({
      type: "query_sent",
      query_id: "generated-1",
      message: expect.objectContaining({ id: "generated-2" }),
    }));
  });
});
