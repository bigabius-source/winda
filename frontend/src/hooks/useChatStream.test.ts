import { beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
  effectDependencies: [] as unknown[],
  onMessage: vi.fn(),
}));

vi.mock("react", () => ({
  useCallback: (callback: unknown) => callback,
  useEffect: (_effect: unknown, dependencies: readonly unknown[]) => {
    mocks.effectDependencies = [...dependencies];
  },
  useReducer: (_reducer: unknown, initialState: unknown) => [initialState, vi.fn()],
  useRef: (current: unknown) => ({ current }),
}));

vi.mock("./useWebSocket", () => ({
  useWebSocket: () => ({
    sendJson: vi.fn(),
    onMessage: mocks.onMessage,
  }),
}));

import { useChatStream } from "./useChatStream";

describe("useChatStream", () => {
  beforeEach(() => {
    mocks.effectDependencies = [];
    mocks.onMessage.mockClear();
  });

  it("rebinds session-filtered notifications when the active session changes", () => {
    useChatStream("session-new");
    expect(mocks.effectDependencies).toContain("session-new");
  });
});
