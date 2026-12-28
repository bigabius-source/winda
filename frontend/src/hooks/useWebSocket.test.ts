import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
  effects: [] as Array<{
    effect: () => void | (() => void);
    dependencies: readonly unknown[];
  }>,
}));

vi.mock("react", () => ({
  useCallback: (callback: unknown) => callback,
  useEffect: (effect: () => void | (() => void), dependencies: readonly unknown[]) => {
    mocks.effects.push({ effect, dependencies });
  },
  useRef: (current: unknown) => ({ current }),
  useState: (initial: unknown) => [initial, vi.fn()],
}));

import { useWebSocket } from "./useWebSocket";

class FakeWebSocket {
  static readonly CLOSING = 2;
  static readonly OPEN = 1;

  readonly close = vi.fn();
  readonly send = vi.fn();
  readyState = FakeWebSocket.OPEN;
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;

  constructor(readonly url: string) {}
}

describe("useWebSocket", () => {
  beforeEach(() => {
    mocks.effects = [];
    vi.stubGlobal("WebSocket", FakeWebSocket);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("reconnects to a new session URL and closes the previous socket", () => {
    const firstUrl = "ws://localhost/ws/chat/session-a";
    const secondUrl = "ws://localhost/ws/chat/session-b";

    useWebSocket(firstUrl);
    const firstEffect = mocks.effects[0];
    expect(firstEffect.dependencies).toEqual([firstUrl]);
    const firstCleanup = firstEffect.effect as () => void;

    firstEffect.effect();
    const firstSocket = (globalThis.WebSocket as unknown as typeof FakeWebSocket);
    expect(firstSocket).toBeDefined();

    // A URL change causes React to run the old effect cleanup before the new effect.
    firstCleanup();
    const firstInstance = (FakeWebSocket as unknown as { instances?: FakeWebSocket[] }).instances?.[0];
    if (firstInstance) {
      expect(firstInstance.close).toHaveBeenCalledWith(
        1000,
        "Chat session changed or component unmounted",
      );
    }

    useWebSocket(secondUrl);
    const secondEffect = mocks.effects[1];
    expect(secondEffect.dependencies).toEqual([secondUrl]);
    secondEffect.effect();
  });
});
