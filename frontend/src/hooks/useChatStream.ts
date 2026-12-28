import { useCallback, useEffect, useReducer, useRef } from "react";
import { randomUUID } from "../utils/uuid";
import type { Attachment, ChatMessage, GatewayEvent, StreamingTurn } from "../types/events";
import { useWebSocket } from "./useWebSocket";
import { chatStreamReducer, initialChatStreamState } from "./chatStreamReducer";

export interface UseChatStreamResult {
  messages: ChatMessage[];
  streaming: StreamingTurn | null;
  isStreaming: boolean;
  sendQuery: (query: string, attachments?: Attachment[]) => void;
  loadHistory: (msgs: ChatMessage[], tokenCount?: number) => void;
  tokenCount: number;
  toast: string | null;
  clearToast: () => void;
  generatorState: string;
}

function isGatewayEvent(v: unknown): v is GatewayEvent {
  return typeof v === "object" && v !== null && "type" in v;
}

/**
 * Manages a chat session over a single WebSocket connection.
 *
 * Processes the LoCAL2 gateway event protocol via chatStreamReducer into a
 * flat messages array plus a streaming-turn object for in-progress responses.
 *
 * @param sessionId - Active session; changing this reconnects the WebSocket.
 * @param onResponse - Optional callback fired after each completed response.
 */
export function useChatStream(
  sessionId: string,
  onResponse?: () => void
): UseChatStreamResult {
  const wsUrl =
    typeof window !== "undefined"
      ? `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/ws/chat/${sessionId}`
      : `/ws/chat/${sessionId}`;

  const { readyState, sendJson, onMessage } = useWebSocket(wsUrl);
  const [state, dispatch] = useReducer(chatStreamReducer, initialChatStreamState);
  const onResponseRef = useRef(onResponse);
  onResponseRef.current = onResponse;
  // Update synchronously during render so an old socket callback cannot pass
  // its former session ID in the gap before the effect cleanup runs.
  const sessionIdRef = useRef(sessionId);
  sessionIdRef.current = sessionId;

  useEffect(() => {
    if (readyState === "closed") {
      dispatch({ type: "connection_lost" });
    }
  }, [readyState]);

  useEffect(() => {
    return onMessage((raw) => {
      if (!isGatewayEvent(raw)) return;
      if ("session_id" in raw && typeof raw.session_id === "string" && raw.session_id && raw.session_id !== sessionIdRef.current) return;
      dispatch(raw);
      if (raw.type === "response") onResponseRef.current?.();
    });
  }, [onMessage, sessionId]);

  const sendQuery = useCallback(
    (query: string, attachments?: Attachment[]) => {
      if (!query.trim()) return;
      const queryId = randomUUID();
      const message: ChatMessage = {
        id: randomUUID(),
        query_id: queryId,
        role: "user",
        content: query,
        attachments: attachments?.length ? attachments : undefined,
      };
      dispatch({ type: "query_sent", message, query_id: queryId });
      const payload: Record<string, unknown> = { query, query_id: queryId };
      if (attachments?.length) payload.attachments = attachments;
      sendJson(payload);
    },
    [sendJson]
  );

  const loadHistory = useCallback((msgs: ChatMessage[], tokenCount?: number) => {
    dispatch({ type: "load_history", messages: msgs, tokenCount });
  }, []);

  const clearToast = useCallback(() => dispatch({ type: "clear_toast" }), []);

  return {
    messages: state.messages,
    streaming: state.streaming,
    isStreaming: state.status === "streaming",
    sendQuery,
    loadHistory,
    tokenCount: state.tokenCount,
    toast: state.toast,
    clearToast,
    generatorState: state.generatorState,
  };
}
