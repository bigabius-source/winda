import { deriveGroundedness, derivePersona, deriveRole } from "../utils/groundedness";
import type {
  ChatMessage,
  GatewayEvent,
  RetrievalSource,
  StreamingTurn,
  ToolCall,
  ToolTransitionEvent,
} from "../types/events";

// Invariant: status === "streaming"  iff  streaming !== null

export type ChatStreamStatus = "idle" | "streaming";

interface PendingToolStart {
  tool: string;
  args: Record<string, unknown>;
  ts: string;
}

export interface ChatStreamState {
  status: ChatStreamStatus;
  messages: ChatMessage[];
  streaming: StreamingTurn | null;
  tokenCount: number;
  pendingToolCalls: ToolCall[];
  pendingToolStart: PendingToolStart | null;
  pendingSources: Record<string, RetrievalSource[]>;
  toast: string | null;
  generatorState: string;  // live GeneratorAgent state value
  queryId: string | null;
}

export const initialChatStreamState: ChatStreamState = {
  status: "idle",
  messages: [],
  streaming: null,
  tokenCount: 0,
  pendingToolCalls: [],
  pendingToolStart: null,
  pendingSources: {},
  toast: null,
  generatorState: "idle",
  queryId: null,
};

export type ChatStreamAction =
  | GatewayEvent
  | ToolTransitionEvent
  | { type: "load_history"; messages: ChatMessage[]; tokenCount?: number }
  | { type: "query_sent"; message: ChatMessage; query_id?: string }
  | { type: "clear_toast" }
  | { type: "connection_lost" };

function isStaleQueryEvent(state: ChatStreamState, queryId: string): boolean {
  return state.queryId !== null && queryId !== state.queryId;
}

export function chatStreamReducer(
  state: ChatStreamState,
  action: ChatStreamAction
): ChatStreamState {
  switch (action.type) {
    // idle | streaming -> streaming
    case "query_sent":
      return {
        ...state,
        status: "streaming",
        messages: [...state.messages, action.message],
        streaming: {
          query_id: action.query_id ?? action.message.query_id ?? "",
          thinking: "",
          active_tool: null,
        },
        pendingToolCalls: [],
        pendingToolStart: null,
        pendingSources: {},
        queryId: action.query_id ?? action.message.query_id ?? null,
      };

    // idle | streaming -> streaming
    case "thinking_chunk":
      if (isStaleQueryEvent(state, action.query_id)) return state;
      return {
        ...state,
        queryId: state.queryId ?? action.query_id,
        status: "streaming",
        streaming: state.streaming
          ? { ...state.streaming, query_id: state.streaming.query_id || action.query_id, thinking: state.streaming.thinking + action.chunk }
          : { query_id: action.query_id, thinking: action.chunk, active_tool: null },
      };

    // idle | streaming -> streaming
    case "tool_start":
      if (isStaleQueryEvent(state, action.query_id)) return state;
      return {
        ...state,
        queryId: state.queryId ?? action.query_id,
        status: "streaming",
        pendingToolStart: { tool: action.tool, args: action.args, ts: action.ts },
        streaming: state.streaming
          ? { ...state.streaming, query_id: state.streaming.query_id || action.query_id, active_tool: { tool: action.tool, args: action.args } }
          : { query_id: action.query_id, thinking: "", active_tool: { tool: action.tool, args: action.args } },
      };

    // streaming -> streaming  (preserve status — streaming field stays non-null)
    case "tool_result": {
      if (isStaleQueryEvent(state, action.query_id)) return state;
      const start = state.pendingToolStart;
      const newCall: ToolCall = {
        tool: action.tool,
        args: start?.tool === action.tool ? start.args : {},
        result: action.result,
        call_ts: start?.tool === action.tool ? start.ts : undefined,
        result_ts: action.ts,
      };
      const pendingSources = action.sources?.length
        ? {
            ...state.pendingSources,
            [action.query_id]: [
              ...(state.pendingSources[action.query_id] ?? []),
              ...action.sources,
            ],
          }
        : state.pendingSources;
      return {
        ...state,
        pendingToolCalls: [...state.pendingToolCalls, newCall],
        pendingToolStart: null,
        pendingSources,
        streaming: state.streaming ? { ...state.streaming, active_tool: null } : null,
      };
    }

    // streaming -> idle
    case "response": {
      if (isStaleQueryEvent(state, action.query_id)) return state;
      const streamedSources = state.pendingSources[action.query_id] ?? [];
      const savedSources = action.tool_calls.flatMap((tc) => tc.sources ?? []);
      const sources = streamedSources.length > 0 ? streamedSources : savedSources;
      const pendingSources = { ...state.pendingSources };
      delete pendingSources[action.query_id];
      const toolNames = new Set(action.tool_calls.map((tc) => tc.tool));
      const biscuit = (action.capsules?.length || action.candidates?.length || action.pinned_facts?.length)
        ? { capsules: action.capsules ?? [], candidates: action.candidates ?? [], pinned_facts: action.pinned_facts ?? [] }
        : undefined;
      const msg: ChatMessage = {
        id: action.query_id,
        role: "assistant",
        content: action.answer,
        thinking: action.thinking || undefined,
        tool_calls: action.tool_calls.length > 0 ? action.tool_calls : undefined,
        groundedness: deriveGroundedness(toolNames),
        sources: sources.length > 0 ? sources : undefined,
        prompt_tokens: action.prompt_tokens,
        model: action.model || undefined,
        persona: derivePersona(action.tool_calls) || undefined,
        persona_role: deriveRole(action.tool_calls) || undefined,
        context_biscuit: biscuit,
      };
      return {
        ...state,
        status: "idle",
        messages: [...state.messages, msg],
        streaming: null,
        tokenCount: action.prompt_tokens ?? state.tokenCount,
        pendingToolCalls: [],
        pendingToolStart: null,
        pendingSources,
      };
    }

    // any -> preserve status  (critique arrives after response; status is already idle)
    case "critique":
      return {
        ...state,
        messages: state.messages.map((m) =>
          m.id === action.query_id
            ? { ...m, critique: { score: action.score, feedback: action.feedback, rubric_name: action.rubric_name ?? "", rubric_text: action.rubric_text ?? "" } }
            : m
        ),
      };

    // any -> idle
    case "load_history":
      return { ...initialChatStreamState, messages: action.messages, tokenCount: action.tokenCount ?? 0 };

    case "library_ingest_started":
      return { ...state, toast: `⟳ Ingesting ${action.filename} into ${action.collection}…` };

    case "library_ingested": {
      const content = action.error
        ? `✗ Failed to ingest ${action.filename}: ${action.error}`
        : `✓ ${action.filename} ingested into ${action.collection} (${action.chunks} chunks)`;
      const notice: ChatMessage = { id: `ingest-${Date.now()}`, role: "notice", content };
      return { ...state, messages: [...state.messages, notice] };
    }

    case "tool_transition": {
      if (isStaleQueryEvent(state, action.query_id)) return state;
      if (action.to !== "ERROR") return state;
      const start = state.pendingToolStart;
      const errorCall: ToolCall = {
        tool: action.tool,
        args: start?.tool === action.tool ? start.args : {},
        result: "",
        call_ts: start?.tool === action.tool ? start.ts : undefined,
        result_ts: new Date().toISOString(),
        error: action.error || "tool error",
      };
      return {
        ...state,
        pendingToolCalls: [...state.pendingToolCalls, errorCall],
        pendingToolStart: null,
        streaming: state.streaming ? { ...state.streaming, active_tool: null } : null,
      };
    }

    case "search_intervention": {
      if (isStaleQueryEvent(state, action.query_id)) return state;
      const waiting = [
        "captcha_required", "google_sign_in_required", "google_consent_required",
      ].includes(action.status);
      const message = action.message || action.status;
      return { ...state, toast: waiting ? `⟳ ${message}` : message };
    }

    case "compaction_result":
      return {
        ...state,
        tokenCount: action.error ? state.tokenCount : (action.tokens_after || state.tokenCount),
        toast: action.error
          ? `✗ Context compaction failed: ${action.error}`
          : `✓ Context compacted: ${action.tokens_before.toLocaleString()} → ${action.tokens_after.toLocaleString()} tokens`,
      };

    case "context_updated": {
      const notice: ChatMessage = {
        id: `ctx-${Date.now()}`,
        role: "notice",
        content: `Remembered: ${action.fact}${action.reason ? ` (${action.reason})` : ""}`,
      };
      return { ...state, messages: [...state.messages, notice] };
    }

    case "agent_state": {
      if (isStaleQueryEvent(state, action.query_id)) return state;
      // Track the generator state for the live status label.
      // Memory agent retrieving state maps to a user-visible label too.
      if (action.agent.includes("generator")) {
        return { ...state, generatorState: action.state };
      }
      if (action.agent.includes("memory") && action.state === "retrieving") {
        return { ...state, generatorState: "retrieving" };
      }
      return state;
    }

    case "connection_lost": {
      if (state.status !== "streaming") return state;
      const message: ChatMessage = {
        id: `connection-lost-${state.queryId ?? Date.now()}`,
        role: "notice",
        content: "Connection to Winda was lost. The interrupted response was cancelled; please send your message again after reconnecting.",
      };
      return {
        ...state,
        status: "idle",
        streaming: null,
        pendingToolCalls: [],
        pendingToolStart: null,
        pendingSources: {},
        queryId: null,
        generatorState: "idle",
        messages: [...state.messages, message],
        toast: "Connection lost. The interrupted response did not complete.",
      };
    }

    case "clear_toast":
      return { ...state, toast: null };

    default:
      return state;
  }
}
