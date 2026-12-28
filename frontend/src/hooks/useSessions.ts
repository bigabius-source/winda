import { useCallback, useEffect, useState } from "react";
import type { ChatMessage, SessionMeta } from "../types/events";
import { derivePersona, deriveRole } from "../utils/groundedness";
import { randomUUID } from "../utils/uuid";
import {
  deleteSession as apiDeleteSession,
  getSessions,
  getSession,
} from "../api/client";

export interface UseSessionsResult {
  sessions: SessionMeta[];
  fetchSessions: () => Promise<void>;
  loadSession: (id: string) => Promise<{ messages: ChatMessage[]; tokenCount: number }>;
  deleteSession: (id: string) => Promise<void>;
}

export function useSessions(): UseSessionsResult {
  const [sessions, setSessions] = useState<SessionMeta[]>([]);

  const fetchSessions = useCallback(async () => {
    try {
      setSessions(await getSessions());
    } catch {
      // ignore network errors
    }
  }, []);

  useEffect(() => {
    fetchSessions();
  }, [fetchSessions]);

  const loadSession = useCallback(async (id: string): Promise<{ messages: ChatMessage[]; tokenCount: number }> => {
    try {
      const data = await getSession(id);
      const contextLog: Record<string, unknown> = data.context_log ?? {};
      const messages = (data.messages ?? [])
        .filter((m) => m.role === "user" || m.role === "assistant")
        .map((m) => {
          // Context biscuits are keyed by the query ID persisted with each turn.
          const queryId = m.query_id as string | undefined;
          const biscuit = queryId ? (contextLog[queryId] as import("../types/events").ContextBiscuit | undefined) : undefined;
          return {
            id: randomUUID(),
            role: m.role as "user" | "assistant",
            content: m.content,
            query_id: m.query_id,
            model: m.model ?? undefined,
            prompt_tokens: m.prompt_tokens ?? undefined,
            sources: m.sources ?? undefined,
            groundedness: m.groundedness as ChatMessage["groundedness"],
            thinking: m.thinking || undefined,
            tool_calls: m.tool_calls?.length ? m.tool_calls : undefined,
            persona: derivePersona(m.tool_calls ?? undefined) || undefined,
            persona_role: deriveRole(m.tool_calls ?? undefined) || undefined,
            critique:
              m.critic_score != null
                ? { score: m.critic_score, feedback: m.critic_feedback ?? "", rubric_name: m.critic_rubric_name ?? "", rubric_text: m.critic_rubric_text ?? "" }
                : undefined,
            context_biscuit: biscuit,
            engram_id: m.engram_id ?? undefined,
          };
        });
      return { messages, tokenCount: data.token_count ?? 0 };
    } catch {
      return { messages: [], tokenCount: 0 };
    }
  }, []);

  const deleteSession = useCallback(
    async (id: string) => {
      await apiDeleteSession(id);
      fetchSessions();
    },
    [fetchSessions]
  );

  return { sessions, fetchSessions, loadSession, deleteSession };
}
