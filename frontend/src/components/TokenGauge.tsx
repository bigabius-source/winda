import { useEffect, useState } from "react";
import { compactSession } from "../api/client";

interface Props {
  tokenCount: number;
  sessionId: string;
}

export function TokenGauge({ tokenCount, sessionId }: Props) {
  const [compacting, setCompacting] = useState(false);
  const [status, setStatus] = useState<"idle" | "requested" | "failed">("idle");

  useEffect(() => {
    setStatus("idle");
  }, [sessionId]);

  useEffect(() => {
    if (status !== "requested") return;
    const timer = window.setTimeout(() => setStatus("idle"), 5000);
    return () => window.clearTimeout(timer);
  }, [status]);

  async function compact() {
    setCompacting(true);
    setStatus("idle");
    try {
      await compactSession(sessionId);
      setStatus("requested");
    } catch {
      setStatus("failed");
    } finally {
      setCompacting(false);
    }
  }

  if (!tokenCount) return null;

  return (
    <div className="flex items-center gap-2 text-xs text-gray-500">
      <button
        onClick={compact}
        disabled={compacting}
        className="text-gray-600 hover:text-accent disabled:opacity-40 transition-colors"
        title="Summarise context to free space"
      >
        {compacting ? "⟳" : status === "requested" ? "✓ requested" : status === "failed" ? "failed" : "compact"}
      </button>
    </div>
  );
}
