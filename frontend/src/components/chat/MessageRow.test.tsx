import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("./CritiqueBar", async () => {
  const React = await import("react");
  return {
    CritiqueBar: ({ queryId }: { queryId: string }) =>
      React.createElement("span", { "data-feedback-query-id": queryId }),
  };
});

vi.mock("./ToolBlock", () => ({ ToolBlock: () => null }));
vi.mock("./SourcesStrip", () => ({ SourcesStrip: () => null }));
vi.mock("./ThinkingBlock", () => ({ ThinkingBlock: () => null }));

import { MessageRow } from "./MessageRow";

describe("MessageRow feedback correlation", () => {
  it("uses the persisted query ID when a historical message has a new local UI ID", () => {
    const html = renderToStaticMarkup(
      <MessageRow
        msg={{
          id: "new-local-ui-id",
          query_id: "persisted-query-id",
          role: "assistant",
          content: "Saved answer",
        }}
        sessionId="session-1"
      />,
    );

    expect(html).toContain('data-feedback-query-id="persisted-query-id"');
  });

  it("falls back to the message ID for a live response", () => {
    const html = renderToStaticMarkup(
      <MessageRow
        msg={{
          id: "live-query-id",
          role: "assistant",
          content: "Live answer",
        }}
        sessionId="session-1"
      />,
    );

    expect(html).toContain('data-feedback-query-id="live-query-id"');
  });
});
