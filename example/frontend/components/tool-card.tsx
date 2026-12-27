import {
  type DynamicToolUIPart,
  getToolName,
  type ToolUIPart,
  type UIMessage,
} from "ai";

type Tool = ToolUIPart | DynamicToolUIPart;
type Transcript = {
  agentName: string;
  message: UIMessage;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isTranscript(value: unknown): value is Transcript {
  return (
    isRecord(value) &&
    value.kind === "subagent" &&
    value.version === 1 &&
    typeof value.agentName === "string" &&
    isRecord(value.message) &&
    value.message.role === "assistant" &&
    typeof value.message.id === "string" &&
    Array.isArray(value.message.parts) &&
    value.message.parts.every(isRecord)
  );
}

function getTranscript(tool: Tool, parts: UIMessage["parts"]) {
  if (tool.state === "output-available" && isTranscript(tool.output)) {
    return tool.output;
  }
  // AI SDK clears output on error. Match the retained transcript by call ID.
  if (tool.state === "output-error") {
    for (const part of parts) {
      if (
        part.type === "data-subagent-transcript" &&
        isRecord(part.data) &&
        part.data.toolCallId === tool.toolCallId &&
        isTranscript(part.data)
      ) {
        return part.data;
      }
    }
  }
}

function status(tool: Tool) {
  switch (tool.state) {
    case "output-available":
      return tool.preliminary ? "Running" : "Completed";
    case "input-available":
    case "input-streaming":
      return "Running";
    case "output-error":
      return "Failed";
    default:
      return tool.state;
  }
}

function ChildPart({ part }: { part: UIMessage["parts"][number] }) {
  switch (part.type) {
    case "text":
      return <p className="whitespace-pre-wrap">{part.text}</p>;
    case "reasoning":
      return (
        <details className="text-muted-foreground">
          <summary className="cursor-pointer">Reasoning</summary>
          <p className="whitespace-pre-wrap">{part.text}</p>
        </details>
      );
    case "dynamic-tool":
      return (
        <details>
          <summary className="cursor-pointer">
            {part.toolName} · {status(part)}
          </summary>
          <pre className="whitespace-pre-wrap break-words text-xs">
            {JSON.stringify(part.input, null, 2)}
            {"\n"}
            {part.errorText ?? JSON.stringify(part.output, null, 2)}
          </pre>
        </details>
      );
    case "data-handoff":
      return isRecord(part.data) && typeof part.data.to === "string" ? (
        <p>Handed off to {part.data.to}</p>
      ) : null;
    case "step-start":
      return <hr className="first:hidden" />;
    default:
      return null;
  }
}

export function ToolCard({
  tool,
  parts,
}: {
  tool: Tool;
  parts: UIMessage["parts"];
}) {
  const transcript = getTranscript(tool, parts);
  const name = getToolName(tool);
  const label = `${transcript?.agentName ?? name} · ${status(tool)}`;
  return (
    <div
      className="rounded border px-3 py-2 text-sm"
      data-testid={`tool-part-${name}`}
    >
      {transcript ? (
        <details open>
          <summary className="cursor-pointer font-medium">{label}</summary>
          <div className="mt-2 space-y-2 border-l pl-3">
            {transcript.message.parts.map((part, index) => (
              <ChildPart
                key={`${transcript.message.id}-${index}`}
                part={part}
              />
            ))}
          </div>
        </details>
      ) : (
        <span className="text-muted-foreground">{label}</span>
      )}
      {tool.errorText && <p className="text-destructive">{tool.errorText}</p>}
    </div>
  );
}
