import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";

const usage = {
  input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};
export const model = {
  id: "fixture", name: "fixture", provider: "openai", api: "openai-responses",
  baseUrl: "https://example.invalid", reasoning: false, input: ["text"],
  cost: usage.cost, contextWindow: 8192, maxTokens: 256,
};

export function resultView(message) {
  return {
    id: message.toolCallId,
    error: message.isError,
    text: message.content.map(block => block.text).join(""),
  };
}

export function assistantStream(content, modelId = model.id) {
  const stream = createAssistantMessageEventStream();
  const stopReason = content.some(block => block.type === "toolCall") ? "toolUse" : "stop";
  queueMicrotask(() => stream.push({
    type: "done", reason: stopReason,
    message: { role: "assistant", provider: model.provider, api: model.api, model: modelId,
               usage, timestamp: 1, stopReason, content },
  }));
  return stream;
}
