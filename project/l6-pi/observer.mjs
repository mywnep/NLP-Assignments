export function observeOutcomes(records) {
  return {
    onEvent(event) {
      if (event.type === "tool_execution_end") {
        records.set(event.toolCallId, { tool: event.toolName, error: event.isError });
      }
    },
  };
}
