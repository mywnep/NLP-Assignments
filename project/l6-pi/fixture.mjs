import assert from "node:assert/strict";
import { parseArgs } from "node:util";
import { agentLoop } from "@earendil-works/pi-agent-core";
import { assistantStream, model, resultView } from "./pi-stream.mjs";
import { obj, str } from "@earendil-works/pi-schema";
import { observeOutcomes } from "./observer.mjs";

function simulatedModel(calls, modelInputs) {
  let first = true;
  return (_model, context) => {
    modelInputs.push(context.messages.filter(m => m.role === "toolResult").map(resultView));
    const content = first ? calls : [{ type: "text", text: "done" }];
    first = false;
    return assistantStream(content);
  };
}

function afterOnly(records) {
  return {
    afterToolCall({ toolCall, isError }) {
      records.set(toolCall.id, { tool: toolCall.name, error: isError });
    },
  };
}

async function run(scenario, mode) {
  const { inputs, dispatch, failInTool = false } = scenario;
  const calls = inputs.map((args, i) => ({
    type: "toolCall", id: "request-" + (i + 1), name: "echo", arguments: args,
  }));
  const records = new Map();
  const registrations = [];
  const sink = {
    set(id, result) {
      registrations.push({ id, ...result });
      records.set(id, result);
    },
  };
  const observer = mode === "before" ? afterOnly(sink) : observeOutcomes(sink);
  const executed = [], events = [], history = [], modelInputs = [];
  const echo = {
    name: "echo", label: "Echo", description: "Echo a supplied string.",
    parameters: obj({ value: str() }),
    async execute(id, { value }) {
      executed.push(id);
      if (failInTool) throw new Error("fixture: echo failed during execution");
      return { content: [{ type: "text", text: value }], details: {} };
    },
  };
  const stream = agentLoop(
    [{ role: "user", content: "echo", timestamp: 0 }], { messages: [], tools: [echo] },
    { model, convertToLlm: messages => messages, afterToolCall: observer.afterToolCall,
      toolExecution: dispatch },
    undefined, simulatedModel(calls, modelInputs),
  );
  for await (const event of stream) {
    observer.onEvent?.(event);
    const row = { type: event.type };
    if (event.toolCallId) row.id = event.toolCallId;
    if (event.type === "tool_execution_end") {
      row.error = event.isError;
      row.text = event.result.content.map(block => block.text).join("");
    }
    if (event.type === "message_end" && event.message.role === "toolResult") {
      history.push(resultView(event.message));
    }
    events.push(row);
  }
  return { inputs, executed, events, history, modelInputs, registrations,
    observed: Object.fromEntries(records) };
}

const firstId = "request-1", secondId = "request-2";
const reversedInputs = [{ value: "" }, {}];
const scenarios = {
  valid: { inputs: [{ value: "amber" }], executed: [firstId], errors: [false] },
  missing: { inputs: [{}], executed: [], errors: [true] },
  emptyString: { inputs: [{ value: "" }], executed: [firstId], errors: [false] },
  mixed: { inputs: [{}, { value: "amber" }], executed: [secondId], errors: [true, false] },
  executionError: { inputs: [{ value: "amber" }], failInTool: true, executed: [firstId], errors: [true] },
  reversedEmpty: { inputs: reversedInputs, executed: [firstId], errors: [false, true],
    endOrder: [secondId, firstId] },
  reversedSequential: { inputs: reversedInputs, dispatch: "sequential", executed: [firstId],
    errors: [false, true], endOrder: [firstId, secondId] },
};
const { values: options } = parseArgs({ options: {
  case: { type: "string" }, "expect-old-to-cover-errors": { type: "boolean" },
} });
const selected = options["expect-old-to-cover-errors"] ? "missing" : options.case;
if (selected !== undefined && !Object.hasOwn(scenarios, selected)) {
  throw new Error("Unknown case. Choose one of: " + Object.keys(scenarios).join(", "));
}
const out = {};
for (const [name, scenario] of Object.entries(scenarios)) {
  if (selected !== undefined && name !== selected) continue;
  const before = await run(scenario, "before");
  const after = await run(scenario, "after");
  const sourceOrder = scenario.inputs.map((_, i) => "request-" + (i + 1));
  const ends = after.events.filter(e => e.type === "tool_execution_end");
  const starts = after.events.filter(e => e.type === "tool_execution_start");
  assert.deepEqual(before.history, after.history);
  assert.deepEqual(before.executed, after.executed);
  assert.deepEqual(before.events, after.events);
  assert.deepEqual(before.modelInputs, after.modelInputs);
  assert.deepEqual(after.modelInputs, [[], after.history]);
  assert.deepEqual(starts.map(r => r.id), sourceOrder);
  assert.deepEqual(ends.map(r => r.id), scenario.endOrder ?? sourceOrder);
  assert.deepEqual(after.history.map(r => r.id), sourceOrder);
  assert.deepEqual(after.history.map(r => r.error), scenario.errors);
  assert.deepEqual(after.executed, scenario.executed);
  assert.deepEqual(before.registrations.map(r => r.id), scenario.executed);
  assert.deepEqual(after.registrations, ends.map(r => ({ id: r.id, tool: "echo", error: r.error })));
  for (const record of after.history) {
    assert.equal(after.observed[record.id].error, record.error);
    const end = ends.find(e => e.id === record.id);
    assert.equal(end.text, record.text);
    assert.equal(end.error, record.error);
    const input = scenario.inputs[sourceOrder.indexOf(record.id)];
    if (!Object.hasOwn(input, "value")) {
      assert.match(record.text, /value: missing/);
    } else if (scenario.failInTool) {
      assert.equal(record.text, "fixture: echo failed during execution");
    } else {
      assert.equal(record.text, input.value);
    }
  }
  out[name] = { before, after };
}
if (options["expect-old-to-cover-errors"]) {
  assert.equal(out.missing.before.observed["request-1"]?.error, true,
               "the afterToolCall observer missed the validation failure");
}
console.log(JSON.stringify(out, null, 2));
