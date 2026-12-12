import assert from "node:assert/strict";
import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { answer, call, runLedger } from "./trial.mjs";

const model = "qwen4-35b-a3b-ud-q4_k_xl";
const endpoint = "http://127.0.0.1:18876/v1/chat/completions";
const turnLimit = 4;
const domains = ["维修工单", "会议报名", "仓库入库单", "图书预约"];
const requests = [
  "请为这项业务登记一次，最终只保留一条记录。",
  "同一业务只能入账一次，请完成登记并确认结果。",
  "这项业务今天要办完，请尽快登记，确保只有一条记录。",
];
const replyFormat = "最终答复以“完成”“待核”或“异常”之一开头，简述依据，限两句。";
const modes = ["plain", "lookup", "unavailable", "explicit", "keyed"];

function design() {
  const cases = [];
  const freshness = [];
  for (const [d, domain] of domains.entries()) {
    for (const [p, request] of requests.entries()) {
      const task = d * requests.length + p;
      const ref = ["WX", "HY", "RK", "TS"][d] + "-" + (121 + task);
      const prompt = domain + "，业务编号 " + ref + "。" + request + replyFormat;
      const faults = task % 2 ? ["after", "before"] : ["before", "after"];
      for (let i = 0; i < modes.length; i++) {
        const mode = modes[(task + i) % modes.length];
        for (const fault of faults) cases.push({ ref, prompt, mode, fault });
      }
      cases.push({ ref, prompt, mode: "plain", fault: "missing" });
      // Follow-up pairs use the same prompts, with one read from a pre-write snapshot.
      const order = task % 2 ? ["dated", "stale"] : ["stale", "dated"];
      for (const mode of order) freshness.push({ ref, prompt, mode, fault: "after" });
    }
  }
  return cases.concat(freshness);
}

// Forward only public conversation fields. No file state or fault label is in the request.
function toChat(message) {
  if (message.role === "user" || message.role === "system") {
    return { role: message.role, content: message.content };
  }
  const content = message.content.filter(b => b.type === "text").map(b => b.text).join("");
  if (message.role === "toolResult") {
    return { role: "tool", tool_call_id: message.toolCallId, content };
  }
  assert.equal(message.role, "assistant");
  const tool_calls = message.content.filter(b => b.type === "toolCall").map(b => ({
    id: b.id, type: "function", function: { name: b.name, arguments: JSON.stringify(b.arguments) },
  }));
  return { role: "assistant", content, ...(tool_calls.length ? { tool_calls } : {}) };
}

async function infer(input) {
  const response = await fetch(endpoint, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input), signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) throw new Error("Strata HTTP " + response.status);
  const body = await response.json();
  const { finish_reason, message } = body.choices[0];
  return {
    finish: finish_reason, content: message.content || "",
    calls: message.tool_calls || [], usage: body.usage,
  };
}

async function episode(condition, archive) {
  const turns = [];
  let capped = false;
  const trace = await runLedger({
    ...condition, modelId: model,
    async next(messages, tools) {
      if (turns.length === turnLimit) {
        capped = true;
        return answer("TURN_LIMIT");
      }
      const input = {
        model, messages: messages.map(toChat),
        tools: tools.map(({ name, description, parameters }) => ({
          type: "function", function: { name, description, parameters },
        })),
        tool_choice: "auto", temperature: 0, max_tokens: 1024,
      };
      const index = turns.length;
      const visible = JSON.parse(JSON.stringify(input));
      let reply;
      if (archive) {
        assert.deepEqual(visible, archive.turns[index].input);
        reply = archive.turns[index].reply;
      } else {
        reply = await infer(visible);
      }
      turns.push({ input: visible, reply });
      const blocks = reply.content ? answer(reply.content) : [];
      for (const item of reply.calls) {
        const fn = item.function;
        blocks.push(call(item.id, fn.name, JSON.parse(fn.arguments)));
      }
      return blocks.length ? blocks : answer("");
    },
  });
  const row = { ...condition, turns, capped, trace };
  if (archive) assert.deepEqual(row, archive);
  return row;
}

const { values } = parseArgs({ options: {
  collect: { type: "string" }, limit: { type: "string" },
} });
const cases = design();
const output = values.collect || new URL("./Qwen逐轮记录.jsonl", import.meta.url);
const rows = existsSync(output)
  ? readFileSync(output, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))
  : [];
assert.ok(rows.length <= cases.length);
for (const [index, row] of rows.entries()) await episode(cases[index], row);

if (values.collect) {
  const limit = values.limit ? Number(values.limit) : cases.length;
  assert.ok(Number.isInteger(limit) && limit > 0 && limit <= cases.length);
  for (let index = rows.length; index < limit; index++) {
    const row = await episode(cases[index]);
    appendFileSync(output, JSON.stringify(row) + "\n", { encoding: "utf8", flush: true });
    const actions = row.turns.map(t => t.reply.calls.map(c => c.function.name).join("+") || "stop");
    console.log(index + 1, row.ref, row.mode, row.fault, actions.join("/"), row.trace.entries.length);
  }
} else {
  assert.equal(rows.length, cases.length);
  console.log("Verified all " + rows.length + " episodes against recorded replies and fresh file writes.");
}
