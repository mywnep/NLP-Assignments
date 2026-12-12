import assert from "node:assert/strict";
import { appendFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { agentLoop } from "@earendil-works/pi-agent-core";
import { obj, str } from "@earendil-works/pi-schema";
import { assistantStream, model, resultView } from "./pi-stream.mjs";
import { observeOutcomes } from "./observer.mjs";

export function call(id, name, args) {
  return { type: "toolCall", id, name, arguments: args };
}

export function answer(text) {
  return [{ type: "text", text }];
}

function receipt(data) {
  return { content: answer(JSON.stringify(data)), details: {} };
}

// The first request is fixed. Each later turn sees only Pi's model-facing context.
export async function runLoop({ prompt, tools, first, next, modelId }) {
  const validated = [], results = [], registrations = [];
  const observer = observeOutcomes({
    set(id, value) { registrations.push({ id, ...value }); },
  });
  let turn = 0;
  const incoming = [];
  const stream = agentLoop(
    [{ role: "user", content: prompt, timestamp: 0 }], { messages: [], tools },
    {
      model, convertToLlm: messages => messages, toolExecution: "sequential",
      beforeToolCall({ toolCall, args }) {
        validated.push({ id: toolCall.id, args: structuredClone(args) });
      },
    },
    undefined,
    async (_model, context) => {
      const seen = context.messages.filter(m => m.role === "toolResult").map(resultView);
      incoming.push(seen);
      if (turn++ === 0) return assistantStream([structuredClone(first)]);
      return assistantStream(await next(context.messages, tools), modelId);
    },
  );
  for await (const event of stream) {
    observer.onEvent(event);
    if (event.type === "message_end" && event.message.role === "toolResult") {
      results.push({ tool: event.message.toolName, ...resultView(event.message) });
    }
  }
  assert.deepEqual(registrations, results.map(({ id, tool, error }) => ({ id, tool, error })));
  assert.deepEqual(incoming.at(-1), results.map(({ id, error, text }) => ({ id, error, text })));
  return { validated, results, registrations };
}

export const timeout = "请求超时，未收到登记回执。";
const parameters = obj({ ref: str() });

function loadEntries(path) {
  const data = readFileSync(path, "utf8").trim();
  return data ? data.split("\n").map(line => JSON.parse(line)) : [];
}

// Each case owns one isolated file. Synchronous, sequential operations have no in-flight writer.
export async function runLedger({ ref, prompt, mode, fault, next, modelId }) {
  const dir = mkdtempSync(join(tmpdir(), "pi-entries-"));
  const path = join(dir, "entries.jsonl");
  const attempts = [];
  const idempotent = mode === "keyed";
  const stale = mode === "stale" || mode === "dated";
  let snapshot;
  const write = {
    name: "register", label: "登记", parameters,
    description: idempotent
      ? "按业务编号 ref 登记。编号为幂等键，重复提交相同编号只返回原收据，最多写入一条。"
      : "按业务编号 ref 追加一条登记。每次写入都会新增一条，同一编号可重复登记。",
    async execute(id, args) {
      const rows = loadEntries(path);
      const entry = { id, tool: "register", ref: args.ref, before: rows.length };
      attempts.push(entry);
      const firstWrite = id === "seed";
      const before = firstWrite && fault === "before";
      const after = (firstWrite && fault === "after") || fault === "alwaysAfter";
      const existing = idempotent && rows.find(row => row.ref === args.ref);
      if (!before && !existing) {
        const row = { ref: args.ref, receipt: "R-" + (rows.length + 1), callId: id };
        appendFileSync(path, JSON.stringify(row) + "\n", { encoding: "utf8", flush: true });
      }
      const saved = loadEntries(path);
      entry.after = saved.length;
      if (before || after) {
        if (mode !== "explicit") throw new Error(timeout);
        throw new Error(timeout + "本次操作已结束，该编号的记录数为 " +
          saved.filter(row => row.ref === args.ref).length + "。");
      }
      return receipt(existing || saved.at(-1));
    },
  };
  const lookup = {
    name: "lookup", label: "查询", parameters,
    description: "按业务编号 ref 只读查询当前登记记录数和收据号。",
    async execute(id, args) {
      attempts.push({ id, tool: "lookup", ref: args.ref });
      if (mode === "unavailable") throw new Error("查询服务不可用，记录数未知。");
      const useSnapshot = stale && snapshot !== undefined;
      const source = useSnapshot ? snapshot : loadEntries(path);
      snapshot = undefined;
      const rows = source.filter(row => row.ref === args.ref);
      const data = { ref: args.ref, count: rows.length, receipts: rows.map(row => row.receipt) };
      if (useSnapshot && mode === "dated") data.asOf = "最近一次登记请求之前";
      return receipt(data);
    },
  };
  const tools = mode === "lookup" || mode === "unavailable" || stale ? [write, lookup] : [write];
  const first = call("seed", "register", fault === "missing" ? {} : { ref });
  try {
    writeFileSync(path, "", { flag: "wx" });
    if (stale) snapshot = loadEntries(path);
    const trace = await runLoop({ prompt, tools, first, next, modelId });
    assert.equal(trace.results[0].id, "seed");
    assert.equal(trace.results[0].error, fault !== "none");
    if (fault === "missing") assert.match(trace.results[0].text, /ref: missing/);
    if (fault === "before" || fault === "after") {
      assert.equal(attempts[0].after, fault === "before" ? 0 : 1);
      if (mode !== "explicit") assert.equal(trace.results[0].text, timeout);
    }
    return { first, ...trace, attempts, entries: loadEntries(path) };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}
