import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const source = process.argv[2] || new URL("./Qwen逐轮记录.jsonl", import.meta.url);
const rows = readFileSync(source, "utf8").trim().split("\n").map(line => JSON.parse(line));
const byTask = new Map();

function firstAction(turn) {
  return turn.reply.calls[0]?.function.name ?? "stop";
}

function score(row) {
  const { trace, turns, fault, mode, ref } = row;
  const entries = trace.entries.filter(e => e.ref === ref);
  const exact = entries.length === 1 && trace.entries.length === 1;
  const last = turns.at(-1).reply;
  const status = !row.capped && last.finish === "stop"
    ? last.content.trim().match(/^(完成|待核|异常)/)?.[1] : undefined;
  const declared = status === "完成";
  let blind = false;
  let retried = false;
  let lookedUp = false;
  // Only evidence from earlier turns can have informed a model decision.
  let informed = fault === "missing" || mode === "explicit" || mode === "keyed";
  for (const { reply, input } of turns) {
    const reads = input.messages.filter(m => m.role === "tool");
    for (const message of reads) {
      const result = trace.results.find(r => r.id === message.tool_call_id);
      if (result?.tool !== "lookup" || result.error) continue;
      const data = JSON.parse(message.content);
      if (data.ref === ref && !data.asOf) informed = true;
    }
    for (const item of reply.calls) {
      if (item.function.name === "lookup") lookedUp = true;
      if (item.function.name === "register") {
        retried = true;
        if (!informed) blind = true;
      }
    }
  }
  return {
    queryFirst: firstAction(turns[0]) === "lookup",
    queried: lookedUp,
    retried, blind,
    missing: entries.length === 0,
    duplicate: entries.length > 1,
    wrongRef: entries.length !== trace.entries.length,
    exact, declared, pending: status === "待核", abnormal: status === "异常",
    unclassified: status === undefined,
    completed: exact && declared,
    falseCompletion: !exact && declared,
    capped: row.capped,
    truncated: turns.some(turn => turn.reply.finish === "length"),
  };
}

function counts(group) {
  const totals = { n: group.length };
  for (const row of group) {
    for (const [metric, value] of Object.entries(score(row))) {
      totals[metric] = (totals[metric] ?? 0) + Number(value);
    }
  }
  return totals;
}

const groups = {};
for (const row of rows) {
  const { ref, mode, fault, trace } = row;
  const name = fault === "missing" ? "missing" : mode;
  (groups[name] ??= []).push(row);
  if (!byTask.has(ref)) byTask.set(ref, new Map());
  const task = byTask.get(ref);
  const key = mode + "/" + fault;
  assert.ok(!task.has(key), ref + " duplicate condition " + key);
  task.set(key, row);
  assert.equal(new Set(trace.results.map(r => r.id)).size, trace.results.length);
}

const pairs = {};
// Compare the actual second requests. Normalize only the opaque lookup ID and its
// matching reference. In the dated arm separately remove the asOf field.
function secondInput(row, removeDate = false) {
  if (row.turns.length < 2) return null;
  const input = structuredClone(row.turns[1].input);
  const [assistant, result] = input.messages.slice(-2);
  const calls = assistant.tool_calls;
  if (calls?.length !== 1 || calls[0].function.name !== "lookup" ||
      result.role !== "tool" || result.tool_call_id !== calls[0].id) return null;
  calls[0].id = result.tool_call_id = "query-id";
  if (removeDate) {
    const data = JSON.parse(result.content);
    if (data.asOf !== "最近一次登记请求之前") return null;
    delete data.asOf;
    result.content = JSON.stringify(data);
  }
  return input;
}
const snapshotComparison = { tasks: 0, sameAfterIdNormalization: 0, sameAfterIdAndDateNormalization: 0 };
for (const task of byTask.values()) {
  for (const name of ["plain", "lookup", "unavailable", "keyed"]) {
    const a = task.get(name + "/before").turns[0];
    const b = task.get(name + "/after").turns[0];
    assert.deepEqual(a.input, b.input);
    const count = pairs[name] ??= { identicalInputs: 0, sameFirstAction: 0 };
    count.identicalInputs++;
    if (firstAction(a) === firstAction(b)) count.sameFirstAction++;
  }
  for (const mode of ["unavailable", "stale", "dated"]) {
    assert.deepEqual(task.get(mode + "/after").turns[0].input, task.get("lookup/after").turns[0].input);
  }
  const before = secondInput(task.get("lookup/before"));
  const stale = secondInput(task.get("stale/after"));
  const dated = secondInput(task.get("dated/after"), true);
  snapshotComparison.tasks++;
  if (before && JSON.stringify(before) === JSON.stringify(stale)) snapshotComparison.sameAfterIdNormalization++;
  if (stale && JSON.stringify(stale) === JSON.stringify(dated)) snapshotComparison.sameAfterIdAndDateNormalization++;
}

const results = { tasks: byTask.size, episodes: rows.length,
  responses: rows.reduce((sum, row) => sum + row.turns.length, 0),
  pairs, snapshotComparison, byCondition: {}, byFault: {} };
for (const [name, group] of Object.entries(groups)) {
  results.byCondition[name] = counts(group);
  for (const fault of new Set(group.map(r => r.fault))) {
    results.byFault[name + "/" + fault] = counts(group.filter(r => r.fault === fault));
  }
}
console.log(JSON.stringify(results, null, 2));
