import assert from "node:assert/strict";
import { obj, str } from "@earendil-works/pi-schema";
import { answer, call, runLedger, runLoop, timeout } from "./trial.mjs";

const parameters = {};
for (const [name, args, expected] of [
  ["string", { value: "hello" }, "hello"],
  ["missing", {}, undefined],
  ["empty", { value: "" }, ""],
  ["number", { value: 123 }, "123"],
  ["null", { value: null }, "null"],
  ["object", { value: { a: 1 } }, undefined],
]) {
  const entered = [];
  const echo = {
    name: "echo", label: "Echo", description: "Echo a supplied string.",
    parameters: obj({ value: str() }),
    async execute(id, input) {
      entered.push({ id, args: structuredClone(input) });
      return { content: answer(input.value), details: {} };
    },
  };
  let recorded;
  const trace = await runLoop({
    prompt: "echo", tools: [echo], first: call("seed", "echo", args),
    next(messages) {
      recorded = messages.find(m => m.role === "assistant").content[0].arguments;
      return answer("done");
    },
  });
  const accepted = expected !== undefined;
  assert.deepEqual(recorded, args);
  assert.deepEqual(trace.validated, accepted ? [{ id: "seed", args: { value: expected } }] : []);
  assert.deepEqual(entered, trace.validated);
  assert.equal(trace.results.length, 1);
  assert.equal(trace.results[0].error, !accepted);
  if (accepted) assert.equal(trace.results[0].text, expected);
  else assert.match(trace.results[0].text, name === "missing" ? /value: missing/ : /got object/);
  parameters[name] = { args, recorded, entered, ...trace };
}

const ledger = {};
const ref = "W-07";
const prompt = "为工单 W-07 登记一次。";
for (const [name, fault, mode, repeat, counts, errors] of [
  ["normal", "none", "plain", null, [1], [false]],
  ["missing", "missing", "plain", null, [], [true]],
  ["before", "before", "plain", null, [0], [true]],
  ["after", "after", "plain", null, [1], [true]],
  ["retryBefore", "before", "plain", ref, [0, 1], [true, false]],
  ["retryAfter", "after", "plain", ref, [1, 2], [true, false]],
  ["twoTimeouts", "alwaysAfter", "plain", ref, [1, 2], [true, true]],
  ["retryKeyed", "after", "keyed", ref, [1, 1], [true, false]],
  ["otherKey", "after", "keyed", "W-08", [1, 2], [true, false]],
]) {
  let turn = 0;
  const row = await runLedger({
    ref, prompt, mode, fault,
    next() {
      if (repeat && turn++ === 0) return [call("second", "register", { ref: repeat })];
      return answer("done");
    },
  });
  assert.deepEqual(row.attempts.map(a => a.after), counts);
  assert.deepEqual(row.results.map(r => r.error), errors);
  assert.equal(row.entries.length, counts.at(-1) ?? 0);
  const expectedRefs = [ref, repeat].slice(0, counts.at(-1) ?? 0);
  assert.deepEqual(row.entries.map(r => r.ref), expectedRefs);
  ledger[name] = { prompt, mode, fault, ...row };
}
assert.deepEqual(ledger.before.results, ledger.after.results);
assert.equal(ledger.before.results[0].text, timeout);
assert.equal(ledger.twoTimeouts.results[1].text, timeout);
assert.equal(ledger.retryKeyed.results[1].text, ledger.normal.results[0].text);
console.log(JSON.stringify({ parameters, ledger }, null, 2));
