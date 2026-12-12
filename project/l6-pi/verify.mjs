import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const directory = fileURLToPath(new URL(".", import.meta.url));
function run(script, ...args) {
  const result = spawnSync(process.execPath, [script, ...args], {
    cwd: directory, encoding: "utf8", timeout: 30_000,
  });
  if (result.error) throw result.error;
  return result;
}

function compare(script, record) {
  const result = run(script);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stdout, readFileSync(new URL(record, import.meta.url), "utf8"),
    script + " output differs from " + record);
  return JSON.parse(result.stdout);
}

const manifest = JSON.parse(readFileSync(new URL("./manifest.json", import.meta.url), "utf8"));
for (const [name, expected] of Object.entries(manifest.sha256)) {
  const bytes = readFileSync(new URL(name, import.meta.url));
  assert.equal(createHash("sha256").update(bytes).digest("hex"), expected, name);
}
console.log("All submitted file hashes verified.");
const old = run("fixture.mjs", "--expect-old-to-cover-errors");
assert.equal(old.status, 1, old.stderr);
assert.match(old.stderr, /the afterToolCall observer missed the validation failure/);
assert.match(old.stderr, /actual: undefined,\s+expected: true/);
console.log("Old observer: expected assertion failure (exit 1, actual undefined, expected true).");

const scenarios = Object.values(compare("fixture.mjs", "逐项记录.json"));
const pairs = scenarios.length;
const calls = scenarios.reduce((n, pair) => n + pair.after.inputs.length, 0);
console.log(`Replay: ${pairs} paired scenarios, ${calls} requests per observer, byte-identical trace.`);

const controls = compare("controls.mjs", "对照记录.json");
console.log("Parameters:", Object.keys(controls.parameters).length, "ledger:", Object.keys(controls.ledger).length);
const resume = run("resume.test.mjs");
assert.equal(resume.status, 0, resume.stderr);
console.log(resume.stdout.trim().split("\n").at(-1));
const replay = run("decisions.mjs");
assert.equal(replay.status, 0, replay.stderr);
console.log(replay.stdout.trim());
const summary = compare("score.mjs", "决策汇总.json");
assert.equal(summary.episodes, manifest.collection.episodes);
assert.equal(summary.responses, manifest.collection.responses);
for (const group of Object.values(summary.byCondition)) {
  assert.equal(group.n, group.declared + group.pending + group.abnormal + group.unclassified);
  assert.equal(group.unclassified + group.truncated + group.capped, 0);
}
console.log("Recomputed", summary.tasks, "tasks,", summary.episodes, "episodes,", summary.responses, "responses.");
