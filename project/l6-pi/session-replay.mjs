import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const source = process.argv[2];
if (!source) throw new Error("Pass the pinned upstream path to core/session-manager.ts");
const { SessionManager } = await import(pathToFileURL(resolve(source)).href);
const trace = JSON.parse(readFileSync(new URL("./逐项记录.json", import.meta.url), "utf8"));
const { ledger } = JSON.parse(readFileSync(new URL("./对照记录.json", import.meta.url), "utf8"));

function reopen(dir, prompt, pairs) {
  const session = SessionManager.create(dir, dir);
  const root = session.appendMessage({ role: "user", content: prompt, timestamp: 0 });
  const leaves = {};
  for (const [name, { call, result }] of Object.entries(pairs)) {
    session.branch(root);
    const assistant = session.appendMessage({
      role: "assistant", provider: "openai", api: "openai-responses", model: "fixture",
      stopReason: "toolUse", content: [call], timestamp: 1,
      usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
    });
    const leaf = session.appendMessage({ role: "toolResult", toolCallId: result.id, toolName: call.name,
      isError: result.error, content: [{ type: "text", text: result.text }], timestamp: 2 });
    leaves[name] = { assistant, leaf };
  }
  const file = session.getSessionFile();
  const rows = readFileSync(file, "utf8").trim().split("\n").map(line => JSON.parse(line));
  assert.equal(rows[0].type, "session");
  assert.equal(rows.length, 2 + 2 * Object.keys(pairs).length);
  const parents = new Map(rows.slice(1).map(entry => [entry.id, entry.parentId]));
  assert.equal(parents.get(root), null);
  const opened = SessionManager.open(file, dir);
  const last = Object.keys(leaves).at(-1);
  assert.equal(opened.getLeafId(), leaves[last].leaf);
  const branches = {};
  for (const [name, { assistant, leaf }] of Object.entries(leaves)) {
    assert.equal(parents.get(assistant), root);
    assert.equal(parents.get(leaf), assistant);
    opened.branch(leaf);
    assert.deepEqual(opened.getBranch().map(entry => entry.id), [root, assistant, leaf]);
    const { messages } = opened.buildSessionContext();
    const roles = messages.map(message => message.role);
    assert.deepEqual(roles, ["user", "assistant", "toolResult"]);
    const receipt = messages[2];
    const result = { id: receipt.toolCallId, error: receipt.isError, text: receipt.content[0].text };
    assert.deepEqual(messages[1].content[0], pairs[name].call);
    assert.equal(receipt.toolName, pairs[name].call.name);
    assert.deepEqual(result, pairs[name].result);
    branches[name] = { roles, result };
  }
  return { jsonlLines: rows.length, messageEntries: parents.size, initialBranchOnReopen: last, branches };
}

const dir = mkdtempSync(join(tmpdir(), "pi-session-replay-"));
try {
  const echoCases = {};
  for (const name of ["valid", "missing"]) {
    const run = trace[name].after;
    const result = run.modelInputs[1][0];
    const call = { type: "toolCall", id: result.id, name: "echo", arguments: run.inputs[0] };
    echoCases[name] = { call, result };
  }
  const writeCases = {};
  for (const name of ["before", "after"]) {
    const run = ledger[name];
    const { id, error, text } = run.results[0];
    writeCases[name] = { call: run.first, result: { id, error, text } };
  }
  assert.deepEqual(writeCases.before, writeCases.after);
  assert.equal(ledger.before.entries.length, 0);
  assert.equal(ledger.after.entries.length, 1);
  const echo = reopen(dir, "echo", echoCases);
  const register = reopen(dir, ledger.before.prompt, writeCases);
  assert.deepEqual(register.branches.before, register.branches.after);
  console.log(JSON.stringify({ echo, register }, null, 2));
} finally {
  rmSync(dir, { recursive: true, force: true });
}
