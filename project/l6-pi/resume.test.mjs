import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { run } from "./decisions.mjs";

const [first, second] = readFileSync(new URL("./Qwen逐轮记录.jsonl", import.meta.url), "utf8").split("\n");
const expected = first + "\n" + second + "\n";
const dir = mkdtempSync(join(tmpdir(), "pi-resume-"));
const collect = join(dir, "fresh.jsonl");
const options = { collect, limit: 2 };
async function resume(prefix) {
  writeFileSync(collect, prefix);
  const remaining = JSON.parse(second).turns;
  await run(options, async input => {
    const turn = remaining.shift();
    assert.deepEqual(input, turn.input);
    return turn.reply;
  });
  assert.equal(remaining.length, 0);
  assert.equal(readFileSync(collect, "utf8"), expected);
}

try {
  await resume(first); // Valid JSON without its final newline.
  const bytes = Buffer.from(second);
  const split = bytes.findIndex(b => b >= 0xc0);
  assert.ok(split > 0);
  const fragment = bytes.subarray(0, split + 1);
  await resume(Buffer.concat([Buffer.from(first + "\n"), fragment]));
  const backups = readdirSync(dir).filter(name => name.startsWith("fresh.jsonl.partial-"));
  assert.equal(backups.length, 1);
  assert.deepEqual(readFileSync(join(dir, backups[0])), fragment);

  for (const bad of [
    first + "\n{\n", "{\n" + second, first + "\nnull", second + "\n{",
  ]) {
    writeFileSync(collect, bad);
    let requested = false;
    await assert.rejects(run(options, () => { requested = true; throw new Error("unexpected inference"); }));
    assert.equal(requested, false);
    assert.equal(readFileSync(collect, "utf8"), bad);
  }
  assert.equal(readdirSync(dir).length, 2);
  console.log("Resume: missing newline, partial UTF-8 and invalid records checked.");
} finally {
  rmSync(dir, { recursive: true, force: true });
}
