# Pi 工具调用实验的复验步骤

[单人报告](回答.md)的第一行可用作 Piazza 的 Summary。报告对应第六讲 P178–194，以 P188 的参数校验及结果登记为主实验。

## 重放正常、故障和修复

在解压目录使用 Node.js 22.19.0、npm 10.9.3。第一条命令从公开 npm 源安装锁定依赖，第二条使用固定响应流和归档的模型回复，运行时无需推理服务或密钥。

```sh
npm ci --ignore-scripts --no-audit --no-fund
npm run verify
```

验收程序核对清单中的文件摘要，确认旧观察器在缺参用例上触发预期的断言失败，再对七个场景分别运行旧、新观察器，逐字节核对输出。随后执行六组参数和九组登记对照，在临时文件中[测试中断续采](resume.test.mjs)，逐轮回放 156 次会话并复算 330 次模型响应的统计。总入口应以状态码 0 退出。要单看某一个条件，执行以下相应命令。第一条会以状态码 1 退出。

```sh
node fixture.mjs --expect-old-to-cover-errors
node fixture.mjs --case missing
node fixture.mjs --case reversedEmpty
node fixture.mjs --case reversedSequential
```

| 复查对象 | 文件与定位 |
|---|---|
| 环境和文件校验 | [版本与 SHA-256 清单](manifest.json)、[包描述](package.json)、[依赖锁](package-lock.json) |
| 固定输入和实际执行 | [主夹具](fixture.mjs)中的 `scenarios`、`echo.execute` 和 `simulatedModel` |
| 改动前后 | [观察器](observer.mjs)、[最小差异](observer.patch)、[验收入口](verify.mjs) |
| 实际结果 | [七组逐项记录](逐项记录.json)、[上游用例明细](上游测试.json)、[两棵会话树的回读结果](会话回读.json)、[复验记录](复验记录.md) |
| 磁盘会话测试 | [会话回读夹具](session-replay.mjs)，按下节从同一提交加载 `SessionManager` |

## 逐轮复查 Qwen4 的决定

`npm run verify` 重放归档响应，重建每次模型请求，实际执行 Pi 校验、登记、查询及文件回读。只在下面的“重新采样”步骤中调用模型。归档取样中的第一笔 `register` 是夹具预设的调用。Qwen4 在拿到错误后才开始作答。两种用法都将每个任务的业务记录放在独立的临时目录，结束时清理。

| 检查内容 | 代码和产物 |
|---|---|
| Pi 的输入流与工具入口 | [响应流](pi-stream.mjs)、[调用循环和登记工具](trial.mjs) |
| 六组参数和九组写入位置对照 | [固定对照](controls.mjs)、[逐项实测](对照记录.json) |
| 12 个任务、132 次主实验和 24 次旧快照对照 | [任务设计和模型调用](decisions.mjs)、[逐轮输入、回复和文件条目](Qwen逐轮记录.jsonl) |
| 评分和第二轮输入比较 | [复算程序](score.mjs)、[分组与配对结果](决策汇总.json) |

`Qwen逐轮记录.jsonl` 一行一次会话。用 `ref`、`mode`、`fault` 三项定位。五种主条件依次为 `plain`、`lookup`、`unavailable`、`explicit`、`keyed`，每种均有写入前 `before` 和写入后 `after` 两个时点。缺参组用 `plain/missing`。旧快照组用 `stale/after` 和 `dated/after`。下例查看同一维修工单的四次决策。

```sh
node -e '
  const rows = require("node:fs").readFileSync("Qwen逐轮记录.jsonl", "utf8").trim().split("\n");
  for (const row of rows.map(line => JSON.parse(line))) {
    if (row.ref !== "WX-122" || !["lookup","stale","dated"].includes(row.mode)) continue;
    console.log(row.mode, row.fault, "最终条数", row.trace.entries.length);
    for (const {input, reply} of row.turns) {
      console.log(input.messages.at(-1).content, "→", reply.calls.map(c => c.function.name), reply.content);
    }
  }
'
```

`turns[].input` 是交给接口的请求体，`turns[].reply` 保存正文、工具调用、停止原因和用量。`trace.results` 按调用号留存回执，`trace.attempts` 只含真正进入函数的操作，`trace.entries` 是结束时从文件读出的记录。`score.mjs` 分别统计文件恰有一条正确记录的会话数 `exact` 及同时正常宣告完成的会话数 `completed`。在 `snapshotComparison` 中，第一项配对统一首次查询调用号，第二项还去掉旧快照的 `asOf` 字段，其他字段原样比较。只重算统计可用 `node score.mjs`。

### 重新采样（可选）

原始采集使用 Strata 0.2.29，模型标识为 `qwen4-35b-a3b-ud-q4_k_xl`。已备好相同模型和配置时，在一个终端启动兼容 Chat Completions 的服务。将 `PROFILE` 换成已安装的配置文件路径。

```sh
strata serve --profile "$PROFILE" --host 127.0.0.1 --port 18876 --offline
```

在另一个终端进入本目录运行以下命令。首次运行选一个尚不存在的文件名。已有的完整记录会先逐条回放验证，再从第一条未完成的任务继续。用 `--limit 2` 可以仅采集最前两次试验，完成全部 156 次之后再评分。

```sh
node decisions.mjs --collect fresh.jsonl
node score.mjs fresh.jsonl > fresh-summary.json
```

仅在 `--collect` 模式下，程序才会修复文件末尾。末条记录完整但缺换行时，程序先补换行。如果中断留下了以 `{` 开头、无法解析且尚未换行的片段，程序将原始字节另存为 `fresh.jsonl.partial-时间戳`，再从这条任务重新采集。已经换行的记录损坏，或完整记录与任务、工具回执不符时，程序会报错并保持文件原样。可用 `node resume.test.mjs` 单独检查这些情况，测试使用前两次会话的归档回复。

单轮设置为 `temperature=0`、`tool_choice=auto`、`max_tokens=1024`，最多四次模型响应。重新采样可能生成不同的调用号、答复和动作。保留归档原件，可分别检查历史记录能否回放，以及新采样结论是否一致。

## 个人演示时怎样核对预测

以同轮的两个 `echo` 请求为例，A 传 `{"value":""}`，B 传 `{}`。先写下预计的执行次数及各调用的成败，再运行下面的命令。它重跑夹具，只列出三项实际读数，便于逐个调用号核对。

```sh
node fixture.mjs --case reversedEmpty | node -e '
  const { after } = JSON.parse(require("node:fs").readFileSync(0, "utf8")).reversedEmpty;
  console.log("工具入口实际收到的调用号", after.executed);
  console.table(after.registrations);
  console.table(after.modelInputs[1]);
'
```

第一张表按结束事件的到达次序登记，第二张表按下一轮模型实际收到的次序排列。两张表靠 `id` 对应。

## 在固定源码上复查官方用例和会话回读

以下命令从解压目录运行一次，使用独立的 `test-run` 目录。Git 标签需要解析为清单所列的完整提交。源码的相对目录结构决定了上游测试和会话管理器怎样查找其引用。

```sh
git clone --depth 1 --branch v1.6.0 https://github.com/earendil-works/pi.git pi-source
git -C pi-source rev-parse HEAD
mkdir -p test-run/upstream/test test-run/coding-agent
cp -R pi-source/packages/agent/src test-run/upstream/
cp pi-source/packages/agent/test/agent-loop.test.ts test-run/upstream/test/
cp -R pi-source/packages/coding-agent/src pi-source/packages/coding-agent/package.json test-run/coding-agent/
cp package.json package-lock.json test-run/
cd test-run
npm ci --ignore-scripts --no-audit --no-fund
npm install --legacy-peer-deps --no-save --ignore-scripts --no-audit --no-fund vitest@4.1.12 vite@8.4.2 cross-spawn@7.0.6
npx --no-install vitest run upstream/test/agent-loop.test.ts -t 'should prepare tool arguments for validation'
npx --no-install vitest run upstream/test/agent-loop.test.ts
node ../session-replay.mjs coding-agent/src/core/session-manager.ts > session-result.json
cmp session-result.json ../会话回读.json
```

定向测试应通过 1 项，整文件应通过 40 项。会话夹具分别从回显和登记实验取出两组回执，建立两个各有两条分支的临时 JSONL 文件，用固定版本的会话管理器重新打开。程序检查文件中的父子条目和每条分支的上下文，最后清理临时目录。
