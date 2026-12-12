# 期末工程 · Pi 工具调用与 Qwen4 重试决策

[单人报告](l6-pi/回答.md) · [单人提交包](Pi工具调用-单人提交包.zip) · [复验说明](l6-pi/README.md) · [版本与校验清单](l6-pi/manifest.json)

| 问题 | 程序 | 证据 |
|---|---|---|
| 缺参调用在哪里漏记？ | [夹具](l6-pi/fixture.mjs) · [观察器差异](l6-pi/observer.patch) | [七组对照](l6-pi/逐项记录.json) |
| 超时发生在写入前还是写入后？ | [登记流程](l6-pi/trial.mjs) · [对照](l6-pi/controls.mjs) | [参数与写入记录](l6-pi/对照记录.json) · [会话回读](l6-pi/会话回读.json) |
| 查询时点如何影响重试？ | [采样与回放](l6-pi/decisions.mjs) · [计分](l6-pi/score.mjs) | [156 次会话](l6-pi/Qwen逐轮记录.jsonl) · [决策汇总](l6-pi/决策汇总.json) |

在 `l6-pi/` 使用 Node.js 22.19.0 和 npm 10.9.3。先安装锁定依赖，再运行 `npm run verify`。回放不需要启动模型服务。[续采测试](l6-pi/resume.test.mjs)还会核对缺换行、未写完的末行和损坏记录的处理。[打包脚本](打包.py)会更新清单与 ZIP，不属于只读复验步骤。
