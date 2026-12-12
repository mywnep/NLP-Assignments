# L6 · 审批恢复与工单核验

- 选交 · [批准了什么、写入了几次，怎样从工单查到原始证据？](reports/L6-P124-P137-P170-173-审批恢复与工单核验.md)

| 页码 | 程序 | 归档记录 |
|---|---|---|
| P124、137 | [SQLite 审批与分支恢复](p124/recovery.py) | [逐项事务](p124/逐项记录.json) |
| P169–173 | [Apple Vision](p169-173/read.swift) | [原图坐标和错行对照](p169-173/影像读取记录.json) |
| P169–173 | [OCR 与视觉模型](p169-173/document_routes.py) | [九页、十九字段](p169-173/两种读取路线.json) |

## 复跑说明

在仓库根目录运行 `python3 l6/p124/recovery.py`，程序使用临时 SQLite 数据库并把事务记录输出到标准输出。审批和恢复机制的延伸阅读包括 [Claude Code 钩子](https://code.claude.com/docs/en/hooks)、[DeepSeek Harness 固定版本](https://github.com/deepseek-ai/deepseek-harness/tree/4b399c39a6d1479cd84ca591b4d7c88e24d38a96)和 [LangGraph 持久化机制](https://docs.langchain.com/oss/python/langgraph/persistence)。

影像取自第六讲课件中的 `ppt/media/image12.png`、`ppt/media/image13.png`，在工作目录中分别命名为 `l6-p170.png`、`l6-p171.png`。在 macOS 上运行 `read.swift` 时，按此顺序传入两张原图的路径。

九页实验用 RapidOCR 按行配对，并用 Qwen2.5-VL-3B-Instruct 直接读取字段。运行 `document_routes.py` 需要 CUDA、工作目录中的字体 `NotoSansCJKsc-Regular.otf` 与 `models/Qwen2.5-VL-3B-Instruct/` 下的权重及 `source_revision`。结果写入 `document.json`。文档理解的相关研究可参阅 [LayoutLMv3](https://arxiv.org/abs/2204.08387) 和 [Donut](https://arxiv.org/abs/2111.15664)。

## 独立思考题

| 课件页 | 题目 |
|---|---|
| P32 | [记忆读取能否像 Toolformer 的工具调用一样筛选](p32/回答.md) |
| P69 | [调研翻译系统时，不同视角应补出哪些问题](p69/回答.md) |
| P73 | [只够再做一组电池实验，优先提指标还是分清批次效应](p73/回答.md) |
| P91 | [操作超时再试一次，怎样判断是否幂等](p91/回答.md) |
| P115 | [同一份费用草稿怎样经过两种智能体支架](p115/回答.md) |
