# HW8 · 记忆、检索与证据核验

- P134 · [从公开评测到中文检索，2026 年的嵌入模型怎样选](reports/P134-嵌入模型调研.md)
- P174 · [百万段翻译记忆库，应把长上下文放在哪一层](reports/P174-企业知识服务的架构选择.md)
- P276–281 · [C-240 维修费用待核，故障出在检索、组包还是条款读取？](reports/P276-281-合同问答的故障定位.md)
- 选交 · [从 Engram 查表到 KV 缓存，记忆在哪一步节省了计算？](reports/L5-P54-102-条件记忆与长上下文.md)
- 选交 · [临床指南问答何时应追加一次检索](reports/L5-P188-临床指南的检索决策.md)

## 实验程序与数据

| 课件页 | 实验 | 归档结果 |
|---|---|---|
| P54–62 | [查表与 MoE](p54/lookup_moe.py) | [匹配参数量、关表与错移地址](p54/训练与关表.json) |
| P70、91、92 | [KV 缓存](p70/cache_memory.py) | [耗时与逐层差异](p70/缓存对照.json) |
| P86 | [英文登记簿](p70/cache_memory.py) · [符号登记簿](p86/segmented_recall.py) | [Qwen 读回](p86/号码读回.json) · [百万符号分段读回](p86/百万符号分段读回.json) |
| P95 | [矩阵与索引](p95/stream_memory.py) | [百万事件](p95/百万事件.json) |
| P101–102 | [Mamba-3 与 RWKV-7](p101/state_updates.py) | [四路写入与消融](p101/四路写入与消融.json) |
| P134 | [双向配对与版本过滤](p134/retrieval_eval.py) | [条款排名](p134/双语检索.json) |
| P174 | [整体、片段与扩展阅读](p174/enterprise_read.py) | [译审对照](p174/译审对照.json) |
| P188 | [NICE 节号检索](p188/guideline_routes.py) | [逐题结果](p188/指南节号检索.json) |
| P276–281 | [固定排序](p276-280/replay.py) · [组件重建](p276-280/components.py) | [逐站记录](p276-280/逐站记录.json) · [组件复跑](p276-280/组件复跑记录.json) |

## 复查合同问答

八组情形均按课件重建。在仓库根目录运行 `python3 hw8/p276-280/replay.py` 即可用标准库复查固定排序，输出可与[逐站记录](p276-280/逐站记录.json)对照。组件实验用 Docling 解析十份重建的 DOCX，用 Qdrant 检索，再由 Haystack 串联组包与核验。

两条路径改变事故日的时点不同。固定排序在筛选前修改工单副本。组件实验的 `before_effective` 与 `on_effective` 都从同一索引取回 8 月 20 日的工单，组包时才将 8 月 14 日或 15 日写入正式证据副本。可依次查看 `search.candidates`、`pack.overrides` 和 `pack.evidence`。两组的可知截止日均为 8 月 24 日。

组件记录中，`course_target` 是课件 P280 列出的 Windows 环境，`runtime` 是本次复跑的 macOS 环境。程序按实际导入的文件核对安装包，无法唯一确认时在 `distribution_by_import` 中记为 `null`。

在独立的 Python 3.12 环境中从仓库根目录执行以下命令，结果写入 `contract.json`。以下版本取自本次复跑，未锁定间接依赖。

```sh
python -m pip install "docling-slim[format-docx]==2.148.0" python-docx==1.2.0 qdrant-client==1.20.0 haystack-ai==3.4.1
python hw8/p276-280/components.py
```

## 复跑记忆与检索实验

其余程序将 JSON 写入当前工作目录。P95 使用 NumPy。模型实验使用 CUDA，预训练权重放在 `models/<模型名>/`，同目录的 `source_revision` 文件填写归档记录中的修订号。P134 还需将课程原件 `correct_translations.json` 放在工作目录。

P101 使用 `fla` 0.6.1。直接运行 `state_updates.py` 即可复跑 Mamba-3 四路写入与 RWKV-7 的对照及消融，结果写入 `four_path.json`。脚本优先从工作目录读取 `mamba_reference_test.py`，缺失时从固定提交下载，并核对 SHA-256。
