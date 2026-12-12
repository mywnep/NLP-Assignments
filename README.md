# 大语言模型与应用实践 · 2026 秋

课程作业按 HW1–HW8 编排。第六讲随页练习与期末工程分开归档。页码按各讲幻灯片从 1 起算。

| 作业 | 报告与思考题 | 实验入口 |
|---|---|---|
| HW1 | [《人民日报》n-gram](hw1/hw1-人民日报ngram实验报告.md) · [平滑与长依赖](hw1/hw1-思考题.md) · [现代应用](hw1/hw1-补充思考.md) | [清洗](hw1/clean_corpus.py) · [训练对比](hw1/models/training_comparison.tsv) · [24 份续写](hw1/generation/samples/) |
| HW2 | [词表示](hw2/hw2-思考题.md) · [版面分类](hw2/p137/README.md) · [影视推荐](hw2/hw2-P147-影视推荐.md) | [实验脚本](hw2/p137/experiment.py) · [近邻词与分类结果](hw2/p137/results.json) |
| HW3 | [断句与标点恢复](hw3/p68/P68-断句与标点恢复实验报告.md) · [下一代 BERT](hw3/P91-下一代BERT的设计与验证.md) | [P68 复现](hw3/p68/README.md) · [P91 注意力实验](hw3/p91/attention.py) · [配对结果](hw3/p91/results.json) |
| HW4 | [系统提示词](hw4/P15-系统提示词的来源与权限.md) · [规则翻译](hw4/P66-先拆条件能否改善规则翻译.md) · [诗词英译](hw4/P89-唐诗宋词英译中的提示取舍.md) | [P15 逐句核对](hw4/p15/内部组逐条核对.md) · [P66、P89 评分](hw4/review_translation.py) |
| [HW5](hw5/README.md) | [在线 DPO](hw5/p123-124/回答.md) · [宪法原则](hw5/p126/回答.md) · [后训练综述](hw5/p226/研究报告.md) | [偏好对照](hw5/p126/judge.py) · [计分核验](hw5/p226/核验结果.json) |
| [HW6](hw6/README.md) | [过程奖励](hw6/reports/P63-过程奖励模型的首错定位.md) · [译文审校](hw6/reports/P123-124-受约束翻译的候选与审校.md) · [翻译协议](hw6/reports/P130-标准条款翻译的四种调用协议.md) | [四种协议与术语对照](hw6/p130/) |
| [HW7](hw7/README.md) | [候选预算](hw7/reports/P133-134-候选覆盖与有限预算.md) · [补交审核](hw7/reports/P135-课程助理的补交审核.md) | [审核程序](hw7/p135/run.py) · [逐项结果](hw7/p135/逐项记录.json) |
| [HW8](hw8/README.md) | [嵌入检索](hw8/reports/P134-嵌入模型调研.md) · [企业知识服务](hw8/reports/P174-企业知识服务的架构选择.md) · [合同问答](hw8/reports/P276-281-合同问答的故障定位.md) | [模型与记忆实验](hw8/README.md#实验程序与数据) · [合同重放](hw8/p276-280/) |
| [L6 随页](l6/README.md) | [五篇独立思考题](l6/README.md#独立思考题) · [审批、恢复与工单核验](l6/reports/L6-P124-P137-P170-173-审批恢复与工单核验.md) | [审批事务](l6/p124/) · [影像读取](l6/p169-173/) |
| [期末工程](project/README.md) | [工具调用失败之后——Pi 的执行语义与 Qwen4 的重试决策](project/l6-pi/回答.md) | [复验步骤](project/l6-pi/README.md) · [提交包](project/Pi工具调用-单人提交包.zip) |

HW6 起，各作业目录的 README 按课件页码列出合帖与实验材料。选交内容还包括[第四讲随页思考](hw6/reports/L4-随页思考.md)、[条件记忆与长上下文](hw8/reports/L5-P54-102-条件记忆与长上下文.md)及[指南节号检索](hw8/reports/L5-P188-临床指南的检索决策.md)。

HW3 P91 在 64 词元合成序列上检验远距离证据读取。8K 上下文属于模型设计假设。

## 先从已有记录复查

在仓库根目录运行。前四条只用 Python 标准库；最后一条只需 Node.js 22.19.0，不安装 Pi 依赖，也不调用模型。

```sh
python3 hw4/review_translation.py p66 test summary
python3 hw4/review_translation.py p89 test summary
python3 hw8/p276-280/replay.py
python3 l6/p124/recovery.py
node project/l6-pi/score.mjs
```

## 重新运行实验所需的本地材料

原始课件、课堂语料和模型权重未收录。请使用有权访问的原件。训练与推理环境相互独立，具体参数见各作业目录。

- HW1–3：《人民日报》1998 上半年六个月原件放到 `files/1998-上半年-带音/`。文件名与校验值见 [P68 统计](hw3/p68/data/stats.json)。
- HW4–7：Apple Silicon 上的生成实验使用 MLX 与 MLX-LM；P15 的公开分类子集另需 PyArrow。HW6 读取 `files/translation_errors.json`，SHA-256 为 `59ff31f903d22d1ab74e46f268134b808173c943dee5ef0420428d0d319e912e`。
- HW8 P134：把 `correct_translations.json` 放在运行目录，SHA-256 为 `4f065f021aab322e8d241f6c82d14fa9ae71e063796c326dc7f1ca7de18ba1c7`。HW6 术语表的行号也以此文件为准。
- L6：原始工单与协议来自第六讲课件，所需图名和环境见 [L6 目录](l6/README.md)。期末工程的归档回放不需要这些图片。
