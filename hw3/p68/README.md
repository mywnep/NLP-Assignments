# P68 断句与标点恢复数据

[P68 实验报告](P68-断句与标点恢复实验报告.md) 汇总了四组微调结果与长篇古文解码实验。原始新闻语料取自课程群发布的“1998-上半年-带音”压缩包，解压后将六个月的文本放在仓库根目录的 `files/1998-上半年-带音/` 下。

在课程仓库根目录运行 `python3 hw3/p68/prepare.py` 可从原始半年语料重新生成数据。脚本只使用 Python 标准库，需要 Python 3.10 或以上。生成好的数据在 `hw3/p68/data/`，训练时可直接使用三个 JSONL 文件。日期划分为 1–5 月训练、6 月 1–15 日验证、6 月 16–30 日测试。

每行是一段。模型输入为 `text`，监督信号为 `labels`。每个数字表示对应字符**之后**的标点，依次为 0 无标点、1 逗号、2 句号、3 问号、4 感叹号、5 分号、6 冒号、7 顿号。例如，“读书，明理。”对应输入“读书明理”和标签串 `0102`。`target` 为清洗后带标点的参考答案，仅用于核对。数据按字符对齐，使用 BERT 分词器时需根据字符位置对齐标签，屏蔽特殊 token 和 padding。

清洗去除了分词空格、注音、配图标记和任务以外的标点，词内数字间的点号、逗号与冒号保留为半角字符。单个位置出现多个目标标点、段首有目标标点或含损坏字节的段落跳过。按日期优先保留输入全文相同的文章，后一个集合里与先前集合输入完全相同的段落也会剔除。`stats.json` 记录原文件校验和、过滤数、各类标签和样本量。

`article` 标识原文章，`row` 和 `line` 分别是语料中的段落编号和原文件行号。长段没有切窗，便于评测长文本推理。数据只包含现代新闻。

## 实验一　4090 上的 BERT 微调

在已安装 CUDA 版 PyTorch 的镜像内，从课程仓库根目录运行：

```bash
python -m pip install "transformers==4.56.2" "accelerate==1.10.1"
python hw3/p68/train.py --batch-size 16
```

脚本加载 `google-bert/bert-base-chinese` 的预训练权重，可用 `--model` 指定完整的本地模型目录。每段按字符对齐标签，超过 510 个正文 token 时切成互不重叠的块。每批按相近长度组批，再补到批内最长序列的 8 的倍数。单卡开启 BF16 混合精度、普通交叉熵、AdamW，初始学习率为 2e-5。建议用最长块实测显存和吞吐后选定正式批量。

默认先训练 3 轮。每轮用验证集计算标点 micro-F1、断句 F1 和各类标点 F1，保存含优化器、调度器和随机状态的检查点，并按标点 micro-F1 选择最佳模型。学习率按 5 轮线性衰减。需要继续时，保持数据和 batch size 一致，从最近一轮恢复到指定总轮数：

```bash
python hw3/p68/train.py --resume --epochs 5 --batch-size 16
```

训练只读取训练集和验证集。默认输出位置为 `hw3/p68/runs/bert-base/`，每个检查点内的 `trainer_state.json` 记录指标和最佳检查点路径。测试集留到模型选定后使用。

## 从初始 BERT 开始的两组独立对照

使用同一份原始预训练模型，默认训练 3 轮。已有实例的本地初始权重可通过 `--model /workspace/p68/base-verified` 指定。

```bash
python hw3/p68/train.py --batch-size 16 --rare-weight 2
python hw3/p68/train.py --token-budget 4096
```

第一组仅将真实标签为分号或叹号的位置权重加倍，其余类别权重为 1。第二组使用普通交叉熵，将每批样本数乘以补齐后的序列长度限制在 4096 以内，计入特殊符号和 padding。训练块先按相近长度组批，每轮打乱批次顺序，所有块在每轮各出现一次。两组都沿用验证批量 16，按七类标点的验证 macro-F1 选检查点，同时记录 micro-F1、断句 F1 和各类标点 F1。默认输出目录分别为 `runs/bert-base-rare2`、`runs/bert-base-tokens4096`。

最终方案同时使用 4096 token 组批和加权交叉熵：

```bash
python hw3/p68/train.py --token-budget 4096 --rare-weight 2
```

报告采用该组第 3 轮的 `runs/bert-base-tokens4096-rare2/checkpoint-7995`。复现长文解码时，把该检查点的模型配置、权重和分词器文件放在 `hw3/p68/models/bert-base-tokens4096-rare2/checkpoint-7995/`。四组各轮指标见[验证集对照](results/四组验证对照.md)。

四份末轮记录的 `log_history` 均包含三轮验证结果。按 `epoch` 和 `step` 可定位表中的各行，包括 4096 token 普通交叉熵组在第 2 轮取得的最高验证 macro-F1。固定批量、普通交叉熵的基线日志未单列 macro-F1，复算时对七类标点各自的 `eval_f1_*` 取算术平均，最后再四舍五入。

| 批量 | 普通交叉熵 | 加权交叉熵 |
|---|---|---|
| 固定 16 | [三轮记录](results/checkpoint-19269/trainer_state.json) | [三轮记录](results/bert-base-rare2/checkpoint-19269/trainer_state.json) |
| 4096 token | [三轮记录](results/bert-base-tokens4096/checkpoint-7995/trainer_state.json) | [三轮记录](results/bert-base-tokens4096-rare2/checkpoint-7995/trainer_state.json) |
