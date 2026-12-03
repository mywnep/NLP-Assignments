# HW1 补充思考：大模型时代还需要 n-gram 吗？

**n-gram 仍有实际价值，可以承担候选打分、语料筛选、概率补充和文本匹配等具体任务。**它既能作为语言模型参与预测，也能作为文本片段用于索引和统计。

## 除草稿生成之外的应用

| 应用 | 具体作用 | 实例 |
| --- | --- | --- |
| 语音识别候选打分 | 根据词语搭配概率，辅助选择转写候选；用领域文本训练模型，支持专业表达 | NVIDIA NeMo 支持 n-gram 与语音解码融合，包括 KenLM 与 NGPU-LM。[文档](https://docs.nvidia.com/nemo-framework/user-guide/25.09/nemotoolkit/asr/asr_language_modeling_and_customization.html) |
| 训练语料筛选 | 用困惑度衡量文本与参考语料分布的接近程度，辅助大规模筛选 | CCNet 使用 KenLM 对网页文本评分、分桶。这里的分数反映分布相似性，不代表事实正确性。[项目](https://github.com/facebookresearch/cc_net) |
| 与神经模型混合预测 | 将语料中的搭配统计与神经模型的预测概率结合，补充具体表达的统计信息 | Infini-gram 展示了与神经语言模型结合后降低困惑度的结果。[论文](https://arxiv.org/abs/2401.17377) |
| 语料分析与模型记忆研究 | 查询表达的出现频率，定位模型输出在被索引语料中的匹配片段，研究记忆与数据重合 | Infini-gram 提供大规模计数与检索能力，已用于记忆、成员推断和数据整理等研究。[项目](https://infini-gram.io/) |
| 训练数据去重 | 将文档表示为连续词片段，利用重合程度识别近似重复内容 | Hugging Face DataTrove 使用 n-gram 片段配合 MinHash 去重。[实现](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py) |
| 搜索与输入补全 | 用字符片段建立索引，支持部分词匹配和输入过程中的候选提示 | Elasticsearch 提供 n-gram 与 edge n-gram 索引工具。[文档](https://www.elastic.co/docs/reference/text-analysis/analysis-edgengram-tokenfilter) |

上述应用涉及两种不同层次：**n-gram 语言模型**估计条件概率，前面讨论的平滑方法用于这一层；**n-gram 特征与索引**使用连续文本片段，去重和搜索不一定需要语言模型或平滑。

## Infini-gram 与第四题的联系

Infini-gram 使用后缀数组按需查询计数，支持无固定阶数上限的 n-gram 建模，避免显式存储所有阶的计数表。它说明，通过专门的数据结构和算法，可以缓解长上下文计数的工程成本。

这与第四题中“工程成本高”的判断并不冲突：工程挑战可以通过设计得到缓解，而有限语料中的稀疏性、对具体词串的依赖以及结构泛化问题仍然存在。**更高效地查询长词串，并不等于自动学会不同词串背后的共同语言结构。**
