# 评分体系

## 评分链路

| 环节         | 执行方       | 实现位置                      |
| ------------ | ------------ | ----------------------------- |
| 结构解析、关键词、主题相关度等信号提取 | 本地程序 | `thesisev/analyzers.py` |
| 本地格式检测与格式评分 | 本地程序 | `thesisev/scoring_format.py` |
| 内容评价（comment） | 默认 LLM，不可用时回退本地模板 | `thesisev/commentary.py` |
| 内容项评分 | 默认 LLM（每项一次调用），不可用时回退本地规则 | `thesisev/scoring.py` 的 `calculate_score_report()` |
| 评分编排、`key` 分发、格式项追加、汇总与本地可评分性自检 | 本地程序 | `thesisev/scoring.py` |
| 逻辑审查与语气检测 | 本地规则（确定性） | `thesisev/logic_review.py`、`thesisev/analyzers.py` |
| 逻辑/语气深度复核（可选） | 有界 LLM 复核，失败静默降级 | `thesisev/deep_review.py` |

格式检测与格式评价由本地程序完成，按段落**全局合规率**判定并扣分，不是单段抽样；`docx` 快照含页面设置、表格与段落 run 属性，无法判定的规则明确标注「需人工核对」，不会静默通过或全扣。格式分数计入总分。

内容评价与内容项评分默认走 LLM。引擎不可用、单次调用失败或输出预算不足时自动降级，整次评审不中断。降级是**静默**的 —— 判定方法见[故障排查](troubleshooting.md)。

## 六项内容评分

`thesis_tech` 预设的内容评分项（`config/score_thesis_tech.json`）：

| 稳定 `key`            | 名称                 | 满分 | 本地规则实现                                                                                  |
| --------------------- | -------------------- | ---- | --------------------------------------------------------------------------------------------- |
| `topic_workload`      | 选题及工作量         | 20   | `score_topic_workload()`：内容规模、章节完整度、主题聚焦度、技术覆盖                          |
| `research_argument`   | 调查论证             | 10   | `score_research_argument()`：参考文献、引用数量、文献与主题相关性、「因此/表明/综上」等论证表达 |
| `experiment_analysis` | 实验方案、分析与技能 | 10   | `score_experiment_analysis()`：方案、数据处理、分析论证、可行性或效益分析要素                  |
| `writing_quality`     | 论文质量             | 10   | `score_writing_quality()`：仅根据本地识别的书面表达问题扣分；格式问题由独立链路处理            |
| `translation`         | 英文摘要             | 5    | `score_translation()`：中英文摘要是否并存、英文摘要长度与句子完整性                            |
| `innovation`          | 创新                 | 5    | `score_innovation()`：「创新/改进/优化/提出/应用价值」等表述，结合结论章节与技术组合           |

六项内容合计 60 分，加格式项 15 分，`raw_total` 默认 75。具体 `standard` 描述以 `config/score_thesis_tech.json` 为准。

规则化实现集中在 `thesisev/scoring_content.py`。格式评分项（`key = "format"`）由本地程序按 `config/score_thesis_tech_f.json` 的结构化规则扣分，满分 15。

## 总分计算

```python
raw_score = sum(item.score for item in criteria)
raw_total = sum(item.max_score for item in criteria)  # 含格式项：默认 75
score = round(raw_score / raw_total * 100)
```

`raw_total` 为内容项与格式项满分之和（默认 75）。结果中 `score` 为百分制最终分，`raw_score` / `raw_total` 保留原始量纲以便复核。

## 结果字段

返回结果的核心字段（`EvaluationResult.to_dict()`）：

| 字段                                        | 含义                                                                                       |
| ------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `score`                                     | 最终百分制分数                                                                             |
| `comment`                                   | 内容评价文本                                                                               |
| `statistics`                                | 篇幅、章节数等统计                                                                         |
| `metadata.score_detail.criteria`            | 评分明细列表：稳定 `key`、`name`、`score`、`max_score`、`evidence`、`deductions`、`suggestions`、`evaluation` |
| `metadata.score_detail.raw_score/raw_total` | 原始分与满分                                                                               |
| `metadata.score_detail.rubric_source`       | 使用的 rubric 文件名                                                                       |
| `metadata.score_source`                     | `llm` / `mixed` / `local`，聚合来源，**不能单独判断是否降级**                              |
| `metadata.comment_source`                   | `llm` / `fallback`                                                                         |
| `metadata.evaluation_roles`                 | 各环节执行方：`format_detection` / `format_evaluation` / `writing_detection` / `writing_evaluation` / `logic_detection` / `logic_deep_review` / `content_evaluation` / `llm_input` |
| `metadata.deep_review.source`               | 深度复核来源：`skipped` / `llm` 等                                                         |
| `metadata.deep_review.added_count`          | 实际追加的逻辑/语气问题数，未启用时为 `skipped`                                             |
| `metadata.model`                            | `engine` / `provider` / `model` / `available` / `availability` 等，不含密钥                |
| `metadata.rubric.total_score`               | rubric 满分                                                                                |
| `metadata.format_requirements.item_count`   | 格式要求条数                                                                               |

### 判断 LLM 是否真正生效

`score_source` 显示为 `mixed` **不代表**评分项真的走了 LLM —— 引擎不可用、窗口过小、输出预算不足时，系统会静默降级为本地规则，报告仍然完整、分数也看不出异常。

可靠的判据是逐项检查 `metadata.score_detail.criteria[*].evaluation`：

| 取值                  | 含义                                         |
| --------------------- | -------------------------------------------- |
| `llm`                 | 该项由 LLM 评分，模型确实生效                |
| `llm_fallback_local`  | **降级**：该项 LLM 失败，回退到本地规则       |
| `local_program`       | 该项本就由本地程序生成（格式项属于此类）     |
| `local`               | 本地规则评分                                 |

内容项若出现 `llm_fallback_local`，先按[故障排查](troubleshooting.md)检查上下文窗口与输出预算；格式项出现 `local_program` 是预期行为，不是降级。

## 逻辑审查与深度复核

- **本地逻辑审查**：确定性检测跨章节证据链与数据一致性（如「结论」章节无实验/测试/结果章节支撑、同一指标在不同章节数值冲突），以「逻辑问题」类别呈现在问题清单中供人工复核，**不参与自动扣分**。触发条件见 `config/settings.toml` 的 `logic_review` 分组。
- **本地语气检测**：口语化词典（我觉得 / 其实 / 然后 / 挺 / 特别等）带上下文消歧规则，抑制「其实质 / 其实际」「特别是」「然后进行」等正式搭配的误报。
- **深度复核（可选）**：配置可用引擎后对逻辑与语气做一次有界 LLM 复核（跨章节证据链、数据矛盾、词典无法判定的措辞），结构化输出并只追加与本地结果不重复的条目。引擎不可用、调用失败或解析失败时静默降级为纯本地检测，行为与不启用时完全一致；此时 `metadata.deep_review.source` 为 `skipped`。

## 评价标准

- `thesis_tech`（默认，理工科）：
  - 内容：`config/score_thesis_tech.json`（6 项）
  - 格式：`config/score_thesis_tech_f.json`（计入总分，满分 15）

评分规则以稳定 `key` 关联代码，中文名称仅用于展示；修改中文标签不会破坏评分分发，修改 `key` 则需要同步代码与注册表。
