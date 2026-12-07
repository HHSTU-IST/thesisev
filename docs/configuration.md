# 配置与引擎

本文说明模型提供方、双档引擎、密钥与全部可调数值项。`README.md` 只给速查，具体机制在这里。

## 双档引擎

引擎由模型提供方推导（见 `thesisev/llm.py` 的 `ENGINE_PROVIDERS`），两档共用同一条 LangChain 调用路径，切换只改变端点与请求体，不新增依赖。

|               | `local`（默认）             | `remote`                      |
| ------------- | --------------------------- | ----------------------------- |
| 提供方 / 模型 | `ollama` / `qwen3:8b`       | `deepseek` / `deepseek-flash` |
| 凭据          | 不需要                      | `DEEPSEEK_API_KEY`            |
| 端点          | `http://127.0.0.1:11434/v1` | `https://api.deepseek.com`    |
| 论文去向      | 不出本机                    | 上传至第三方                  |
| 输出上限      | 1024 token                  | 2048 token                    |
| 分数可复现性  | 权重版本固定，长期可比      | 模型别名可被静默改指          |

切换方式：CLI 用 `--engine remote`，API / Web UI 用 `engine` 字段，表单默认选中 `local`。`--provider` 显式指定提供方时优先级高于 `--engine`（引擎由提供方反推，故 `--provider deepseek` 与 `--engine remote` 等价）；`--model` 可再覆盖模型名。

除两档引擎的默认提供方外，`config/provider_env.toml` 还声明了 `openai` / `anthropic` 两个提供方，可用 `--provider openai --model <name>` 显式调用；它们没有内建引擎归属，需自行提供对应环境变量。

## 本地引擎运行前置

- 需先启动 Ollama 并拉取所选模型。评审前会探测 `/v1/models`：服务未启动或模型未拉取时，`metadata.model.availability` 记为 `runtime_unreachable`、`available` 为 `false`，整条链路立即降级为本地规则，不消耗退避重试。
- **上下文窗口必须在服务端设置，且要设到 16384**。实测机制：Ollama 的 `/v1/chat/completions` 是原生处理器外套一层翻译中间件，请求体里的 `num_ctx`（无论放在顶层还是 `options` 内）在解码阶段即被丢弃，返回 200 但不生效；本机显存档位（< 24 GiB）对应默认窗口仅 **4096 token**，且 prompt 超限时 Ollama 从**开头**截断 —— 最先丢掉的正是系统提示与 JSON 输出骨架，模型随后只能返回非 JSON 内容。按 `content_context` 上限（13,200 字符）构造的真实规模论文实测 prompt 为 **7,467 token**，加 1024 输出共需 **8,491**。
  - 设置方式一（推荐）：以 `OLLAMA_CONTEXT_LENGTH=16384` 启动服务。该变量对服务端生效，实测窗口升至 16384、模型占用 7.00 GiB 全部驻留显存。
  - 设置方式二：把窗口烘进模型本身（`ollama create qwen3-8b-16k` + Modelfile 写入 `PARAMETER num_ctx 16384`），再以 `--model qwen3-8b-16k` 调用。这是唯一能透过该路由生效的按模型设置。
  - 实测对照（同一份 21,720 字符论文）：默认 4096 → **0/6** 评分项走 LLM，6 项全部降级为本地规则；16384 与 24576 → **6/6**，均零告警、结果一致，故取显存余量更大的 16384。
- **端口冲突**：若系统托盘的 Ollama 桌面应用（`ollama app.exe`）已在运行，它已占用 11434 端口，`ollama serve` 会因端口冲突启动失败，而旧的默认窗口服务仍在响应，导致上下文窗口看似设置无效。请先从托盘退出桌面应用。
- Qwen3 在 Ollama 中默认开启 thinking，本项目通过 `reasoning_effort = none` 显式关闭，否则推理内容会吃光 token 预算并返回空 `content`。

## 远程引擎与密钥

- DeepSeek 现行模型 ID 为 `deepseek-flash` 与 `deepseek-v4-pro`，旧的 `deepseek-chat` / `deepseek-reasoner` 别名已于 2026-07-24 停用。
- 配置 API Key：**只走环境变量 `DEEPSEEK_API_KEY`**。`config/provider_env.toml` 受版本库跟踪、仓库为公开仓库，其中的 `api_key` 字面值字段只用于本地临时调试，一旦填入即进入 git 历史（`sk-` 开头字符串会被 GitHub 密钥扫描捕获），绝不提交。
- `api_key_env` / `base_url_env` 字段**只放环境变量名，不能放密钥本身**：把 `sk-…` 填进 `api_key_env` 不会报错，只会解析成 `None` → `is_available()` 为假 → 远程通路静默降级。
- 输出上限必须容纳最长的 JSON：评分项要输出 `evidence` / `deductions` / `suggestions` 三条中文列表，深度复核要输出最多 6 条 findings，实测 20 分制评分项已超 400 token。上限过小不会报错 —— 提供方以 `finish_reason=length` 中途停住，JSON 在字符串中间断开，解析抛错后调用方静默降级为本地规则，报告看起来仍然完整。默认值因此定在 2048，并在 `invoke_chat_model_with_retry` 中把 `finish_reason=length` 提升为告警日志（但不重试，问题在预算不在传输）。
- DeepSeek 默认开启 thinking，本项目在请求中显式关闭（`thinking.type = disabled`），以保证评分项返回严格 JSON。

## 评分预设与规则文件

评分标准与格式要求均从程序内置 `json` 文件读取，UI / CLI 提供预设下拉菜单，选择后自动加载对应规则。

| 预设           | 内容评分规则                      | 格式要求                            |
| -------------- | --------------------------------- | ----------------------------------- |
| `thesis_tech`  | `config/score_thesis_tech.json`   | `config/score_thesis_tech_f.json`   |

当前仅提供 `thesis_tech` 一个预设（理工科）。规则通过稳定 `key` 关联代码，不依赖中文标签；格式规则在 `check` 中声明 `type`、`expected` 与必要参数，便于本地解析与人工复核。rubric 解析、`key` 推断/合并、分数钳制与预设注册表 `PRESET_CONFIGS` 集中在 `thesisev/rubric_utils.py`，由 `service` / `scoring` / `api` 共用，避免文件名与特判在各层重复。

分析词表（技术栈别名、通用术语、短语与动作词）内联在 `thesisev/terms.py`，属于算法启发式而非评分规则，不占用配置文件。

## 配置项参考

数值调优集中在 `config/settings.toml`，每个值都镜像 `thesisev/settings.py` 的 `DEFAULTS`。删除某个键（或整个文件）会让该项回退默认值并打印告警；只有纯数值调优项属于这里，正则、标签、类别名与派生路径留在代码中。

| 分组              | 键                             | 默认值     | 作用                                                  |
| ----------------- | ------------------------------ | ---------- | ----------------------------------------------------- |
| `api`             | `max_history_items`            | 20         | 历史记录保留条数                                      |
|                   | `max_upload_bytes`             | 20971520   | 单次上传上限（20 MiB）                                |
|                   | `upload_read_chunk_bytes`      | 1048576    | 上传分块读取大小                                      |
|                   | `evaluate_max_workers`         | 2          | 后台评审线程池大小                                    |
|                   | `max_jobs`                     | 20         | 异步任务注册表上限                                    |
|                   | `job_timeout_seconds`          | 300        | 单个作业墙钟超时                                      |
| `llm`             | `fallback_max_tokens`          | 400        | 未提供显式预算时的兜底输出上限                        |
|                   | `min_recommended_local_context`| 16384      | 本地上下文窗口建议下限                                |
| `deep_review`     | `default_max_findings`         | 6          | 深度复核最多追加的问题数                              |
|                   | `section_excerpt_limit`        | 320        | 深度复核 prompt 中每章节摘录长度                      |
|                   | `max_sections_in_prompt`       | 30         | 深度复核 prompt 最多包含的章节数                      |
| `scoring`         | `max_context_sections`         | 20         | 评分 prompt 最多包含的章节数                          |
|                   | `section_excerpt_limit`        | 600        | 评分 prompt 中每章节摘录长度                          |
|                   | `abstract_excerpt_limit`       | 1200       | 摘要摘录长度                                          |
| `scoring_format`  | `max_format_deduction_ratio`   | 0.8        | 格式项最多扣分项内占比                                |
|                   | `max_rule_penalty`             | 3.0        | 单条格式规则最大扣分                                  |
|                   | `docx_paragraph_compliance_ratio` | 0.95    | DOCX 段落合规率判定阈值                               |
| `parser`          | `max_archive_bytes`            | 26214400   | 压缩包大小上限（25 MiB）                              |
|                   | `max_member_count`             | 512        | 压缩包内成员数上限                                    |
|                   | `max_total_uncompressed_bytes` | 83886080   | 解压后总字节上限（80 MiB）                            |
|                   | `max_member_bytes`             | 31457280   | 单成员字节上限（30 MiB）                              |
|                   | `max_compression_ratio`        | 100        | 压缩比上限                                            |
|                   | `max_text_paragraphs`          | 5000       | 解析文本段落数上限                                    |
|                   | `max_snapshot_paragraphs`      | 5000       | DOCX 快照段落数上限                                   |
|                   | `max_snapshot_tables`          | 500        | DOCX 快照表格数上限                                   |
|                   | `max_snapshot_sections`        | 200        | DOCX 快照节数上限                                     |
|                   | `max_runs_per_paragraph`       | 500        | 单段落 run 数上限                                     |
| `logic_review`    | `min_sections_for_logic`       | 3          | 触发逻辑审查的最少章节数                              |
|                   | `min_claims_for_consistency`   | 4          | 触发数据一致性检测的最少论断数                        |
|                   | `max_consistency_issues`       | 8          | 一致性问题最多输出条数                                |

> 修改数值后无需改代码；但不要下调 `min_recommended_local_context` 或输出预算来「省资源」，二者过小都会触发静默降级，详见[故障排查](troubleshooting.md)。
