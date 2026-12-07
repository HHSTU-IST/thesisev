# Thesisev

轻量论文评审工具：解析 `md` / `docx` 论文，输出结构统计、格式问题、内容评价与百分制分数。提供 CLI、HTTP API 和内置 Web UI 三种入口。

**默认本地推理**（Ollama）：论文不出本机，模型权重钉死，同一篇稿件的分数长期可比；`--engine remote` 切到 DeepSeek。格式检测与格式评分始终由本地程序完成，LLM 只负责内容评价与内容项评分。

---

## 快速开始

### 1. 安装

```bash
uv sync
```

要求 Python ≥ 3.14，依赖由 `uv.lock` 锁定。

### 2. 准备本地推理服务（只需一次）

```bash
ollama pull qwen3:8b
OLLAMA_CONTEXT_LENGTH=16384 ollama serve   # 另开一个终端保持运行
```

> **两个必须注意的点**：① 上下文窗口要在**服务端**设为 16384 —— Ollama 的 `/v1` 路由会丢弃请求体里的 `num_ctx`，4096 窗口下 6 项评分会全部静默降级为本地规则；② 若托盘里的 Ollama 桌面应用已占用 11434 端口，先从托盘退出它，否则 `ollama serve` 端口冲突，旧服务仍在响应但窗口设置不生效。完整机制见[本地引擎运行前置](docs/configuration.md#本地引擎运行前置)。

### 3. 评审一篇论文

```bash
uv run thesisev examples/sample_thesis.md          # 文本报告
uv run thesisev examples/sample_thesis.md --json   # 结构化输出
```

### 4. 启动 Web UI

```bash
./scripts/start_api.sh
```

浏览器打开 `http://127.0.0.1:8000`。

想用远程引擎：先 `export DEEPSEEK_API_KEY=...`，再加 `--engine remote`。密钥配置与安全红线见[远程引擎与密钥](docs/configuration.md#远程引擎与密钥)。

---

## 三种用法

### CLI

```bash
uv run thesisev <论文.md|论文.docx> [选项]
```

| 选项          | 默认值         | 说明                                                                                            |
| ------------- | -------------- | ----------------------------------------------------------------------------------------------- |
| `--output`    | `report`       | `report` 输出评审报告；`structure` 只输出解析后的文档结构                                      |
| `--json`      | 否             | 输出机器可读 JSON，替代人类可读文本                                                             |
| `--engine`    | `local`        | `local` 走本机 Ollama；`remote` 走 DeepSeek API                                                 |
| `--provider`  | 跟随引擎       | 显式指定模型提供方，优先级高于 `--engine`（引擎由提供方推导）                                  |
| `--model`     | 跟随提供方     | `local` 默认 `qwen3:8b`，`remote` 默认 `deepseek-flash`                                         |
| `--temperature` | `0.2`        | 内容评价的采样温度                                                                              |
| `--max-tokens` | 跟随提供方     | 输出上限：`local` 1024，`remote` 2048                                                           |
| `--preset`    | `thesis_tech`  | 内置评分预设，当前仅 `thesis_tech`                                                              |

仅接受 `md` / `docx` 输入。`--engine local` 会在评审前探测本机服务：服务未启动或模型未拉取时直接走本地规则，并在 stderr 说明原因，不会白等退避重试。全部选项与行为见 [CLI 参考](docs/usage.md#cli)。

### HTTP API

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/history
```

| 端点                        | 用途                                     |
| --------------------------- | ---------------------------------------- |
| `POST /evaluate`            | 同步评审                                 |
| `POST /structure`           | 只解析结构                               |
| `POST /evaluate/upload`     | 上传文件异步评审，立即返回 `job_id`      |
| `GET /evaluate/jobs/{id}`   | 轮询任务状态，`done` 时取回结果          |

异步任务在后台有界线程池执行，避免并发请求阻塞事件循环；队列有背压、超时与淘汰策略。详见 [API 与异步任务](docs/api.md)。

### Web UI

浏览器访问 `http://127.0.0.1:8000`，上传论文、选择内置评分预设即可。评分标准与格式要求随预设自动加载，无需上传。UI 展示上传文档、问题项和 LLM 评价时使用 `textContent` / DOM 节点构造，不把论文内容当 HTML 解析。

---

## 读懂评审结果

**先看 LLM 是否真的生效**：`score_source` 这类聚合字段不足以判断 —— 引擎不可用、窗口过小、输出预算不足时，系统会静默降级为本地规则，报告看起来仍然完整，分数也看不出异常。可靠判据是：

> `metadata.score_detail.criteria[*].evaluation` 中每一内容项是否为 `llm`。
> `llm_fallback_local` 表示该项降级，`local_program` 表示该项本就由本地程序生成（格式项属于此类）。

关键字段：

| 字段                                    | 含义                                                                 |
| --------------------------------------- | -------------------------------------------------------------------- |
| `score`                                 | 最终百分制分数                                                       |
| `metadata.score_detail.criteria`        | 各项评分明细：稳定 `key`、分数、证据、扣分、建议与 `evaluation` 来源   |
| `metadata.score_source`                 | 聚合的评分来源（`llm` / `mixed` / `local`），**不能单独判断降级**      |
| `metadata.comment_source`               | 内容评价来源（`llm` / `fallback`）                                    |
| `metadata.evaluation_roles`             | 格式检测、格式评价、内容评价、逻辑深度复核分别由谁完成               |
| `metadata.deep_review.added_count`      | 深度复核实际追加的问题数，未启用时为 `skipped`                       |
| `metadata.model`                        | 引擎、提供方、模型、可用性与不可用原因，不含密钥                     |

分数换算：`raw_score = Σ criteria.score`，`raw_total = Σ criteria.max_score`（含格式项，默认 75），`score = round(raw_score / raw_total × 100)`。评分项、rubric `key` 与格式扣分规则见[评分体系](docs/scoring.md)。

---

## 配置速查

| 想改什么             | 位置                                        |
| -------------------- | ------------------------------------------- |
| 模型提供方、端点、密钥 | `config/provider_env.toml`，或用 `--provider` / `--model` 覆盖 |
| 引擎切换             | `--engine`，或 API / UI 的 `engine` 字段    |
| 数值调优（并发、上限、超时、阈值） | `config/settings.toml`，逐项含义见[配置项参考](docs/configuration.md#配置项参考) |
| 评分标准与格式要求   | `config/score_thesis_tech*.json`            |

新增或调整评分预设、词表等高级主题见[配置与引擎](docs/configuration.md)。

---

## 常见问题

| 现象                                   | 排查                                                                                              |
| -------------------------------------- | ------------------------------------------------------------------------------------------------- |
| 报告完整但分数看着像模板               | 检查 `criteria[*].evaluation` 是否有 `llm_fallback_local`，见[静默降级排查](docs/troubleshooting.md) |
| 本地 6 项评分全部降级                  | 多半是 Ollama 窗口仍为 4096；服务端设 `OLLAMA_CONTEXT_LENGTH=16384` 后重启                         |
| `ollama serve` 启动失败                | 托盘的桌面应用占用了 11434，先退出它                                                              |
| 远程通路无声降级                       | `DEEPSEEK_API_KEY` 未生效，或误把密钥写进了 `api_key_env`（那里只能放变量名）                     |
| JSON 解析失败、内容项降级              | `--max-tokens` 过小导致 `finish_reason=length`，默认 2048 不要随意调小                            |

完整故障树见 [troubleshooting](docs/troubleshooting.md)。

---

## 目录结构

| 目录         | 内容                                                      |
| ------------ | --------------------------------------------------------- |
| `thesisev/`  | 核心 Python 包：解析、分析、评分、评价、CLI、API          |
| `config/`    | 评分标准、格式要求、文本词典、模型配置、数值调优项        |
| `templates/`、`static/` | Web UI 的 HTML 模板与前端资源                  |
| `examples/`  | 可直接运行的样例论文 `sample_thesis.md`                  |
| `tests/`     | 回归测试，已纳入版本库                                    |
| `scripts/`   | 服务启动与一键质量检查脚本                                |
| `data/`      | 运行时数据（历史记录与临时上传），不入库                  |
| `docs/`      | 本项目的详细说明文档                                      |

---

## 开发

```bash
uv sync --group dev        # 安装 ruff / ty / pytest
uv run ruff check thesisev tests
uv run ruff format thesisev tests
uv run ty check
uv run pytest tests -q
# 或一键执行：
./scripts/check_all.sh
```

`tests/` 已入库，正常 clone 后即可运行；`check_all.sh` 对缺失 `tests/` 的检出做了降级探测，会跳过测试步骤并打印提示，其余检查照常执行。

---

## 文档索引

- [使用方式](docs/usage.md) —— CLI 全部选项、Web UI、评分预设
- [配置与引擎](docs/configuration.md) —— 双档引擎、模型与密钥、上下文窗口、配置项参考
- [评分体系](docs/scoring.md) —— 评分链路、rubric `key`、总分公式、结果字段
- [API 与异步任务](docs/api.md) —— 端点、任务队列、背压与超时、安全设计
- [架构](docs/architecture.md) —— 模块职责、运行流程、设计理念
- [故障排查](docs/troubleshooting.md) —— 静默降级三大成因与判定方法
