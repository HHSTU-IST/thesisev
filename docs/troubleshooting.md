# 故障排查

## 静默降级：报告完整，但 LLM 没生效

本项目历史上出现过三次重大缺陷，症状完全相同：`score_source` 仍显示 `mixed`、报告完整、分数看不出异常，但实际走的是本地规则。三种成因分别是**弱模型照抄 prompt 骨架字面量**、**上下文窗口过小**、**输出预算过小**。

### 唯一的可靠判据

不要看 `score_source`，看 `metadata.score_detail.criteria[*].evaluation`：

| 取值                 | 含义                                         |
| -------------------- | -------------------------------------------- |
| `llm`                | 该项由 LLM 评分，模型确实生效                |
| `llm_fallback_local` | **降级**：LLM 失败，该项回退到本地规则       |
| `local_program`      | 本就由本地程序生成（格式项的预期值，非降级） |
| `local`              | 本地规则评分                                 |

内容项若全部或部分为 `llm_fallback_local` / `local`，按下列顺序排查。

### 成因一：上下文窗口过小（本地引擎）

**症状**：6 项评分全部降级；CLI stderr 可能出现窗口提示；`metadata.model.availability` 正常、`available` 为 true，容易误判为模型可用即生效。

**机制**：Ollama 的 `/v1/chat/completions` 是原生处理器外套翻译中间件，请求体里的 `num_ctx`（顶层或 `options` 内）在解码阶段即被丢弃，返回 200 但不生效。本机显存档位（< 24 GiB）默认窗口仅 4096 token；prompt 超限时 Ollama 从**开头**截断，最先丢掉的正是系统提示与 JSON 输出骨架，模型随后返回非 JSON 内容，解析失败后静默降级。

**实测对照**（21,720 字符论文）：4096 → 0/6 项走 LLM；16384 与 24576 → 6/6，结果一致。

**处理**：

```bash
# 先从托盘退出 Ollama 桌面应用（ollama app.exe），否则 11434 端口冲突
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

或把窗口烘进模型：`ollama create qwen3-8b-16k` + Modelfile 写 `PARAMETER num_ctx 16384`，再以 `--model qwen3-8b-16k` 调用。详见[本地引擎运行前置](configuration.md#本地引擎运行前置)。

### 成因二：输出预算过小（远程引擎为主）

**症状**：报告完整但内容项降级；日志出现 `finish_reason=length` WARNING。

**机制**：上限过小时提供方以 `finish_reason=length` 中途停住，JSON 在字符串中间断开，解析抛错后调用方降级为本地规则。评分项要输出 `evidence` / `deductions` / `suggestions` 三条中文列表，深度复核要输出最多 6 条 findings，实测 20 分制评分项已超 400 token。

**处理**：保持默认 `remote` 2048 / `local` 1024，不要为省 token 调小。`invoke_chat_model_with_retry` 把 `finish_reason=length` 提升为告警但不重试 —— 问题在预算不在传输，重试无益。

### 成因三：弱模型照抄 prompt 骨架

**症状**：`evaluation` 为 `llm`，但评价文本照搬 prompt 里的字段名或示例措辞，内容空泛。

**处理**：换用能力更强的模型（如 `--model qwen3:14b` 或 `deepseek-v4-pro`），或核对模型别名是否被静默改指。远程引擎的别名可被提供方静默改指，这是本地引擎分数可复现性更好的原因之一。

## 本地引擎连不上

| 检查项         | 说明                                                                                                                      |
| -------------- | ------------------------------------------------------------------------------------------------------------------------- |
| 服务是否启动   | 评审前探测 `/v1/models`；未启动时 `metadata.model.availability` 为 `runtime_unreachable`、`available` 为 `false`，直接降级本地规则 |
| 模型是否拉取   | `ollama pull qwen3:8b`；未拉取同样记为不可用                                                                               |
| 端口是否被占用 | 托盘 `ollama app.exe` 占用 11434 会导致 `ollama serve` 启动失败，而旧服务仍在响应，窗口设置看似无效；先从托盘退出          |
| thinking 未关  | Qwen3 默认开启 thinking，推理内容会吃光 token 预算并返回空 `content`；项目通过 `reasoning_effort: "none"` 显式关闭          |

## 远程引擎无声降级

| 检查项             | 说明                                                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| 密钥是否设置       | `DEEPSEEK_API_KEY` 环境变量是唯一推荐方式；`credential_source` / `availability` 可在 `metadata.model` 中查看              |
| `api_key_env` 误填 | 该字段只能放**变量名**，放 `sk-…` 字面值不会报错，只会解析成 `None` → `is_available()` 为假 → 静默降级                     |
| 历史遗留密钥       | `config/provider_env.toml` 受版本控制且仓库公开，`api_key` 字面值字段一旦填入即进入历史，需立即吊销并改写历史             |
| 模型 ID 是否过期   | 现行 ID 为 `deepseek-flash` / `deepseek-v4-pro`，旧别名 `deepseek-chat` / `deepseek-reasoner` 已于 2026-07-24 停用         |
| thinking 未关      | DeepSeek 默认 thinking，项目在请求中显式关闭（`thinking.type = disabled`）以保证严格 JSON                                 |

## 异步任务问题

| 现象                       | 原因与处理                                                                                            |
| -------------------------- | ----------------------------------------------------------------------------------------------------- |
| `POST /evaluate/upload` 返回 429 | 在途任务数已达 `api.max_jobs`（默认 20），属背压保护；稍后重试                                    |
| `job_id` 轮询不到          | 任务记录仅存进程内存，服务重启后丢失在途任务；重新提交                                              |
| 任务状态变 `error`         | 超过 `api.job_timeout_seconds`（默认 300 秒）被置为 "timed out"；迟到的 worker 结果会被丢弃          |
| 重启后 `uploads/` 有孤儿文件 | 进程崩溃时 `finally` 里的上传清理来不及执行；手动清理即可                                         |

详见[API 与异步任务](api.md#异步评审)。

## 分数异常但各项都是 `llm`

若 `criteria[*].evaluation` 全为 `llm` 但分数仍不符合预期：

1. 核对 `metadata.score_detail.criteria` 的 `evidence` / `deductions` / `suggestions`，确认扣分依据是否合理。
2. 检查 `metadata.score_detail.rubric_source` 与 `rubric.total_score` 是否为预期预设（默认 75 满分）。
3. 中文名称仅用于展示，评分分发依赖稳定 `key`；若改过 rubric 的 `key`，需同步 `rubric_utils.py` 的注册表与 `scoring.py` 的分发逻辑。
4. 格式项 `local_program` 按全局合规率扣分，与内容项独立；`writing_quality` 只根据本地识别的书面表达问题扣分，不重复扣格式问题。
