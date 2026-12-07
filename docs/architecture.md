# 架构

## 设计理念

- 格式检测与格式评价由本地程序完成（按规则合规率扣分，非单段抽样）。
- 内容评分项默认由大模型打分，模型不可用时回退到本地规则。
- 内容评价由大模型生成，模型不可用时使用本地模板。
- 推理引擎分本地与远程两档，默认本地：论文不出本机，且评分模型钉在固定权重版本上，同一篇稿件的分数长期可比。
- 评分标准与格式要求均来自程序内置 `json` 文件，评分项以稳定 `key` 关联代码，不依赖中文标签。
- 分析词表（技术栈别名、通用术语、短语与动作词）内联在 `thesisev/terms.py`，属于算法启发式而非评分规则，不占用配置文件。

## 工程结构

```mermaid
flowchart LR
    U["用户层<br/>浏览器 UI / CLI"]
    A["应用层<br/>FastAPI 路由与任务编排"]
    C["核心能力层<br/>论文解析 / 本地格式检测 / 本地评分 / 内容评价"]
    M["模型层<br/>LangChain 多模型接入<br/>默认本地 Ollama，可切远程 DeepSeek"]
    CFG["配置层<br/>规则库 / 模型配置"]
    D["数据层<br/>历史记录 / 临时上传文件"]

    U --> A
    A --> C
    C --> M
    C --> CFG
    C --> D
    A --> D
```

## 运行流程

```mermaid
sequenceDiagram
    participant User as 用户
    participant UI as 前端界面
    participant API as FastAPI 服务
    participant Core as 评审引擎
    participant LLM as 大模型
    participant Config as 本地配置
    participant Data as 本地数据

    User->>UI: 上传论文并选择内置评分预设
    UI->>API: 发起评审请求
    API->>Data: 保存当前上传文件与历史状态
    API->>Core: 执行解析、统计、本地格式检测与评分
    Core->>LLM: 生成论文内容评价
    Core->>Config: 读取规则与模型配置
    API->>Data: 保存历史记录
    API-->>UI: 返回结构化评审结果
    UI-->>User: 展示内容评价、格式检测、评分标准、格式要求
```

## 模块职责

| 模块                | 职责                                                                                                                                              |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `analyzers.py`      | 提取结构、关键词、主题相关度、技术栈、口语化与写作问题等信号                                                                                        |
| `parser.py`         | `md` / `docx` 解析、章节树构建、DOCX 快照（页面设置、表格、run 属性）与资源上限防护                                                                |
| `scoring.py`        | 评分编排、LLM 调用、rubric `key` 分发、格式项追加、结果汇总与本地可评分性自检                                                                      |
| `scoring_content.py`| 六项内容评分的本地规则                                                                                                                                |
| `scoring_format.py` | 格式规范读取、DOCX 全局合规率判定与格式扣分                                                                                                          |
| `rubric_utils.py`   | rubric 解析、稳定 `key` 推断/合并、分数钳制；集中维护内置预设注册表 `PRESET_CONFIGS`（`service` / `scoring` / `api` 共用）                          |
| `commentary.py`     | 论文内容评价生成与本地模板回退                                                                                                                        |
| `logic_review.py`   | 确定性逻辑审查：跨章节证据链与数据一致性检测                                                                                                          |
| `deep_review.py`    | 有界 LLM 深度复核（逻辑 / 语气），失败静默降级                                                                                                        |
| `llm.py`            | 模型提供方注册表、引擎推导、运行时探测、LangChain 调用与重试、降级判定                                                                                |
| `terms.py`          | 内联分析词表（技术栈别名、通用术语、短语与动作词）                                                                                                    |
| `settings.py`       | 数值调优项的单一真源 `DEFAULTS`，从 `config/settings.toml` 覆盖并校验                                                                             |
| `resources.py`      | 内置规则文件的定位与读取                                                                                                                              |
| `paths.py`          | 数据目录与文件路径解析                                                                                                                                |
| `service.py`        | 面向 CLI / API 的统一评审编排入口，组装 `EvaluationResult` 与元数据                                                                                |
| `api.py`            | FastAPI 路由、异步任务队列与 Web UI 渲染                                                                                                             |
| `cli.py`            | 命令行入口与人类可读输出                                                                                                                              |

## 版本控制相关约定

- `.gitignore` 为白名单式：`*` → `!*.*` → `!*/`，即无扩展名的文件默认不入库、带点号的会被重新纳管。临时或含密文件不要使用 `xxx.bak-时间戳` 这类带点号的名字。
- `tests/` 已纳入版本库（18 个测试文件），`check_all.sh` 对缺失目录做降级探测。
- `ty` 默认尊重 `.gitignore`；`pyproject.toml` 已设 `respect-ignore-files = false`，让 `[tool.ty.src] include` 中的 `tests` 真正被检查。
- `config/provider_env.toml` 受版本控制跟踪且仓库公开，任何密钥字面值都不得写入；详见[远程引擎与密钥](configuration.md#远程引擎与密钥)。

## 输出预算

输出预算不足是静默降级的常见成因：提供方以 `finish_reason=length` 中途停住，JSON 在字符串中间断开，解析抛错后调用方降级为本地规则，报告看起来仍然完整。`invoke_chat_model_with_retry` 会把 `finish_reason=length` 记为 WARNING 但**不重试**（问题在预算不在传输）。默认 `local` 1024 / `remote` 2048 token，调整前先测量实际消耗，详见[配置与引擎](configuration.md#远程引擎与密钥)与[故障排查](troubleshooting.md)。
