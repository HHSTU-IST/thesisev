# 使用方式

## CLI

入口：`uv run thesisev <论文.md|论文.docx> [选项]`。仅接受 `md` / `docx` 文件输入，其他后缀会在解析前被拒绝并给出提示。

### 全部选项

| 选项              | 默认值         | 说明                                                                                            |
| ----------------- | -------------- | ----------------------------------------------------------------------------------------------- |
| `path`（位置参数）| 无             | 待评审论文路径，必填                                                                            |
| `--output`        | `report`       | `report` 输出评审报告；`structure` 只输出解析后的文档结构                                      |
| `--json`          | 否             | 输出机器可读 JSON，替代人类可读文本                                                             |
| `--engine`        | `local`        | `local` 走本机 Ollama，论文不出本机；`remote` 走 DeepSeek API                                   |
| `--provider`      | 跟随引擎       | 显式指定模型提供方，优先级高于 `--engine`（引擎由提供方推导）                                  |
| `--model`         | 跟随提供方     | `local` 默认 `qwen3:8b`，`remote` 默认 `deepseek-flash`                                         |
| `--temperature`   | `0.2`          | 内容评价的采样温度                                                                              |
| `--max-tokens`    | 跟随提供方     | 输出上限：`local` 1024，`remote` 2048                                                           |
| `--preset`        | `thesis_tech`  | 内置评分预设，当前仅 `thesis_tech`                                                              |

### 常用命令

```bash
# 评审（默认本地引擎）
uv run thesisev examples/sample_thesis.md

# 结构化输出，便于脚本消费
uv run thesisev examples/sample_thesis.md --json

# 只看解析结构，不评分
uv run thesisev examples/sample_thesis.md --output structure

# 指定评分预设并输出 JSON
uv run thesisev examples/sample_thesis.md --preset thesis_tech --json

# 远程引擎，显式模型
uv run thesisev examples/sample_thesis.md --engine remote --model deepseek-v4-pro

# 本地引擎，换更大模型
uv run thesisev examples/sample_thesis.md --provider ollama --model qwen3:14b
```

`--engine local` 会在评审前探测本机推理服务：服务未启动或所选模型未拉取时，直接走本地规则并在 stderr 给出原因，不会为每次调用白等退避重试。若上下文窗口不足，文本输出会经 stderr 给出提示。

### 文本输出示例

```text
Title: 基于边缘计算的目标检测系统设计与实现
Type: md
Engine: 本地 (ollama/qwen3:8b) available=True (credential_not_required)
Score Source: llm
Comment Source: llm

Statistics:
- 篇幅: 213
- 章节数: 3

Score: 74
Content Evaluation:
论文围绕边缘计算、目标检测等内容展开，章节安排较为均衡……
```

`Score Source` / `Comment Source` 是聚合字段，判断是否真正走 LLM 请以 JSON 中 `criteria[*].evaluation` 为准，见[评分体系](scoring.md#结果字段)。

## Web UI

```bash
./scripts/start_api.sh
# 浏览器打开 http://127.0.0.1:8000
```

`start_api.sh` 支持 `HOST` / `PORT` 环境变量覆盖，默认 `127.0.0.1:8000`：

```bash
HOST=127.0.0.1 PORT=8080 ./scripts/start_api.sh
```

上传论文、选择内置评分预设即可评审。评分标准与格式要求随预设自动加载，无需上传规则文件。一次评审必须显式上传论文文件，系统不会复用、展示或缓存全局「最近上传」内容。

前端展示上传文档、问题项与 LLM 评价时使用 `textContent` / DOM 节点构造，`innerHTML` 仅用于清空容器，不把论文内容当 HTML 解析。

## 评分预设

预设由程序内置，当前 UI 与 CLI 均只提供 `thesis_tech`（理工科）。选中后自动加载：

- 内容评分：`config/score_thesis_tech.json`（6 项）
- 格式要求：`config/score_thesis_tech_f.json`（计入总分，满分 15）

规则以稳定 `key` 关联代码，不依赖中文标签。新增预设涉及 `PRESET_CONFIGS` 注册表与对应规则文件，见[配置与引擎](configuration.md#评分预设与规则文件)。

## 样例论文

`examples/sample_thesis.md` 是一篇可直接运行的样例（基于边缘计算的目标检测系统设计与实现），包含中英文摘要、绪论、需求分析、详细设计、实验分析与总结等完整章节，用于快速验证安装与评审链路。
