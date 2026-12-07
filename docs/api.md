# API 与异步任务

## 启动

```bash
./scripts/start_api.sh
# 默认 http://127.0.0.1:8000，文档 http://127.0.0.1:8000/docs
```

`HOST` / `PORT` 环境变量可覆盖监听地址。

## 端点

| 方法   | 路径                      | 用途                                               |
| ------ | ------------------------- | -------------------------------------------------- |
| `GET`  | `/`                       | Web UI 页面                                        |
| `GET`  | `/health`                 | 健康检查                                           |
| `GET`  | `/history`                | 最近评审记录                                       |
| `POST` | `/evaluate`               | 同步评审已上传内容                                 |
| `POST` | `/structure`              | 只解析结构，不评分                                 |
| `POST` | `/evaluate/upload`        | 上传文件异步评审，立即返回 `job_id`                |
| `GET`  | `/evaluate/jobs/{job_id}` | 轮询任务状态，`done` 时携带完整结果               |

所有评审端点均通过 `engine` / `preset` 等表单字段选择引擎与评分预设；引擎默认 `local`，预设默认 `thesis_tech`。每次评审必须显式上传论文文件，系统不会复用、展示或缓存全局「最近上传」内容。

## 异步评审

`POST /evaluate/upload` 不再同步阻塞：上传文件后立即返回 `job_id`，解析与 LLM 评审在后台有界线程池（默认 2 个 worker，见 `config/settings.toml` 的 `api.evaluate_max_workers`）中执行，避免并发请求互相排队阻塞事件循环。

```bash
# 1. 提交任务
curl -F "file=@examples/sample_thesis.md" -F "preset=thesis_tech" \
  http://127.0.0.1:8000/evaluate/upload
# => {"ok":true,"mode":"evaluate_upload","data":{"job_id":"...","status":"queued"}}

# 2. 轮询状态
curl http://127.0.0.1:8000/evaluate/jobs/{job_id}
# => {"ok":true,"data":{"job_id":"...","status":"done","error":null,"result":{...}}}
```

任务状态为 `queued` / `running` / `done` / `error`。

### 队列治理

任务注册表上限为 `MAX_JOBS`（默认 20，见 `config/settings.toml` 的 `api.max_jobs`），超容量时按两条原则处理：

1. **只淘汰终态任务**（`done` / `error`），按创建先后丢最旧的，绝不淘汰仍在 `queued` / `running` 的任务 —— 一旦返回了 `job_id`，该任务在完成前始终可轮询。
2. **在途背压**：当在途（非终态）任务数已达上限时，`POST /evaluate/upload` 直接返回 `429`（提示稍后重试），而非无界接收再丢弃结果。每条被接纳的任务都对应线程池里的一个任务，这同时把线程池待处理队列也夹在上限以内。

此外每个作业有墙钟超时 `api.job_timeout_seconds`（默认 300 秒）：超过截止时间的 `queued` / `running` 作业会被置为 `error`（"timed out"），让等待的客户端停止轮询、并使该槽位重新可被淘汰。超时清扫在提交与轮询时顺带执行（不设后台线程），仍在跑的 worker 无法被强杀，但其迟到的结果会被丢弃、不会覆盖已定的终态。

### 已知限制

任务记录仅存于**进程内存**，队列按单进程使用设计。服务重启会丢失在途任务（其状态永不达终态），需在重启后重新提交；进程崩溃时，`finally` 里的上传清理也可能来不及执行，从而在数据目录 `uploads/` 下遗留一个孤儿文件。本项目有意不引入持久层以保持简洁；如需跨重启持久化，需另行引入最小持久层。

## 安全设计

- 模型配置元数据（`metadata.model`）记录 `engine`、`provider`、`model`、`credential_source`、`available` 与 `availability`，**不写入密钥本身**；落盘前另有 `FORBIDDEN_METADATA_KEYS` 过滤兜底。
- 最近评审写入本地 `data/history.json`，写入带线程锁与原子替换；历史内容已脱敏。
- 上传文件大小与解析资源有上限（见 `config/settings.toml` 的 `api` / `parser` 分组），防止压缩包炸弹与超大文档耗尽资源。
- Web UI 用 `textContent` / DOM 节点构造展示论文内容与 LLM 评价，`innerHTML` 仅用于清空容器，避免将论文当 HTML 解析。
