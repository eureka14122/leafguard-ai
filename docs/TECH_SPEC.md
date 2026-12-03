# 📘 技术契约与接口手册（TECH_SPEC）

> 本文档是 **LeafGuard AI** 四人并行开发的精确技术契约。  
> **变更规则**：凡涉及 `src/shared/`、数据库字段或 HTTP 接口的改动，须先在群内同步，由成员 D 统一更新本手册与 `src/shared/`。

---

## 1. 完整目录结构与独占所有权

```text
leafguard-ai/
├── README.md                        # [成员 D] 项目主页与快速上手指南
├── LICENSE                          # [成员 D] MIT 开源协议（本组自研代码）
├── pyproject.toml                   # [成员 D] pytest 与 ruff 统一配置
├── requirements.txt                 # [成员 D] 依赖清单
├── .env.example                     # [成员 D] 环境变量模板（禁止提交 .env）
├── .gitignore                       # [成员 D] 忽略规则
├── docs/
│   ├── TECH_SPEC.md                 # [成员 D] 本文件：技术契约与接口手册
│   └── DELIVERY_GUIDE.md            # [成员 D] 评测、截图、交付与开源合规手册
├── src/
│   ├── __init__.py                  # [成员 D]
│   ├── shared/                      # [成员 D 已冻结；A/B/C 只读引用]
│   │   ├── __init__.py
│   │   ├── config.py                # Settings（端口/绝对 DATA_DIR/超时/开关/分诊阈值）
│   │   ├── enums.py                 # TaskStatus, ErrorCode
│   │   ├── schemas.py               # 全部共享 Pydantic DTO
│   │   ├── catalog.py               # 纯数据模型目录读取器（零 PyTorch 依赖）
│   │   └── model_catalog.json       # 锁定 revision、文件 SHA256 与 38 类精确标签
│   ├── db/                          # [成员 B]
│   │   ├── __init__.py
│   │   ├── database.py              # Engine、WAL 校验、每连接 PRAGMA、init_db()、get_session()
│   │   ├── models.py                # SQLModel 表 ImageTask
│   │   └── repository.py            # CRUD、user_id 隔离、原子领取、状态更新、恢复、统计
│   ├── backend/                     # [成员 B]
│   │   ├── __init__.py
│   │   ├── main.py                  # FastAPI 实例、lifespan(init_db)、统一异常处理器
│   │   ├── deps.py                  # resolve_user_id（Header/Query/Form 冲突与格式校验）
│   │   ├── storage.py               # 分块限流读取、PIL 解码与像素上限校验、原子写与删除
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── health.py            # GET /api/v1/health, GET /api/v1/models
│   │       └── tasks.py             # /api/v1/tasks/* 与 /api/v1/stats
│   ├── ai/                          # [成员 A；其中 mock_classifier.py 由 D 维护]
│   │   ├── __init__.py
│   │   ├── base.py                  # BaseImageClassifier 抽象基类 & 异常 & 分诊辅助函数
│   │   ├── registry.py              # MODEL_REGISTRY 插件注册表与单例加载器
│   │   ├── mock_classifier.py       # [成员 D] 联调用假推理器（USE_MOCK_MODEL=1）
│   │   ├── plant_resnet50.py        # 默认模型: mesabo/agri-plant-disease-resnet50
│   │   ├── gradcam.py               # 纯 PyTorch Hook Grad-CAM 生成与原图叠加
│   │   └── labels_zh.json           # 精确匹配 id2label 的 38 类中文名/作物/健康/带来源建议
│   ├── worker/                      # [成员 A 负责 runner.py；成员 D 负责 __init__.py 与 main.py]
│   │   ├── __init__.py              # [成员 D]
│   │   ├── runner.py                # [成员 A] 单任务推理与热力图原子写入封装
│   │   └── main.py                  # [成员 D] worker.lock、启动恢复、轮询耦合主循环
│   └── frontend/                    # [成员 C]
│       ├── __init__.py
│       ├── app.py                   # Streamlit 主界面（侧边栏 + 3 个 Tab + 切用户状态清理）
│       ├── api_client.py            # requests 客户端（X-User-Id、超时、字节流取图、错误映射）
│       └── components.py            # 原图/热力图对比、色标图例、Top-3 柱状图、状态徽章、复核表单
├── eval/                            # [成员 A]
│   ├── manifest.csv                 # 固定评测清单（sample_id/来源/许可/sha256/真值/子集）
│   ├── dataset/                     # 授权明确、无隐私的评测与示例图片
│   └── evaluate.py                  # 离线评测脚本（准确率、选择性预测曲线、混淆矩阵、错例图）
├── scripts/
│   ├── __init__.py                  # [成员 D]
│   ├── init_db.py                   # [成员 B] 数据库初始化入口
│   └── download_model.py            # [成员 A] 固定 revision 预下载 + 校验和 + CPU 自检
├── tests/
│   ├── __init__.py                  # [成员 D]
│   ├── conftest.py                  # [成员 D] 临时 DATA_DIR/DB 隔离 fixture
│   ├── test_shared_contracts.py     # [成员 D] M0 契约与假推理器自检测试
│   ├── test_ai.py                   # [成员 A] 模型输出、38 类键全覆盖、分诊与 hook 清理单测
│   ├── test_api.py                  # [成员 B] 10 个路由、400/404/409/413/422、跨用户隔离测试
│   ├── test_frontend_client.py      # [成员 C] api_client 请求头、错误体解析与断连容错单测
│   ├── test_concurrency.py          # [成员 D] 3 用户同时上传不同图片、无串扰与耗时记录测试
│   └── test_recovery.py             # [成员 D] 停 Worker 排队续跑 + 中断 running 置 failed 恢复测试
└── data/                            # 运行期生成，严禁入库或打包
```

---

## 2. 环境、端口与配置约定

- **Python 版本**：统一 `Python 3.11`（其他版本须经团队实测验证后再补充声明）。
- **模块运行与导入**：所有命令一律在仓库根目录以模块形式运行（`python -m ...`），代码内部统一绝对导入 `from src.xxx import ...`。
- **统一数据根目录 `DATA_DIR`**：`src/shared/config.py` 启动时自动 `Path.resolve()` 为规范绝对路径，API 与 Worker 必须共用同一 `DATA_DIR`：
  - SQLite DB：`DATA_DIR/app.db`
  - 原图：`DATA_DIR/uploads/<user_id>/<task_id>.<ext>`（DB 存相对 `DATA_DIR` 路径；`<ext>` 按真实解码格式取 `.jpg`/`.png`）
  - 热力图：`DATA_DIR/heatmaps/<user_id>/<task_id>_cam.png`（DB 存相对 `DATA_DIR` 路径）
  - Worker 进程锁：`DATA_DIR/worker.lock`
- **完整环境变量（见根目录 `.env.example`）**：
  - `API_HOST=127.0.0.1` / `API_PORT=8000`
  - `API_BASE_URL=http://127.0.0.1:8000`（仅填源地址，不含末尾斜杠和 `/api/v1`）
  - `MAX_UPLOAD_MB=10`（与 Streamlit `--server.maxUploadSize 10` 保持一致）
  - `MAX_IMAGE_PIXELS=16000000`
  - `REVIEW_CONFIDENCE_THRESHOLD=0.75` / `REVIEW_MARGIN_THRESHOLD=0.15`（分诊筛样阈值，非准确率）
  - `LOCAL_MODEL_DIR` / `HF_ENDPOINT`（支持国内镜像与 `HF_HUB_OFFLINE=1` 断网冷启动）
  - `USE_MOCK_MODEL=0`（仅 M1A 联调/单测设为 `1`，正式验收严禁开启）

> **开发期表结构变更注意**：`SQLModel.metadata.create_all` 只建不存在的表，不自动修改已有列。开发期若群内确认变更表结构，须先停服务、备份/删除 `data/app.db`，再运行 `python -m scripts.init_db`。

---

## 3. 数据库表结构与 SQLite 并发队列规范（成员 B）

### 3.1 数据表 `image_tasks`（`src/db/models.py`）

| 字段名 | 类型 | 约束 / 默认值 | 说明 |
|---|---|---|---|
| `id` | `str` | PK (`tsk_<12位hex>`) | 内部主键（API 输出为 `task_id`） |
| `user_id` | `str` | `index=True`, 非空 | 测试用户标识（匹配 `^[a-zA-Z0-9_-]{3,32}$`） |
| `status` | `str` | `index=True`, `"queued"` | `TaskStatus` |
| `model_key` | `str` | `"plant_resnet50"` | 模型注册键 |
| `model_version` | `str \| None` | 可空 | 实际推理模型版本/revision |
| `original_filename` | `str` | 非空 | 原始文件名（仅展示，严禁拼磁盘路径） |
| `image_rel_path` | `str` | 非空 | 相对 `DATA_DIR` 原图路径 |
| `heatmap_rel_path` | `str \| None` | 可空 | 相对 `DATA_DIR` 热力图路径 |
| `predicted_label` | `str \| None` | `index=True`, 可空 | 模型原始预测标准标签（永不被复核覆盖） |
| `predicted_label_zh` | `str \| None` | 可空 | 中文病害名（领域可空元数据） |
| `crop_name` | `str \| None` | `index=True`, 可空 | 作物大类（领域可空元数据） |
| `is_healthy` | `bool \| None` | 可空 | 健康标识（领域可空元数据） |
| `confidence` | `float \| None` | 可空 | Top-1 概率（非准确率） |
| `top1_top2_margin` | `float \| None` | 可空 | Top-1 与 Top-2 概率差（不确定性分诊指标） |
| `needs_review` | `bool \| None` | `index=True`, 可空 | 低置信/低间隔自动标记（`True` 表示建议人工复核） |
| `top_k_json` | `str \| None` | 可空 | Top-3 JSON 序列化串 |
| `advice` | `str \| None` | 可空 | 带来源说明的农艺提示 |
| `corrected_label` | `str \| None` | `index=True`, 可空 | 人工复核修正标签 |
| `corrected_at` | `datetime \| None` | 可空 | 人工修正时间（UTC） |
| `error_code` | `str \| None` | 可空 | 失败码 |
| `error_message` | `str \| None` | 可空 | 面向用户的可读失败原因 |
| `inference_ms` | `int \| None` | 可空 | 推理耗时（ms） |
| `created_at` | `datetime` | `index=True`, UTC | 创建时间 |
| `started_at` | `datetime \| None` | 可空 | 开始推理时间 |
| `finished_at` | `datetime \| None` | 可空 | 终态时间 |
| `updated_at` | `datetime` | UTC | 最近更新时间 |

### 3.2 SQLite WAL、原子队列与进程恢复规范
1. **连接配置**：`init_db()` 设置并验证持久化 `PRAGMA journal_mode=WAL;`；每次建连执行 `PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;`；`check_same_thread=False`。
2. **短事务原则**：每个 HTTP 请求与 Worker 步骤使用独立短生命周期 `Session`，**严禁在持锁期间跑模型推理**。
3. **原子领取**：`claim_next_queued_task(engine)` 在同一连接的 `BEGIN IMMEDIATE` 事务中按 `(created_at ASC, id ASC)` 取最早 `queued` 记录并条件更新 `WHERE id=? AND status='queued'`，提交后返回脱离 Session 的 `TaskSnapshot`。
4. **终态回写**：`mark_task_succeeded` / `mark_task_failed` 仅匹配 `WHERE id=? AND status='running'`，同时更新 `finished_at` 和 `updated_at`；未命中返回 `False` 并打日志。
5. **锁冲突处理**：遇 `SQLITE_BUSY`，API 超时返回 `503 SERVICE_UNAVAILABLE`；Worker 指数短退避重试（0.5s→1s→2s），仍失败记录日志并退出交由重启恢复。
6. **独占锁与重启恢复**：Worker 启动先拿排他文件锁 `DATA_DIR/worker.lock`（已有实例时明确报错退出），随后调用 `recover_interrupted_running_tasks(engine)` 将崩溃遗留 `running` 统一置为 `failed (WORKER_INTERRUPTED)`，`queued` 保持待消费。

### 3.3 文件上传与删除安全规范（`src/backend/storage.py`）
- **同步路由**：上传/PIL 解码路由定义为标准同步 `def`（由 FastAPI 自动放入线程池，避免阻塞事件循环）。
- **分块限流 + 真实解码**：按块读取字节流并实时计数，超过 `MAX_UPLOAD_MB` 立即中断返回 `413 FILE_TOO_LARGE`；用 PIL `Image.verify()` 校验真实格式仅限 `JPEG`/`PNG` 且像素总数 $\le$ `MAX_IMAGE_PIXELS`，否则 `400 INVALID_FILE_TYPE`。
- **原子落盘与补偿**：原图与热力图均先写入同目录临时文件再 `os.replace()` 原子改名；上传入库失败须补偿删除原图；删除任务时先提交删 DB 记录再清磁盘文件（清理失败记警告日志，不返回 500）。

---

## 4. HTTP API 契约（共 10 个接口，前缀 `/api/v1`）

### 4.1 通用规则与统一错误体
- **用户标识解析（`src/backend/deps.py`）**：所有 `/api/v1/tasks*` 与 `/api/v1/stats` 统一接受 Header `X-User-Id` 或 Query `user_id`（`POST /api/v1/tasks` 还接受 Form `user_id`）。任意两处冲突、缺失或不符合 `^[a-zA-Z0-9_-]{3,32}$` → 统一返回 `400 INVALID_USER_ID`。
- **跨用户隔离**：访问/取图/改标签/删除他人 `task_id` 统一返回 `404 TASK_NOT_FOUND`。
- **全局异常覆盖**：FastAPI 必须全局接管 `RequestValidationError`（422 `VALIDATION_ERROR`）、`StarletteHTTPException` 与兜底 `Exception`，确保所有 `400/404/405/409/413/422/500/503` 均返回统一 `ErrorOut`（`detail` 仅暴露可公开字段，禁止泄露堆栈）：
```json
{
  "error": {
    "code": "INVALID_FILE_TYPE",
    "message": "仅支持上传有效的 JPG 或 PNG 图片",
    "detail": "decoded format is unsupported"
  }
}
```
- **前端取图方式**：`image_url`（`/api/v1/tasks/{task_id}/image`）与 `heatmap_url`（`/api/v1/tasks/{task_id}/heatmap`）**均不含 `?user_id=...`**；Streamlit 必须通过 `requests.get(f"{API_BASE_URL}{url}", headers={"X-User-Id": user_id})` 拉字节流并用 `st.image(BytesIO(resp.content))` 渲染，切换用户立即清理旧图、轮询与表单缓存。

### 4.2 全部 10 个接口清单

| # | 方法与路径 | 参数 / 请求体 | 成功响应 | 关键行为与错误码 |
|---|---|---|---|---|
| 1 | `GET /api/v1/health` | 无 | `200` `HealthOut` | 仅声明 API 与 DB 存活 |
| 2 | `GET /api/v1/models` | 无 | `200` `ModelsListOut` | 读 `src/shared/catalog.py`，**不导入 PyTorch** |
| 3 | `POST /api/v1/tasks` | `multipart/form-data`: `file`(必传), `model_key`(可选), `user_id`(或 Header) | **`202 Accepted`** `TaskOut` (`queued`) | 文件落盘 + DB 提交双成功后返回 202；超大 `413`，非法图 `400` |
| 4 | `GET /api/v1/tasks/{task_id}` | `X-User-Id` 或 `?user_id=` | `200` `TaskOut` | 轮询状态；已落库失败任务返回 `200` + `status="failed"` |
| 5 | `GET /api/v1/tasks` | 用户标识 + 可选筛选：`status`, `predicted_label`, `corrected_label`, `crop_name`, `is_healthy`, `needs_review`, `limit`(1–100, 默认20), `offset`(≥0) | `200` `TaskListOut` | 稳定排序 `ORDER BY created_at DESC, id DESC` |
| 6 | `PATCH /api/v1/tasks/{task_id}/label` | 用户标识 + JSON `{"corrected_label":"Apple___healthy"}` | `200` `TaskOut` | 仅允许本人 `succeeded` 任务（否则 `409 TASK_NOT_EDITABLE`）；按 `catalog.py` 校验标签（`400 INVALID_LABEL`） |
| 7 | `DELETE /api/v1/tasks/{task_id}` | 用户标识 | `200` `DeleteTaskOut` | 短事务查归属与状态：`running` 返回 **`409 TASK_RUNNING`**；其余先删 DB 再删文件 |
| 8 | `GET /api/v1/tasks/{task_id}/image` | 用户标识 | `200` `image/jpeg` 或 `image/png` | 越权或磁盘缺失返回 `404 TASK_NOT_FOUND` |
| 9 | `GET /api/v1/tasks/{task_id}/heatmap` | 用户标识 | `200` `image/png` | 越权返回 `404 TASK_NOT_FOUND`；未生成/缺失返回 `404 HEATMAP_NOT_AVAILABLE` |
| 10 | `GET /api/v1/stats` | 用户标识 | `200` `UserStatsOut` | 基于 `succeeded` 按原判统计 + `pending_review_count`（待复核数）+ `corrected_count` |

### 4.3 `TaskOut` 响应样例（字段定义见 `src/shared/schemas.py`）
```json
{
  "task_id": "tsk_9f1c2a7b8e10",
  "user_id": "user_alice",
  "status": "succeeded",
  "model_key": "plant_resnet50",
  "model_version": "mesabo/agri-plant-disease-resnet50@61aa6c309c8e023f1cef5761254039254fddebed",
  "original_filename": "leaf_01.jpg",
  "image_url": "/api/v1/tasks/tsk_9f1c2a7b8e10/image",
  "heatmap_url": "/api/v1/tasks/tsk_9f1c2a7b8e10/heatmap",
  "predicted_label": "Tomato___Late_blight",
  "predicted_label_zh": "番茄 - 晚疫病",
  "crop_name": "番茄",
  "is_healthy": false,
  "confidence": 0.9624,
  "top1_top2_margin": 0.9413,
  "needs_review": false,
  "top_k": [
    {"label": "Tomato___Late_blight", "label_zh": "番茄 - 晚疫病", "confidence": 0.9624}
  ],
  "advice": "建议及时清除病叶、降低棚内湿度，并按农技规范轮换使用保护性杀菌剂（来源：公开农技植保指南）。",
  "corrected_label": null,
  "corrected_at": null,
  "error_code": null,
  "error_message": null,
  "inference_ms": 142,
  "created_at": "2026-12-10T08:00:00Z",
  "started_at": "2026-12-10T08:00:01Z",
  "finished_at": "2026-12-10T08:00:01Z",
  "updated_at": "2026-12-10T08:00:01Z"
}
```

---

## 5. 模块间 Python 契约与 AI 防坑规则（成员 A / B / D）

1. **AI 抽象接口**（已写入 `src/ai/base.py`）：
   - 实现 `BaseImageClassifier`（`load()`、`get_labels()`、`predict(image_path, heatmap_output_path, top_k=3) -> PredictResult`）。
   - `src/ai/registry.py` 提供 `get_classifier(model_key: str) -> BaseImageClassifier` 单例缓存（Worker 启动时预加载一次）。
   - **Grad-CAM 防坑**：模型始终 `model.eval()`；先在 `with torch.inference_mode():` 内算分类与 Top-K；随后**在 `inference_mode` 外部**新建普通输入张量并开启 `with torch.enable_grad():` 对预测类原始 logit 求 `model.resnet.encoder.stages[-1]` 梯度，叠图尺寸与预处理器裁剪对齐，并在 `finally` 中移除全部 hooks 与释放张量。
   - **热力图降级**：Grad-CAM 单独出错时保留分类结果（`status="succeeded"`, `heatmap_generated=False`, `heatmap_rel_path=None`），打警告日志。
   - **严禁静默降级模型**：默认 `plant_resnet50` 缺权重或校验和失败直接抛 `ModelUnavailableError`，提示执行 `python -m scripts.download_model`。
   - **38 类键全覆盖校验**：`labels_zh.json` 键必须与 `model_catalog.json` 中 38 个 `labels` 逐字符一致（含 `Corn_(maize)___Common_rust_` 等特殊拼写），由 `tests/test_ai.py` 断言检查。
2. **DB 仓库接口（`src/db/repository.py`）**：
   - 普通 CRUD（`create_task`, `get_task_for_user`, `list_tasks_for_user`, `update_corrected_label`, `delete_task_for_user`, `get_user_stats`）接收调用方传入的 `Session`，写操作内部 `commit()` + `refresh()`。
   - Worker 专用方法（`claim_next_queued_task(engine)`, `mark_task_succeeded(engine, ...)`, `mark_task_failed(engine, ...)`, `recover_interrupted_running_tasks(engine)`）自管短事务。
3. **Worker 执行器（`src/worker/runner.py`）**：
   - 签名：`execute_inference(task: TaskSnapshot, settings: Settings) -> tuple[PredictResult, str | None]`
   - 仅允许抛出 `ModelUnavailableError` 或 `InferenceExecutionError` 供 `src/worker/main.py` 映射为对应 `ErrorCode`。

---

## 6. 预留扩展点（核心验收全绿后再按余力选做）

1. **接入第二视觉模型**：在 `src/ai/` 新增 `BaseImageClassifier` 子类并注册到 `model_catalog.json` 与 `MODEL_REGISTRY`；通用模型将 `crop_name/is_healthy/advice` 置 `None`，前端自动隐藏农业字段。
2. **批量上传**：前端 `file_uploader(accept_multiple_files=True)` 逐张调 `POST /api/v1/tasks`，逐图记录成功/失败，后端与 Worker 零改动。
3. **CLIP 相似图检索**：涉及向量回填、迁移与用户隔离检索，列为未来工作，不纳入首版必做。
