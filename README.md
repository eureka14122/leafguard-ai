# 🌿 LeafGuard AI

**可解释农作物叶片病害智能诊断与影像管理系统**  
《人工智能基础A》2026 秋冬综合大作业（题目 A 升级版）

`Python 3.11` · `Streamlit` · `FastAPI` · `SQLModel + SQLite (WAL)` · `PyTorch ResNet50 + Grad-CAM`

> [!NOTE]
> 本系统仅用于课程工程实验与农业病害辅助演示，不替代专业农艺诊断；侧边栏「测试用户选择器」仅用于演示多用户数据隔离，不构成真实身份认证。

---

## 1. 我们在做什么？

基于题目 A（AI 智能图片分类与管理系统），把普通的“图片分类 Demo”做成一套**有专业场景、可解释、可人机协同**的完整工程软件：

- **智慧农业垂直场景**：使用开源微调的 38 类农作物叶片病害模型（ResNet50），自动给出中文病害名、作物分类、健康状态与农艺建议。
- **Grad-CAM 热力图可解释性**：推理同步输出「原图 vs 模型关注区域」热力图对比，直观解释模型是否盯准病斑。
- **低置信自动分诊 + 人工复核闭环**：当置信度 `< 0.75` 或 Top1–Top2 概率差 `< 0.15` 时自动标黄提醒人工复核；修正标签与模型原判双轨保存、互不覆盖。
- **完整工程能力**：异步任务队列（`HTTP 202`）、三用户并发不串台、SQLite 持久化、服务与 Worker 重启可恢复。

---

## 2. 系统怎么跑起来的？（一眼看懂架构）

```mermaid
flowchart LR
    U["用户浏览器"] -->|":8501"| FE["Streamlit 前端 (src/frontend/)"]
    FE -->|"HTTP /api/v1 + X-User-Id"| BE["FastAPI 后端 (src/backend/)"]
    BE -->|"落盘原图 + 入库 queued (HTTP 202)"| DB[("SQLite WAL + data/ (src/db/)")]
    WK["独立 Worker (src/worker/)"] -->|"原子领取 queued -> running"| DB
    WK --> AI["ResNet50 + Grad-CAM (src/ai/)"]
    AI -->|"预测 + 热力图"| WK
    WK -->|"写回 succeeded / failed"| DB
```

**一句话理解数据流**：
1. 用户在 **Streamlit** 上传图片 → **FastAPI** 校验并存盘，写入一条 `queued` 记录，立刻返回 `task_id`（`HTTP 202`）。
2. 后台独立 **Worker** 领取任务 → 调用 **ResNet50 + Grad-CAM** → 把结果和热力图写回数据库。
3. 前端轮询（或点击刷新）展示原图、热力图、Top-3 置信度与人工复核表单。

---

## 3. 四人分工（目标各 25%，目录完全隔离不冲突）

> [!TIP]
> 每位同学**同时负责自己模块的代码、单元测试和对应的实验报告章节**；只需管好自己的独占目录，不要改别人的代码和 `src/shared/`。

### 🅰️ 成员 A —— AI 模型、Grad-CAM 与评测
- **独占目录**：`src/ai/`（除 `mock_classifier.py`）、`src/worker/runner.py`、`scripts/download_model.py`、`eval/`、`tests/test_ai.py`
- **你要做的事**：
  1. 接入默认开源模型 `mesabo/agri-plant-disease-resnet50`（已在 `src/shared/model_catalog.json` 锁定 commit 与 38 类标签）和插件注册表 `registry.py`。
  2. 写 38 类中文病害映射 `labels_zh.json` 与纯 PyTorch Hook 的 `gradcam.py`。
  3. 写单任务推理封装 `src/worker/runner.py`（含低置信 `needs_review` 判定与热力图落盘）和模型下载脚本 `scripts/download_model.py`。
  4. 准备 $\ge 30$ 张评测图（见 [交付与评测手册](docs/DELIVERY_GUIDE.md)），跑出准确率、选择性预测曲线和 $\ge 3$ 个带热力图的错例分析。
  5. 负责实验报告的「模型原理、评测指标与错例分析」章节。
- **自测过关标准**：`pytest tests/test_ai.py` 全绿；`python -m scripts.download_model` 和 `python -m eval.evaluate` 可独立跑通。

---

### 🅱️ 成员 B —— 后端 API、数据库与文件存储
- **独占目录**：`src/db/`、`src/backend/`、`scripts/init_db.py`、`tests/test_api.py`
- **你要做的事**：
  1. 用 SQLModel 建 `image_tasks` 表（`src/db/models.py`），配好 SQLite WAL 和 `init_db.py`。
  2. 实现 `repository.py`（按 `user_id` 隔离的 CRUD、原子领取 `queued` 任务、重启恢复遗留 `running`、个人统计）。
  3. 实现 `storage.py`（限制 10MB、PIL 校验真实 JPG/PNG、原子写文件与删除）。
  4. 实现 10 个 FastAPI 接口与统一错误 JSON（接口定义看 [技术契约手册](docs/TECH_SPEC.md)），**后端严禁导入 `torch`**。
  5. 负责 `tests/test_api.py`、实验报告「架构/API/数据库设计」章节与 **截图 2**。
- **自测过关标准**：`uvicorn src.backend.main:app` 启动后 `/docs` 可交互测试；`pytest tests/test_api.py` 全绿。

---

### 🅲 成员 C —— Streamlit 前端、界面单测与演示视频
- **独占目录**：`src/frontend/`、`tests/test_frontend_client.py`
- **你要做的事**：
  1. 封装纯 HTTP 客户端 `api_client.py`（统一带 `X-User-Id`、10s 超时、取图字节流用 `st.image(BytesIO(...))` 渲染、后端断连友好提示）。
  2. 做侧边栏（切换 `user_alice` / `user_bob` / `user_charlie` 时清空页面旧状态与缓存、显示后端在线状态）。
  3. 做 3 个页面 Tab：
     - **诊断页**：上传图片 → 展示 `task_id` 与状态 → 自动轮询/手动刷新 → 低置信标黄提示 → 左右并排「原图 vs 热力图」+ Top-3 柱状图 + 人工复核表单。
     - **历史库**：支持按类别/作物/健康/状态及「仅看待复核」筛选、缩略图预览、删除。
     - **统计页**：展示总量、待复核数、已复核数、高频病害。
  4. 负责 `tests/test_frontend_client.py`、实验报告「需求与 GUI 交互」章节、汇总 **截图 1–7** 并录制/剪辑 $\le 10$ 分钟演示视频（含 $\ge 1$ 分钟实机运行）。
- **自测过关标准**：断后端/传非法文件不崩溃；切用户绝不串图；代码里零 `sqlmodel`/`torch` 导入。

---

### 🅳 成员 D（组长）—— 公共底座、组装耦合、并发测试与收尾
- **独占目录**：根目录配置、`src/shared/`、`src/ai/mock_classifier.py`、`src/worker/main.py`、`tests/{conftest.py,test_shared_contracts.py,test_concurrency.py,test_recovery.py}`
- **你要做的事**：
  1. **已完成（M0）**：冻结 `src/shared/` 全部契约 DTO、38 类模型目录和假推理器 `mock_classifier.py`。
  2. **组装耦合**：写 `src/worker/main.py`（单实例进程锁 + 启动恢复 + 轮询消费），把 A 的推理和 B 的数据库拼起来，组织全链路联调。
  3. **并发与恢复验收**：写 `test_concurrency.py`（3 用户并发不串台）与 `test_recovery.py`（停 Worker 排队续跑 + 中断 `running` 置 `failed`）。
  4. **收尾交付**：干净环境从零冷启动复现一次、整合报告与电子签名、检查开源合规并打包（`<100MB`）提交。

---

## 4. 5 分钟上手指南（Fork + PR 协作）

### 第一步：Fork 并拉取代码
1. 打开仓库右上角点 **Fork** 到自己 GitHub 账号下。
2. 在本地克隆自己的 Fork，关联主仓库并切个人分支：

```bash
git clone https://github.com/<你的GitHub用户名>/leafguard-ai.git
cd leafguard-ai
git remote add upstream https://github.com/eureka14122/leafguard-ai.git

# 按角色切分支：A 用 feat/ai | B 用 feat/backend | C 用 feat/frontend
git checkout -b feat/ai
```

### 第二步：配好本地环境并跑通自检
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

python -m pip install -r requirements.txt
copy .env.example .env      # Linux/macOS 用 cp .env.example .env

# 跑通 M0 契约测试与代码规范检查
ruff check src tests
pytest
```

### 第三步：提交代码（Pull Request）
```bash
# 同步主仓库最新改动
git fetch upstream && git rebase upstream/main

# 推送到自己的 Fork，然后在 GitHub 网页点 Pull Request -> main
git push -u origin feat/ai
```

---

## 5. 本地三终端运行速查

| 服务 | 默认地址 | 启动命令（均在仓库根目录运行） |
|---|---|---|
| 初始化（首次） | — | `python -m scripts.init_db` & `python -m scripts.download_model` |
| **终端 1：后端 API** | `http://127.0.0.1:8000`（文档 `/docs`） | `uvicorn src.backend.main:app --host 127.0.0.1 --port 8000` |
| **终端 2：推理 Worker** | 无端口（仅启 1 个） | `python -m src.worker.main` |
| **终端 3：前端 GUI** | `http://127.0.0.1:8501` | `streamlit run src/frontend/app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 10` |

> [!TIP]
> 中期联调时若还没下载大模型权重，可在 `.env` 中临时设 `USE_MOCK_MODEL=1` 跑通全链路；**正式验收与评测务必改回 `0`**。

---

## 6. 开发 5 条红线（踩了会直接扣分/卡死）

> [!IMPORTANT]
> 1. **前端禁直连**：`src/frontend/` 只能调 HTTP 接口，严禁 `import sqlmodel / sqlite3 / torch`。
> 2. **后端禁导 PyTorch**：`src/backend/` 校验模型和标签统一读 `src/shared/catalog.py`，不加载模型权重。
> 3. **严禁全局变量存用户结果**：所有状态只存 SQLite 并严格按 `user_id` 隔离，防 3 并发串台。
> 4. **文件安全**：严禁拿用户上传的原始文件名拼路径；严禁把 `.env`、`.venv/`、`data/`、模型权重推上 Git。
> 5. **契约冻结**：`src/shared/` 里的字段名、接口路径、错误码不要私改，需要改动先在群里说。

---

## 7. 详细文档索引（按需查阅）

写代码和做收尾时，直接看对应手册，不用在主页里翻来翻去：

- 📘 **[技术契约与接口手册 `docs/TECH_SPEC.md`](docs/TECH_SPEC.md)**  
  写代码必查：完整目录树、环境变量、SQLite WAL 与并发队列规范、数据库字段表、**10 个 HTTP API 详细定义**、错误码与统一异常体、PyTorch Grad-CAM 避坑规则、Python 函数签名。
- 📋 **[评测、截图与交付手册 `docs/DELIVERY_GUIDE.md`](docs/DELIVERY_GUIDE.md)**  
  做评测/写报告/打包必查：课程 59/69 分红线与成绩公式、**截图 1–7 验收矩阵**、防数据泄漏评测与选择性预测曲线规范、交付清单 ①–⑧、开源组件许可合规底表。
