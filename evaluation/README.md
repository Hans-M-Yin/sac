# SaC Evaluation (`sac-eval`)

面向 Search as Code (`sac-harness`) 的轻量并行沙盒评测框架，零第三方运行时依赖（Python ≥ 3.10；若在宿主机直接调用 `sac_harness.tools` SDK 需 Python ≥ 3.11 或在 `Dockerfile.sac-base` 容器内运行；读取 `.parquet` 需可选安装 `pyarrow`）。

## 目录结构

```text
evaluation/
  Dockerfile.sac-base        # 统一基础镜像（Python 3.11 + sac-harness[media]）
  pyproject.toml
  sac_eval/
    config.py                # 评测、模型（显式采样参数）、沙盒与 Judge 配置（自动脱敏）
    dataset.py               # 兼容 OpenSearch-VL 统一格式、内嵌图片解包、目录批跑与外挂答案表
    sandbox.py               # Docker / Linux unshare / Local 三种隔离执行后端
    runner.py                # 并发调度、不可变 run_config、防混跑 Resume 校验、SQLite 工具统计
    judge.py                 # exact / contains / official & local 双套 LLM Judge + 答案抽取
    cli.py                   # `python3 -m sac_eval` 命令行入口
  examples/
    sample_dataset.jsonl     # 最小示例数据集
  tests/                     # 单元测试与端到端并行集成测试
```

## 核心特性

1. **兼容 `deepsearch` / OpenSearch-VL 统一数据格式**
   - 直接支持 `.jsonl` / `.json` / `.csv` / `.parquet`，以及传入整个评测集目录批量跑所有 benchmark（结果自动写入 `<output-dir>/<stem>/` 并生成 `eval_set_summary.json`）。
   - 兼容 `COMMON_COLUMNS`（`data_id` / `question_id` / `sample_id`、`prompt: [{"content": "..."}]`、`data_source` / `source`、`answers` 列表、内嵌 `bytes` / base64 / `file://` / URL 图片）；多模态样本默认同时将原图直接附加到首轮 `user` 消息并落盘至 `workspace/inputs/`（可传 `--no-attach-input-images` 关闭首轮贴图）。
2. **严密的 Resume 与复现保护**
   - 首次运行写入不可变的 `run_config.json`（含脱敏参数、git commit、数据集元信息），每次续跑追加记录到 `run_invocations.jsonl`。
   - Resume 时自动校验模型名、沙盒后端与 Docker 镜像是否与初始配置一致，防止误把不同实验混进同一目录（如需强制覆盖可传 `--allow-config-mismatch`）。
   - 区分终态（`completed` / `step_limit` / `action_limit` / `time_limit`，默认跳过）与瞬时故障（`model_error` / `environment_error` / `runner_error` / `empty_answer`，传 `--retry-errors` 自动清理并重跑）。
3. **双套 LLM Judge Prompt + 自动答案清洗**
   - 内置 `official`（OpenSearch-VL 长报告评测）、`local`（12 条细则严格 VQA 评测）和 `json` 三套 `--judge-prompt-style`，并在评判前自动剥离 `<answer>`、`\boxed{}`、`<response>` 和 `</think>` 思考过程。
   - 支持 `--answer-file` 外挂参考答案表，并自动按 `source`（基准来源）和 `category` 分项输出准确率。
4. **显式按需采样参数**
   - `--temperature`、`--top-p`、`--top-k`、`--max-tokens`、`--enable-thinking` / `--disable-thinking` 等仅在显式传入时才写入请求体，避免与不同模型/API 网关冲突，并内置瞬时 429/5xx 退避重试。

## 三种沙盒执行后端

| 后端 (`--backend`) | 隔离方式 | 适用场景 |
| --- | --- | --- |
| `docker` | 一题一容器（`--cpus` / `--memory` / `--pids-limit`），容器内 `timeout -k 3` 杀超时子树，结束 `docker rm -f` | 正式大规模并发评测（最强隔离） |
| `unshare` | 免 root / 免 Docker 的 Linux `user + pid + mount` 命名空间，退出或超时由内核原子回收所有后代进程 | 未安装 Docker 的 Linux GPU 服务器（当前默认） |
| `local` | 每样本独立 `workspace/` + 进程组清理（`os.killpg`） | 本地可信开发与快速冒烟 |

## 快速开始

### 1. 运行测试（无需 API Key、模型服务或 Docker）

```bash
cd /ssd/yzh/sac/evaluation
python3 -m unittest discover -s tests -v
```

### 2. 使用 `unshare` 后端跑并发评测（当前服务器直接可用）

```bash
cd /ssd/yzh/sac/evaluation
python3 -m sac_eval run \
  --dataset examples/sample_dataset.jsonl \
  --output-dir runs/smoke-unshare \
  --backend unshare \
  --concurrency 4 \
  --model-base-url http://127.0.0.1:8000/v1 \
  --model-name sac-model \
  --judge exact
```

### 3. 构建 Docker 基础镜像并跑 `docker` 后端（安装 Docker 后）

```bash
cd /ssd/yzh/sac
docker build -f evaluation/Dockerfile.sac-base -t sac-base:latest .

cd /ssd/yzh/sac/evaluation
python3 -m sac_eval run \
  --dataset /path/to/benchmarks_dir_or_file \
  --output-dir runs/eval-v1 \
  --backend docker \
  --docker-image sac-base:latest \
  --docker-user $(id -u):$(id -g) \
  --docker-cpus 2 --docker-memory 4g --docker-pids-limit 256 \
  --concurrency 16 \
  --model-base-url http://127.0.0.1:8000/v1 \
  --model-name sac-model \
  --judge llm \
  --judge-prompt-style official \
  --judge-base-url https://api.openai.com/v1 \
  --judge-model gpt-4o-mini
```

### 4. 单独重跑 Judge、汇总或清理 Docker 容器

```bash
python3 -m sac_eval judge --run-dir runs/eval-v1 --mode llm --prompt-style local --answer-file /path/to/answers.parquet
python3 -m sac_eval summary --run-dir runs/eval-v1
python3 -m sac_eval cleanup-docker --run-id eval-v1
```
