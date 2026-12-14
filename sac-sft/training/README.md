# 用 ms-swift 训练 SaC 工具调用

入口为 `python -B sac-sft/training`，从本仓库根目录执行。使用本地 Qwen3.5-4B 或 Qwen3.5-9B 目录。只读入已有的文本轨迹，不会执行轨迹里的代码，也不需要教师或检索 API 密钥。

## 数据选择

- `--real` 指向实跑采集器的 `train.jsonl`。
- `--simulated` 指向模拟采集器的 `simulated.train.jsonl`。检查 `mode=simulated`、`executed=false` 和 `source_matched=true`。无来源模拟稿不进入训练。
- 两个参数均可重复。只给一个来源就只训练该来源。同时给出时各行使用一次，按框架默认规则打乱。为避免重复加权，规范化后的问题出现两次会中止，包含同一道题的实跑和模拟两个版本。若要对照两种轨迹，使用相同基座和不同输出目录分别训练。
- 原始实跑文件没有内嵌来源标记。请保留原始目录的决定记录和日志，仅使用通过采集器核验的文件。进入训练的列只有 `messages` 和 `tools`。来源、行号、行摘要、模拟标记在独立索引中。

## 启动

需要 Python 3.11 和带 CUDA 的训练环境，实测依赖见 [requirements.txt](requirements.txt)。环境使用 CUDA 版 PyTorch。设置 `CUDA_VISIBLE_DEVICES` 选择已分配的 GPU。程序不会自动选择显卡。多卡使用单机 torchrun，进程数等于可见卡数。

```bash
# 以下路径替换为实际基座、数据及空闲 GPU
export MODEL=/path/to/Qwen3.5-4B
export REAL=/path/to/real/train.jsonl
export SIM=/path/to/generated/simulated.train.jsonl
export CUDA_VISIBLE_DEVICES=0

# 只跑数据与标签核验，不加载模型权重
python -B sac-sft/training --model "$MODEL" --real "$REAL" --simulated "$SIM" \
  --prepare-only --out runs/audit-01

# 单步验证。两条轨迹、单卡、梯度累积 2 时每条使用一次
python -B sac-sft/training --model "$MODEL" --real "$REAL" --simulated "$SIM" \
  --accumulate 2 --steps 1 --out runs/smoke-01

# 训练一轮，使用已有实跑轨迹
python -B sac-sft/training --model "$MODEL" --real "$REAL" \
  --tuner lora --rank 16 --epochs 1 --accumulate 4 --max-length 8192 --out runs/real-01
```

输出目录必须是新路径。每次训练先跑同样的预检。默认 LoRA 的 rank 为 16，alpha 为 32，学习率为 6e-5。可用 `--lr` 覆盖。每卡微批为 1，默认梯度累积 4 次，启用 BF16、梯度检查点与 SDPA。默认训练一轮，指定 `--steps` 后按优化步数运行并取消 warmup。用 `--tuner full` 可更新语言模型全部参数，学习率默认 1e-5。两种方式均冻结视觉塔和对齐层。全参和多卡需要另行评估显存与磁盘，当前入口没有做参数分片。

## 标签检查与输出

训练使用 ms-swift 的 OpenAI 格式解析器和 Qwen3.5 原生工具模板。同轮并行调用保留在同一个 assistant 轮次。启用 `default+ignore_empty_think`，关闭思考模式。程序逐条调用框架数据加载器和模板，检查每个 Shell 命令、助手文字和最终答案的标签，以及系统、问题、工具观察的屏蔽位置。不接受工具配对失败、来源错误、包含私有字段、超出长度限制或被框架丢弃的样本。超长样本请调整长度预算或另行筛选，避免截断末尾答案。

| 文件 | 内容 |
|---|---|
| `data/train.jsonl` | 传给 ms-swift 的数据 |
| `data/sources.jsonl` | 与数据逐行对应的来源信息 |
| `data/masks.jsonl`、`data/audit.json` | 每条长度、监督 token 数、工具次数、版本与数据摘要 |
| `command.json`、`train.log` | 实际启动参数与框架输出 |
| `model/checkpoint-*/` | LoRA 适配器或全参权重 |
| `success.json` | 成功完成步数、损失、梯度与权重检查后生成的结果 |

LoRA 适配器应与对应基座一起加载。保存配置只保留最近一份模型权重，不包含完整优化器续训状态。单步结果仅证明链路有效，不能作为效果评估。

传输后可用 `python -B sac-sft/training/verify.py runs/smoke-01 --steps 1` 在 CPU 上重新检查数据摘要、实际训练参数、训练日志和权重。
