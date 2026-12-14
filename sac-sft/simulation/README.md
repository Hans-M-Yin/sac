# 全信息模拟 SaC 轨迹

每次尝试向教师发出一个写作请求。教师同时看到问题、出题过程、答案、别名和选定的证据。它为每一步编写 Python 和预期的标准输出，最后写带原文引用的答案。生成器复用 `sac-harness` 的工具定义、参数检查及观察消息格式，把响应转换成学生的多轮对话。环境适配器只返回教师编写的文本。没有执行这些命令，也没有搜索、下载或运行 Python。

## 运行示例

在仓库根目录使用 Python 3.11+。教师接口使用与[实跑链路](../README.md)相同的环境变量。模拟无需搜索密钥、Reader、GPU 或 bubblewrap。

```bash
python3 -B sac-sft/tests/test_simulation.py
python3 -B sac-sft/simulation \
  --tasks sac-sft/examples/simulation.jsonl \
  --corpus sac-sft/examples/corpus.jsonl \
  --out runs/simulation-fixture --attempts 2
```

第一条是离线测试，第二条调用教师 API。示例是虚构的电影节。默认模型为 `kimi-k3.1-pro`，可通过 `--model` 替换。支持 `--workers` 按题并发、`--attempts` 每题尝试次数、`--timeout` 单次请求的秒数、`--max-steps` 模拟的 Shell 步数上限。相同目录续跑会复用已完成的尝试，增加尝试次数可重试失败题。不同输入或不同链路使用不同目录。

## 输入

每行一个 JSON 对象。参见 [simulation.jsonl](../examples/simulation.jsonl)。通用输入字段如下。

| 字段 | 内容 |
|---|---|
| `id`、`query`、`answer` | 字符串。也接受 `probe_id`、`question`、`gold_answer` |
| `author_trajectory` | 出题过程中记录的步骤、候选比较、筛选与计算结果，可为数组、对象或文字。兼容 `construction_trace` |
| `design` | 可选的出题思路，允许含答案。缺少轨迹时可仅用思路 |
| `aliases`、`required_urls` | 可选的答案别名、必须引用的网址列表 |
| `sources`、`evidence` | 每题材料，元素含 `url` 和 `text` 或 `quote` |
| `source_urls` | 用 `--corpus` 时选择发给教师的文档。缺省使用 `required_urls` |

用 `--edges edges.jsonl` 可将含 `edge_id` 的问题与上游有效、已验证的 Heavy Edge 关联。程序读取关系描述、筛选条件、候选逐项检查、计算记录、验证记录、引用和目标实体。这样只需提供题号、问题和边 ID。上游保存的引用可能只是摘录。若另有完整出题日志，请一并放入 `author_trajectory`。只向教师服务发送适合该接口的数据，避免在出题材料中放入密钥。

例如，可直接使用仓库的电站样例。样例以历史引用片段作为教师材料，只用于验证数据接口。

```bash
python3 -B sac-sft/simulation \
  --tasks sac-sft/examples/edge-query.jsonl \
  --edges sac-synthesis/data/seed_phase1/largest_power_plants_v3_edges.jsonl \
  --out runs/simulation-edge
```

## 产物与核验范围

- `simulated.train.jsonl` 保存与提供材料逐字匹配的模拟稿。每行包含 `messages`、`tools` 和独立的 `provenance`，其中 `mode=simulated`、`executed=false`。给训练模板传前两个字段即可。学生看到的用户消息只有问题。
- 缺少来源时，显式指定 `--allow-unverified` 可生成无来源模拟稿。它们仅写入 `simulated.unverified.jsonl`，其中网址、内容和引用可能虚构。
- `decisions.jsonl` 逐题记录结果。各次尝试单独保存 `draft.txt` 和判定。通过后另存 `sample.json`。请保留原始目录以便追查。
- 静态检查 Python 语法、SDK 调用、步骤顺序、提前使用答案、搜索链接与抓取段落、原文引文及最终答案。模型需要先搜索，再读取页面，最后计算。每条命令在独立 Python 进程的假设下编写。检查不能保证程序能实际运行、模拟输出与运行结果一致，或证据足以推出答案。请勿将模拟样本统计为实跑成功率，也不要直接执行其中的代码。
