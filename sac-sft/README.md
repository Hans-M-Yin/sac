# 通过 SaC 采集教师示范

输入为已写好的自然语言问题。默认教师是 OpenAI 兼容接口上的 `kimi-k3.1-pro`，可通过 `--model` 更换。教师用仓库原有的 `Agent`、`shell` 和 Python SDK 实际检索、读页、执行代码。当前仅支持文本任务。

另有[全信息模拟链路](simulation/README.md)，可把完整出题轨迹、答案和证据交给教师编写模拟示范。两种模式各有独立入口和输出。

完成采集后使用[训练入口](training/README.md)检查多轮监督标签并用 ms-swift 训练 Qwen3.5。

## 运行

从仓库根目录运行，需要 Linux、Python 3.11+、可创建用户命名空间的 bubblewrap。通过进程环境注入同一提供方的一对变量 `SAC_TEACHER_BASE_URL` 和 `SAC_TEACHER_API_KEY`。地址应包含 API 版本路径。也可用 `HUAXIA_` 或 `MOONSHOT_` 前缀。程序不读取密钥文件。

```bash
python3 -B sac-sft/tests/test_collection.py
python3 -B sac-sft/collect.py \
  --tasks sac-sft/examples/tasks.jsonl \
  --corpus sac-sft/examples/corpus.jsonl \
  --out runs/kimi-fixture --attempts 2
```

示例为虚构电影节，用于测试。第一条命令无需凭证，缺少 Linux 或 bwrap 时会跳过隔离执行测试。第二条命令会调用付费教师 API。示例输出请与正式数据隔离。

## 题目与检索输入

每行一个 JSON 对象。最小字段为 `id`、`query`、`design`、`answer`，均为非空字符串。可加 `aliases` 和 `required_urls` 字符串列表。后者要求最终答案逐一引用指定页面。每批的题号和规范化后的问题均须唯一。出题思路应写查找路径、约束与计算方法，避免泄露答案。

也可传入 `--edges path/to/edges.jsonl` 和包含 `probe_id`、`question`、`edge_id` 的查询文件。只匹配 active 且 verified 的单跳 heavy_relation。用 `relation` 和 `metadata.operator_family` 构造缺省思路，用 `metadata.dst_entity_name` 在本地判分。可给出单独的 `design` 覆盖思路。多跳题请直接使用第一种输入。程序不把关系模板自动改写成题目。上游验证状态不保证事实无误或通过了捷径测试。

- 快照模式用 `--corpus` 指定含 `url`、`title`、`text` 的 JSONL。以英文词及汉字重合数排序，适合小批复现，所有文档驻留内存。
- 公网模式省略 `--corpus`，提供 `SERPER_API_KEY` 与 `ENHANCED_READER_URL`，可选 `SERPER_SEARCH_URL`、`JINA_API_KEY`。需要 Serper 格式的搜索服务以及接受 GET /原始URL、返回 data.content 的 Reader。请使用可信服务，Reader 端应阻止访问私网和本机地址。模型命令在独立命名空间内执行，只经每题独立的 Unix 套接字访问这两个接口，限读本次搜索返回的链接。主机保存检索响应与正文，密钥不进入 Shell。模型会收到题目、思路和工具可见内容，请使用适合该 API 的资料。

```bash
python3 -B sac-sft/collect.py --tasks queries.jsonl --edges edges.jsonl \
  --out runs/expert-01 --workers 4 --attempts 2 --max-steps 20 --timeout 600
```

## 验收和续跑

同一题串行尝试，首条合格即停止。不同题可并发。重跑相同命令跳过有决定记录的尝试，增加 `--attempts` 可为失败题追加机会，保留已通过题。更换输入、模型、采集代码或限制请用新目录。中断时未完成的尝试会保留在独立目录，续跑时重新采样。没有合格样本时退出码为 2。

- `train.jsonl` 每行含 Chat Completions 格式的 `messages` 和 `tools`。对 assistant 的工具调用和最终答案计算损失，屏蔽 system、user 与 tool。最终消息是含 answer 与 evidence 的 JSON 字符串。训练端须使用支持工具调用的聊天模板。
- `decisions.jsonl` 逐题记录结果。按顺序筛选 accepted 即可与训练行对应。题目目录下保存各次判定、harness 事件、SDK 日志和来源快照。教师的专用提示仅加入 API 请求，隐藏推理字段只在多轮请求内存中保留。只有 train.jsonl 用于训练。
- 检查正常结束、工具配对、退出码、截断、重复命令、SDK 成功状态、先搜索再抓取、答案匹配和引用。每条引文须至少 12 字符，同时逐字出现在所引页面和工具输出中。答案只做 Unicode、空白、大小写归一及显式别名匹配。检查可排除明显错误，无法证明每条引文逻辑上支持结论，也无法识别所有改写后的提示泄漏。
