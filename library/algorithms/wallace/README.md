# Wallace

本目录是 Wallace（来自 agent-core 的 `feat/agent-proposer` 分支，内部 Harness 递归自我改进方法）在 CO-RSI 中的受管版本。Wallace 在 Harness 版本树上持续抽取节点：每次抽取（draw）选中一个派生源节点与一组重点任务，由带工具的提议 Agent 配合研究子 Agent 写出候选 Harness，再用 Train 逐题 episode 的通过集按间隔规则（gap rule）把候选放置为活节点或死节点；运行结束时由留出（held-out）检查在种子与通过集最大的若干活节点之间选出交付版本。

**所有演进决策仍由 Wallace 自己的模块作出**（树、WRS 抽取、三分诊断、间隔规则、放置、留出选优），实现原样复制在 [operators/_shared/wallace/](operators/_shared/wallace/)，仅重写模块导入路径。CO-RSI 改变的是这些步骤**怎样运行**（调度、计量、快照、恢复），而不是它们**决定什么**。

## 使用

提供以下两种接入方式。两者都要求：非空 `train` / `val` 切分；`evaluation.repetitions: 1`（一次评估即一个 episode，Wallace 自己按任务汇总）；Harness 的每个组件都必须是 editable 或 readonly（Wallace 读取整个 Harness，不允许对它隐藏文件）；`agent.worker.kind: llm`（算子自己运行带工具的 Agent，需要模型本身而不是 Harness Worker）；`loop.concurrency` 容纳并行的抽取与 episode（见 [`validate_loop`](config.py)）。

1. **单文件实验配置（推荐）**：在实验 YAML 中配置 `orchestrator.use: wallace` 与 `evolution.strategy: wallace`，完整 LiteAgent/SearchQA 对照示例见 [liteagent-searchqa-wallace.yaml](../../../examples/searchqa_harness/variants/liteagent-sampled/liteagent-searchqa-wallace.yaml)（抽样对照）与 [liteagent-searchqa-wallace-full.yaml](../../../examples/searchqa_harness/variants/liteagent-full/liteagent-searchqa-wallace-full.yaml)（全量，可演进 prompt/skill/tool/code/config 全部组件）。
2. **Recipe 组合**：将 [recipe.yaml](recipe.yaml) 合入完整 Recipe，按需覆盖 `orchestrator.config` 的 `branching` / `agent_proposer` / `research_subagent` 三个块；算子固定为 `wallace_digest`（Diagnose）、`wallace_agent_proposer`（Optimize）与 `wallace_placement`（Filter，由编排器固定绑定）。

模型配置：主 Agent、假设与解释调用使用 Worker 模型本身；可选地用 `agent.worker.models` 声明两个具名模型，`digester` 供摘要器使用、`research` 供研究子 Agent 使用，缺省时都复用 Worker 模型。Wallace 从不关闭推理，也不自带输出上限，因此 Worker 应配置 `max_tokens: null`（示例配置已如此）。

准备好 Python 环境、数据、Docker（框架镜像 `corsi-corsi:latest`）与模型环境变量（`OPENAI_API_KEY`、`OPENAI_BASE_URL`、`MODEL_NAME`、`WORKER_MODEL_NAME`，可在项目根目录 `.env` 或环境中配置）后，执行自检并启动运行：

```sh
corsi doctor --experiment examples/searchqa_harness/variants/liteagent-sampled/liteagent-searchqa-wallace.yaml --components
corsi run --config examples/searchqa_harness/variants/liteagent-sampled/liteagent-searchqa-wallace.yaml --output local_runs/searchqa/wallace --audit-final
```

运行中断后从原输出目录续跑（从最后一次已提交的搜索决策继续，已完成的调用与 episode 不重复执行、不重复扣费）：

```sh
corsi run --resume --output local_runs/searchqa/wallace --audit-final
```

结束后查看结构化报告：

```sh
corsi report --output local_runs/searchqa/wallace --format json
```

**成功与正常淘汰的判定**：运行成功时报告的 `selected_version` 非空；选中候选时 `selected_search` 给出该候选的尝试与作为依据的留出评估，选中种子时 `selected_version` 等于 `root_id`。每次抽取是一个尝试（`draw-<n>`），其终态含义为：`search_decided` 表示候选成为活节点并带完整证据提交决策；`rejected_filter` 表示候选被放置规则判为死节点；`no_change` 表示提议 Agent 没有写出新内容（含重复候选）；`failed` 表示该次抽取自身出错或缺少完整评估证据。这些都是正常演进淘汰，不是运行失败。结束原因取值为 `draw_limit`（抽取数用尽）、`episode_budget`（episode 预算用尽）、`stall_limit`（连续多次抽取没有新增活节点）与 `no_node_to_draw`（无可抽取节点）；运行结束不保证分数一定提升。

两个示例配置与同目录下其他方法的对照配置使用相同任务、切分、模型与预算，可直接用于公平对照。

## 核心机制

1. **种植种子**：根版本在每个 Train 任务上运行 `gap_rule.task_episodes` 次，得到它的逐题通过计数与通过集，成为树的种子。
2. **生长**：最多 `proposal_concurrency` 次抽取同时进行。每个空位做一次 WRS 抽取（按节点的潜力、攀升、子节点数、深度与失败任务数加权），选出派生源节点 B 与它的重点任务（B 失败任务的 1/`focus_split`，上限 `max_focus_tasks`）。一次抽取依次完成：Diagnose（把 B 在重点任务上的失败 episode 交给摘要器模型，生成写入研究数据库的摘要与假设）、Optimize（带工具的提议 Agent 在编辑面 `surfaces` 上写出候选 C，可派发研究子 Agent 查询研究数据库与历史节点）、测量 C（重点任务跑满 `task_episodes` 次，其余任务按三分诊断逐检查点判定是否继续，未取得测量结果的 episode 按 `rerun_limit` 重跑）、再次 Diagnose（把 C 自己的 episode 摘要写入研究数据库）。抽取按结束顺序逐个解析，每次解析后立即补位。
3. **放置**：间隔规则比较 C 与被比较节点的逐题通过计数（`gain_gap` 为增益/损失门限，`pass_threshold` 为通过门限）。能在派生源节点上取得增益的候选放在其下；否则向上寻找祖先；都不满足时交由 Blank-root 门限判定是否作为新谱系活节点（通过集净增至少 `blank_root_net_passes`），不通过则作为死节点入树。放置规则由 `wallace_placement` 这个 Filter 算子与编排器用同一套 Wallace 代码执行，两者结论不一致时运行直接报错。
4. **留出检查与选优**：种子与通过集最大的 `held_out_top_k` 个活节点，在全部 Validation 任务上各跑 `held_out_episodes` 轮，按留出通过率与（按 `held_out_training_weight` 折算的）训练增益之和选出结果版本。

## 与原实现（agent-core `feat/agent-proposer`）未完全对齐项

原实现自带的模型装载、进程池 episode 执行器、评测脚本与数据集装载由 CO-RSI 底座、Worker 适配器与 Benchmark 适配器承接。在演进算法核心部分，仅保留以下属于合法豁免的未对齐项，其余均已严格对齐：

| 未对齐的内容 | 豁免类别与原因 | 如果要对齐需要做的事情 |
| --- | --- | --- |
| **1. Train 任务参考答案的可见性由 Benchmark 决定** | **刻意不对齐（框架归属与隔离契约）**：原实现的摘要器总能看到每个 Train 任务的参考答案；在 CO-RSI 中，是否把参考答案作为 Train 公开反馈交给算子，是每个 Benchmark 自己的决定（`reference_answers`）。Wallace 的摘要器在任何 Benchmark 上都会使用它提供的参考答案，但不会绕过未提供它的 Benchmark。 | **Benchmark 补齐**：在目标 Benchmark 上提供 Train 参考答案作为公开反馈（SearchQA 的开关是 `benchmark.config.train_reference_feedback`，两个示例配置均已开启）。 |
| **2. 原实现自带的数据集与评测入口（`operators/_shared/wallace/benchmarks/`：OJBench、SWE-bench 等的日志清理规则与运行器）** | **独立数据集 / Benchmark 接入**：任务构造、评分协议与运行环境由 CO-RSI 的 Benchmark 适配器承接，该目录在 CO-RSI 上只作为摘要器的日志清理规则（`agent_proposer.log_rules`）使用。 | **Benchmark 补齐**：若要复现原实现在某个数据集上的实验，按 `corsi-adapter` 单独接入对应 `adapters/benchmarks/<domain>/` 并完成验收，再用 `log_rules` 指向该数据集的清理规则。 |

## 与原实现的其他合理适配说明

除上表外，以下属于向 CO-RSI 工程契约对齐、或修正原实现缺陷的合理适配，不属于能力缺失：

1. **推理始终开启、不设输出上限（修正原实现缺陷）**：原实现的模型装载器默认关闭推理（需 `rsi_keep_reasoning: true` 才保留），并对每次调用下发输出上限。本实现一律保留推理（`rsi_keep_reasoning` 不再有任何作用），且每次调用不自带 `reasoning` 与输出上限，由各模型自身配置决定。Wallace 的提议 Agent 依赖长推理与完整输出，关闭推理或截断输出会直接损坏候选质量。
2. **Agent 运行时为 CO-RSI 的 LiteAgent**：原实现在 agent-core 的 ReAct Agent 上叠加 DeepAgent 组件运行提议 Agent 与研究子 Agent。Agent 运行时属 agent-core 而非 Wallace，本实现改为在 CO-RSI 的 LiteAgent 上运行同一套提示词、工具面、轮次与重试策略（编辑工具、研究 SQL、读取节点 Harness、查询工具，以及最终轮与研究次数上限）。等价性按 Wallace 层面判定（同样的工具与提示词给出同样的决策），而非 Agent 逐 token 一致。
3. **运行循环、并发与断点续跑改为受管搜索**：原实现用自己的协程协调器、进程池 episode 执行器与 `tree_state.yaml` / `record.json` 续跑。本实现把整个运行表达为一条 `runtime.search` 流：每批完成的调用与 episode 构成一次已提交决策，其状态（树、研究数据库给入内容、未结抽取、episode 队列）保存在 journal 块中，续跑时恢复最后一次决策并继续，不重放已完成的工作。因此 `branching.episode_runner` 在 CO-RSI 上不起作用（episode 一律是 CO-RSI 的受管评估，沙箱与权限由底座强制），`branching.proposal_concurrency` 与 `branching.episode_workers` 需要 `loop.concurrency` 配额支撑。
4. **候选证据链与选版改为 CO-RSI 的搜索决策契约**：活节点的尝试保持开启，直到运行结束时以它自己完整的 Train episode 与留出轮次作为证据提交 `commit_candidate_decision`，再由 `finish_candidate_search` 发布选中版本及其留出证据；原实现只写自己的树状态文件。
5. **留出 episode 纳入计量**：原实现把留出检查的 episode 排除在运行账本与 episode 预算之外；在 CO-RSI 上它们是受管的 Validation 评估，计入运行计量与预算（`branching.episode_budget` 仍只统计 Train episode，与原实现一致）。
6. **模型来自 Recipe**：原实现按 `model_config_ref` 从自己的 YAML 装载模型；本实现使用 Recipe 的 Worker 模型与 `worker.models` 具名模型（`digester`、`research`），从而全部走 CO-RSI 的计量与预算。

## 关键配置项

`orchestrator.config` 顶层：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `metric` | 必填 | Benchmark 指标名；episode 在该指标 ≥ 1 时记为通过（Wallace 的通过判定） |
| `judge` | `""` | 评分方式，供摘要器说明：`script_based`、`llm_as_judge` 或留空 |
| `max_turns` | `null` | Target 的轮次上限，用于让摘要器判断 episode 是否用尽轮次 |
| `role` | `solver` | Harness 中 Target 的角色名 |

`branching`（树引擎，常用项）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `max_draws` | `loop.max_attempts` | 整个运行的抽取次数（未显式配置时取 `loop.max_attempts`） |
| `proposal_concurrency` | `4` | 同时进行的抽取数（需 `loop.concurrency` 配额） |
| `episode_workers` | `0` | 同时进行的 episode 数；`0` 为机器核数（需 `loop.concurrency` 配额） |
| `episode_budget` | `0` | 整个运行的 Train episode 预算；`0` 为不限 |
| `stall_draw_limit` | `24` | 连续多少次抽取没有新增活节点后停止生长；`0` 为不因此停止 |
| `focus_split` | `3.0` | 每次抽取取派生源节点失败任务的 1/Q 作为重点任务 |
| `max_focus_tasks` | `5` | 一次抽取的重点任务上限 |
| `gap_rule.task_episodes` | `4` | 每个任务的 episode 次数 |
| `gap_rule.pass_threshold` | `3` | 任务进入通过集所需的通过次数 |
| `gap_rule.gain_gap` | `2` | 判定增益/损失的通过次数差 |
| `blank_root_net_passes` | `2` | 新谱系活节点所需的通过集净增任务数（Blank-root 门限） |
| `require_gain` | `false` | 候选必须取得增益才能放在派生源节点之下 |
| `held_out_top_k` | `5` | 参加留出检查的活节点数（种子之外） |
| `held_out_episodes` | `4` | 留出检查中每个节点每个 Validation 任务的轮次 |
| `held_out_training_weight` | `0.25` | 留出选优中训练增益的折算权重（β，`0` 表示只看留出结果） |
| `rerun_limit` | `null` | 替换无测量结果 episode 的额外次数；`null` 为再给 `task_episodes` 次，`0` 为不重跑 |
| `random_seed` | `0` | WRS 抽取的随机种子 |
| `wrs.*` | 见 [wrs.py](operators/_shared/wallace/ingredient/wrs.py) | WRS 优先级权重（潜力、攀升、子节点数、深度、失败任务数） |

`agent_proposer`（摘要器与提议 Agent，常用项）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `surfaces` | prompt_section / skill / tool / rail | 允许候选修改的编辑面 |
| `max_iterations` | `60` | 一次抽取中主 Agent 的模型轮次上限（最后一轮无工具且必须回复） |
| `warning_turns` | `5` | 剩余多少带工具轮次时提示主 Agent 收尾；`0` 为不提示 |
| `max_research_calls` | `12` | 一次抽取可派发的研究子 Agent 上限 |
| `digester_concurrency` | `8` | 全运行同时在飞的摘要器模型调用上限 |
| `web_tools` | `true` | 主 Agent 是否具备联网检索工具 |
| `unsafe_code` | `false` | 允许候选中的工具/护栏/技能脚本读写文件、起进程与联网（如需复刻自带 shell 工具的 Harness） |
| `liteagent_check` | `""` | LiteAgent 包校验函数（CO-RSI 示例设为 `corsi.agents.liteagent.runner:validate_directory`） |
| `log_rules` | `()` | 摘要器清理日志所用的 Benchmark 规则，形如 `package.module:NAME` |
| `max_prompt_chars` / `max_item_chars` / `max_skill_chars` | `600000` / `12000` / `36000` | 提示词与单项内容的字符预算 |

`research_subagent`（研究子 Agent）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `max_iterations` | `20` | 一次研究任务的模型轮次上限 |
| `warning_turns` | `3` | 剩余多少带工具轮次时提示收尾 |
| `max_report_chars` | `4000` | 系统提示要求报告控制的长度 |
| `max_briefing_chars` | `200000` | 子 Agent 收到的简报字符上限 |

完整字段与取值校验见 [config.py](config.py)、[ingredient/config.py](operators/_shared/wallace/ingredient/config.py)、[proposer_core/config.py](operators/_shared/wallace/proposer_core/config.py) 与 [subagent_core/config.py](operators/_shared/wallace/subagent_core/config.py)；提议 Agent 的内部结构见 [proposer_core/README.md](operators/_shared/wallace/proposer_core/README.md)。
