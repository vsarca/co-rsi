# Harness 演进方法比较

在同一任务与评分协议下，比较组件演进、GEPA、ACE、OPRO、AHE 和 Wallace 对 Test 表现、失败数和模型用量的影响。每份 YAML 是一个独立条件，数据来源、模型环境变量、编辑范围和预算均在文件内。

## 1 选择同一组条件

[LiteAgent SearchQA SkillOpt](../../../examples/searchqa_harness/variants/liteagent-sampled/liteagent-searchqa-skillopt.yaml)：只演进 Skill，2 个 epoch、每批 8 题、最多 8 个快速批次，在第二个完整 epoch 结束后执行慢速／元更新。它使用本组抽样题池与评分协议，显式开启 Train 参考答案反馈；训练反馈、编辑范围与指令方法不同，比较时应单独记录，不能仅按相同题池认定实验条件等价。[方法说明](../../../library/algorithms/skillopt/README.md)

[LiteAgent SearchQA Wallace](../../../examples/searchqa_harness/variants/liteagent-sampled/liteagent-searchqa-wallace.yaml) 与[全量版本](../../../examples/searchqa_harness/variants/liteagent-full/liteagent-searchqa-wallace-full.yaml)：设置在 `orchestrator.config`（其 `orchestrating.yaml` 的 branching、agent_proposer、research_subagent 三块），`loop.max_attempts` 为抽取次数，Validation 用作其留出检查。算子自行运行带工具的 Agent，Worker 为模型本身（`agent.worker.kind: llm`）；它读取整个 Harness，不可编辑的组件设为只读而非隐藏。抽样配方只编辑提示词，全量配方开放五类资源，与 AHE 相同需要受信模型网关。两份配方与 SkillOpt 一样显式开启 Train 参考答案反馈，比较时应单独记录。[方法实现](../../../library/algorithms/wallace/orchestrator.py)

| 对照 | 配方 |
| --- | --- |
| SearchQA | [方法变体与配对基线](../../../examples/searchqa_harness/README.md#方法变体与配对基线)包含 LiteAgent 抽样、LiteAgent 全量和 JiuwenSwarm 抽样三组，并说明 JiuwenSwarm 仅编辑提示词的对照。 |

同组方法使用相同的初始 Harness、Target 模型及执行预算、数据版本、题目成员和评分协议。记录每种方法的 Worker、可编辑范围和搜索预算。要为其他条件补独立基线，可复制同一条件的 YAML，保留 Target、初始资源、Benchmark 和评估设置，使用零次尝试、`training: null`、`mode: baseline`。

SearchQA 的 `-full` 配方使用已发布的完整题池。抽样和全量各组使用各自的基线。

## FlashRSI 对照与可比性

下表给出当前可运行的 SearchQA 条件及历史固定成员条件。比较成绩时先匹配同组输入。

| 条件 | 当前入口 | 可比较的范围 |
| --- | --- | --- |
| 发布题池抽样 | 上表的 SearchQA 抽样条件 | 按输入 manifest 核对同组抽样成员与顺序。 |
| SearchQA 完整发布题池 | 官方案例的 LiteAgent 全量组 | 使用 skillopt2000 与 skillopt_hard_f1。OPRO 当前配置为 3 轮、每轮 4 个候选，AHE 为 3 步、debugger 最多 8 题，交付按当前通用编排。 |
| FlashRSI 固定成员 | 已退役的 SearchQA、HotpotQA 固定组件配方及冻结迁移 | 固定源集为 100 Train、50 Gate、300 Test。SearchQA 用 text_em_f1，HotpotQA 用 hotpot_answer_em_f1。迁移的 NQ、TriviaQA、MuSiQue 只有 Test，分别为 75、75、30 题。该组结果属于历史实验条件。 |

### 历史基线与主表对照

早期基线先采用 supplied-context、无工具的对照，随后改用可追溯的 SearchQA initial-test 条件。历史决定采用参考指令和初始 Skill、10 轮、16384 输出 Token 上限、300 秒、high reasoning、1 次模型重试，启用受隔离的任务文件工具和模型出口；后续实际试跑经确认由参考 deepseek-v4-flash 改用 DeepSeek-V4.1-Flash-1017。六个基准复用运行条件，各自维护题面和评分。SearchQA 的 SkillOpt Hard/F1、固定包文本 EM/F1 和 HotpotQA 的 answer EM/F1 属于各自协议，HotpotQA 主表的 Joint F1 仍缺少可核对的同口径证据。初始无工具试跑、后续带工具批次、模型替代和当前配方应分别记账。

主表对齐专项取 FlashRSI cbba2e081108ae98dad0477d147a36c1499086df 的实验 YAML 与公开版本链，数据使用 gxh_experiment 中 b464e6931189d5da74bd644fc564fed54faf4823 的固定包，manifest SHA256 为 14a81c76d302c66aa786f44da48f01f9b0cba8e1419d631b2526b1959c7735c5。以配方、manifest 和归档核对实际输入，保留原始文件字节及顺序。公开历史缺完整 Worker 初始目录、模型会话及逐单元格 Test 证据；导出的演进末态不能当种子，报告比较需列出差异。 配方取自上游 `examples/experiments/{method}-miniagent-{benchmark}.yaml`，版本链取自 `docs/public/experiment-data/{searchqa,hotpotqa}/{gepa,ace,opro,ahe}.json`。其中 OPRO 的父本按原始 `parent_id` 核对。

| 方法 | 历史研究采用的对齐口径 |
| --- | --- |
| GEPA | 1 epoch、反思批次 3、跳过满分、Pareto、不合并，证据上限 24000，seed 42；提案使用直接文本，额度按实际题池推导。该固定集计 1954 搜索题次，300 道 Sealed 题独立审计。 |
| ACE | offline、1 epoch、batch 1、eval 每 100 步、反思 3、curator 频率 1、playbook 预算 8000、编辑预算 4、证据上限 24000；用周期验证选择交付版本。 |
| OPRO | 5 轮 × 4 条文本候选，同轮共享当前 Train 最佳父本；history 20、threshold 0.1、few-shot 3、证据上限 24000、seed 42。空提案或重复提案保留原终态，同分保留较早版本，按完整且可比的 Train 历史选择交付。 |
| AHE | 最多 5 步，目标分 1，启用 debugger、最多 10 题、证据上限 30000；允许在声明的五类资源内增删，初始与合法保留版本按 selection-dev 对齐目的做独立 Gate 选优。 |

历史 SearchQA ACE/OPRO/AHE 的 Target 上限是 16384/300 秒、Worker 是 32768/600 秒；SearchQA GEPA 及 HotpotQA 四方法分别是 32768/600 秒、65536/900 秒。两角色的模型及实际授权限额分别记载，工具轮数与请求计量分开。具体参数以拟复现的实验配置和原始依据为准，当前 -full 文件的参数见 YAML。方法的通用阶段、产物与选择规则见编排设计。 [编排设计](../../../.agents/agent-docs/designs/D-20261116-orchestration/design.md)

复现仓内条件时，从上表选择数据与方法，按下文准备、预检并运行，保留冻结配置、数据计划、初始快照、模型标识、预算与评分协议。 [历史迁移配方和数据](../../zh/how-to/manage-runs.md#历史迁移配方和数据)

## 2 装配并运行

Jiuwen 抽样使用 32/16/32 和 seed 42，当前配方保留题集与候选额度：component为batch8/4次，GEPA为1 epoch/reflection3/最多11次，ACE为1 epoch/batch8，OPRO为4轮×4候选并使用完整Train32评分，AHE为4步/debugger8/已有LiteAgent编辑器30轮。普通Worker输出32768/600秒，AHE编辑阶段为1200秒；Target输出16384/300秒/10轮/11次HTTP。模型引用`MODEL_NAME`、`WORKER_MODEL_NAME`，累计Token/费用限额为null。prompt/skill/config是当前真实加载范围，不开放tool/code。

这些YAML已迁入schema3，直接声明远程当前编排与算子；不恢复旧方法包装器。历史批次验证针对其冻结代码与镜像，新合并版本须重建镜像并使用新输出目录；不能将旧结果直接称为新版本真实验证。

在仓库根目录配置模型并启动本机 Docker。按 [SearchQA 运行命令](../../../examples/searchqa_harness/README.md#方法变体与配对基线)选择同组基线和方法配置。 [环境准备](../../zh/how-to/install.md#从源码安装)

运行前执行 `uv run corsi agent plan --config FILE` 查看答题 Harness、演进 Worker 和各自镜像。用 `uv run corsi doctor --experiment FILE --components` 核对组件与运行环境。JiuwenSwarm AHE 使用 LiteAgent 编辑，每步按数据计划的顺序评测完整 Train，debugger 单独限制诊断题数。要使用已安装的本机 Worker，可将 `agent.worker.container_image` 设为 `null`，并为外部 Worker 指定 `agent.worker.environment`。 [JiuwenSwarm 自检](../../../examples/hello_world/README.md#选择运行时)

可替换为同组gepa/ace/opro/ahe配置，各保留独立输出目录。公开镜像为`corsi-jiuwenswarm:latest`；严格复现时固定镜像标签或摘要，并同步Broker许可。已有缓存可增加`--offline --dataset-cache <本机题库缓存目录>`。基线`evaluate`仅评Test；零次尝试的`run`仍包含Validation baseline。

### HotpotQA 源码子树演进

这份配方使用 `jiuwenswarm-source` 做题，使用 LiteAgent 编辑声明的 Python 子树、系统提示词和 Skill，最多演进两轮。

1. 在 Linux 控制器准备源码环境。将实际路径填入配方副本的 `agent.target.source_environment`。使用本机 Broker 时，配方声明的源码产物目录会自动只读挂载。 [JiuwenSwarm 源码环境](../../../docs/zh/how-to/install.md#jiuwenswarm-源码与-worker)
2. 按 `benchmark.config.splits` 提供 HotpotQA JSONL。相对路径从配方副本所在目录解析。默认切分是 32 Train、16 Validation 和 32 Test。更换数据时同步更新计数及相关采样额度。 [JSONL 格式](../../../docs/zh/tutorial/01-first-evolution.md#使用自己的问答数据)
3. 对配方副本执行 `corsi doctor --experiment FILE --components`，再运行 `corsi run --config FILE --output local_runs/hotpotqa-ahe --audit-final`。

### 2.1 历史数据源

旧固定包与 FlashRSI 发布题池的活动配方已退役。历史发布题池来自 `RUC-NLPIR/FlashRSI@8e226b748e648d4e001cf247f255cfb9eb752292`。各数据集来源、校验值与切分记录见 `9084a0fa:src/corsi/adapters/benchmarks/context_qa/assets/sources.json`。保留每组原题面、成员和顺序时，使用产生记录的原版本。新实验由作者准备切分文件并选择评分协议。 [输入格式与迁移说明](../../zh/tutorial/01-first-evolution.md#使用自己的问答数据)

## 3 比较结果

打开每次运行的 `README.md`，确认 Test 已完成，再比较最终分数、失败数和已知 Token。`changes.md` 展示选中版本改动。用镜像内的 `python -m corsi.reports.verify_experiment_pair` 核验基线和候选的配对条件。 [冻结迁移操作指南](../../zh/how-to/manage-runs.md#评估冻结-harness-的迁移)

当前 OPRO 条件在相同完整 Train 计划上评估初始文本和候选。最终 Test 比较采用 Train 最佳文本，既往实验仍按其归档中的编排与评测条件解释。

运行以下命令把配对核对结果写入候选目录的 `reports/pair-audit.json`。 [配对检查工具](../../../src/corsi/reports/verify_experiment_pair.py)

```sh
uv run python -m corsi.reports.verify_experiment_pair \
  --baseline local_runs/searchqa/baseline \
  --candidate local_runs/searchqa/ace --require-complete
```
