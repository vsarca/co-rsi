---
title: 演进编排层与算子解耦设计
author: zhangzhongteng
author_email: zhangzhongteng1@huawei.com
type: D
id: D-20261116-orchestration
modules:
- orchestration
files:
- src/corsi/orchestration/runtime.py
- src/corsi/orchestration/search.py
- src/corsi/orchestration/operators.py
- library/common/orchestrators/default.py
- library/common/orchestrators/composite.py
- library/common/orchestrators/tree_exploration.py
- library/algorithms/gepa/orchestrator.py
- library/algorithms/skillopt/orchestrator.py
- library/algorithms/skillopt/config.py
- library/algorithms/opro/orchestrator.py
- library/algorithms/wallace/orchestrator.py
- library/algorithms/wallace/config.py
- src/corsi/kernel/execution/run_state.py
sources:
- id: D-20261116-1028-evolution-orchestrator
  author: zhangzhongteng
  author_email: zhangzhongteng1@huawei.com
  git_blob: 70943b74bdb6ccba2ca974a97d415c7544edc482
- id: D-20261125-1157-tree-parallel-exploration
  author: guoyork
  author_email: yongkang_guo@pku.edu.cn
  git_blob: cd02d7ff788feb9cebc66a40d5ed37c49bdc13de
- id: D-20261105-1718-operator-registry
  author: zhangzhongteng
  author_email: zhangzhongteng1@huawei.com
  git_blob: 8f7429af1ad31295d10fdc92a701863c4d9786f1
- id: D-20261112-1950-corsi-yaml-native-methods
  author: longyongliu
  author_email: longyongliu@huawei.com
  git_blob: 10795cc3123e8e919f6a6e1bebd4de7bb3e474a5
- id: D-20261120-1521-method-operator-contracts
  author: zhangzhongteng
  author_email: zhangzhongteng1@huawei.com
  git_blob: 1db55b3da2cfd99a7aa4413b4e2b1c4e3bd6a534
- id: F_20261125_1237_tree-parallel-exploration
  author: guoyork
  author_email: yongkang_guo@pku.edu.cn
  git_blob: 4e2af05122352e2af57303dd38fd0701df98e151
- id: F_20261126_1623_checkpoint-branch
  author: zhangzhongteng
  author_email: zhangzhongteng1@huawei.com
  git_blob: 1be1168f9dbf4ed1648b6c762d4fdca5fa14e68e
- id: B_20261117_1934_gepa-final-audit-budget
  author: longyongliu
  author_email: longyongliu@huawei.com
  git_blob: d1fe5172acf4f83ba331fdbee82a4ba594fef7b3
- id: B_20261117_1915_experiment-deadline-sealed
  author: guoyork
  author_email: yongkang_guo@pku.edu.cn
  git_blob: a47e9690b635bb56005b347372320adb7176fc9d
---

# 演进编排层与算子解耦设计

Orchestrator 安排演进步骤，Operator 执行阶段策略，框架通过受管调用绑定输入并提交结果。 [编排契约](../../specs/S-21-orchestration.md) · [算子接口](../../specs/S-01-operator-contracts.md)

[算子注册](../../specs/S-01-operator-contracts.md#8-算子注册与查询) · [Agentic 策略](../../specs/S-08-basic-operators.md#311-报告式-diagnose-与-agentic-optimize) · [编排终态](../../specs/S-21-orchestration.md#13-方法终态和最终选择)

## 代码入口

从仓库根目录定位本模块实现：

```text
.
├── src/corsi/orchestration/runtime.py
├── src/corsi/orchestration/search.py
├── src/corsi/orchestration/operators.py
├── library/common/orchestrators/default.py
├── library/common/orchestrators/tree_exploration.py
├── library/algorithms/gepa/orchestrator.py
└── library/algorithms/opro/orchestrator.py
```

## 六阶段、注册与证据交接

| 阶段 | 交付及消费者 |
| --- | --- |
| Select | 选定父本，供后续尝试与谱系记录使用。 |
| Rollout | 选择 Train 任务和复用范围，评估反馈供 Diagnose 使用。 |
| Diagnose | 产出问题、证据和建议，供 Optimize 使用。 |
| Optimize | 修改候选和提交方法声明，框架校验实际 Diff 并保存候选。 |
| Filter | 产出结构、重复或同批探测裁决，编排决定是否安排正式评估。 |
| Gate | 消费父子可比报告并作裁决，内核记录最终尝试和接受事实。 |

Recipe 指定算法入口与阶段绑定。Registry 按阶段解释短名，也接受显式模块与类。实际绑定参与冻结。替换策略可改变尝试路径与成本，Scope、计量、结束确认和提交继续由框架提供。 [配方](../../../../src/corsi/orchestration/recipe.py) · [注册](../../../../src/corsi/kernel/registry.py) · [默认策略](../../specs/S-08-basic-operators.md) · [注册契约](../../specs/S-01-operator-contracts.md#8-算子注册与查询)

默认策略以同一 Gate 主指标选择父本和比较候选，语法 Filter 先拦截结构错误，再支付正式评估成本。训练采样由 Rollout 声明，按案例可选全量、轮内批次或 EpochBatchSampler。文本 patch、Native Worker、Agentic 或连续会话是 Optimize 的不同实现，均通过同一候选工作区交付。

以 SearchQA 默认演进为例，Select 取得父本，Rollout 选择 Train 批次，Diagnose 据反馈定位问题，Optimize 编辑小范围文件。Filter 通过后编排请求 Gate 报告。某题判分重试读取原 Target 输出；进程随后中断时，编排以原 key 重进，用已提交的候选、筛选结果及评估继续，Gate 决策由框架保存后候选进入可选集合。 [案例配方](../../../../examples/searchqa_harness/searchqa.yaml) · [默认编排](../../../../library/common/orchestrators/default.py) · [评估](../D-20261105-evaluation/design.md) · [恢复](../D-20261105-kernel-runtime/design.md)

### 按完成交付的搜索

`runtime.search` 以算法指定的名称打开决策流。根请求、完成交付和编号决策保存在现有运行 Journal 中。交付记录引用执行或评测已经提交的结果，按调度器观察到的顺序保存逻辑键。算法在收到完成集合后计算新状态，可以用决策序号下的稳定子键调用既有受管算子。

一次决策同时提交已消费键、算法状态、后继请求和已放弃的键。提交后才准许后继进入调度。在恢复期间，编排层按决策顺序重建待处理集合，执行层按原身份核对物理调用。如果最近的交付尚未形成决策，编排层重放已记录的完成集合。已放弃工作的迟到结果仍通过原执行和评测路径归档、计量，决策流从待处理集合中移除这些键。

### 候选来源与正式选用

候选生成沿用 Optimize 的单一编辑基线。编排器登记实际采用的来源尝试，并用独立引用登记参考过的 Train 评测。相同快照内容可以出现在不同生成记录中。ArtifactGroup 合成记录关联实际应用的角色生成，角色仍各自保留通过 Gate 的评测引用。顶层编排可提交算法裁决，内核以已提交的 Optimize 对齐候选，并按冻结任务、计划与逐项事实核对评测。搜索关系保存在尝试终态，最终搜索选版单独引用其依据。重放比较已冻结的裁决，恢复按原调用键复用 Optimize 和评测。

运行时从冻结任务和评分配置构造正式比较条件，查验已归档报告和逐项聚合。默认选优只使用满足完整 Validation 条件的报告。ArtifactGroup 由冻结轮计划给出座次任务，OPRO 使用完整 Train。剪枝、组装和扩展规则继续由算法维护。

## 原生方法与交付

| 方法 | 现有通用装配 |
| --- | --- |
| GEPA | Population 维护种群、选择父本与反思批次。同批探测由 Filter 执行，正式 Gate 负责种群准入。 |
| ACE | ACE 编排组织任务流、反思、重试和 playbook 更新，最终版本随在线或离线模式选取。 |
| SkillOpt | 对齐原版默认 patch 路径，按 epoch 洗牌 Train，成功／失败分别组成反思小批次，cosine 编辑预算。快速更新严格 Validation 准入，慢指导默认无条件注入 current，可配置先做 Gate；保存 current 与 Validation-best，最终交付 best。epoch 步骤缓冲、元经验、两种版本及评估引用随轮末状态保存。 |
| OPRO | 通用原生入口选择 Batch，按候选数组织提案，历史优质指令作为提案依据。历史研究另有共享父本、Train 历史最优和同分保留较早版本的规则，配方应明确所用流程。 |
| AHE | 从 current 的 Train 证据诊断，编辑器可提交修改预测，归因 Gate 用父子报告解释逐题变化。现有通用流程交付正常结束时的 current；历史研究提出对保留版本作 selection-dev 最终选优。 |
| Wallace | Wallace 编排持有搜索树、研究数据库与各节点 Harness，按 WRS 抽取派生节点与焦点题，逐题 Train 评测供分流与放置使用。搜索结束后在留出题上从种子与前 K 个节点中选出交付版本。 |

[方法装配](../../../../src/corsi/run/native_methods.py) · [方法实现](../../../../library/README.md) · [研究条件](../../../../docs/research/harness-method-comparison/README.md)

## GEPA、ACE、AHE 与 Wallace 的方法设计

方法专项确认了两个公共决定。尝试在 Rollout 前登记父本，首个调用失败时仍可定位谱系。跨调用证据绑定同一运行中已成功提交的生产调用、具名产物及内容身份。绑定层校验来源、可见性和完整性，方法解释字段并分别处理缺失、损坏和无有效修改。

| 方法 | 已确认的取舍 | 实际执行 |
| --- | --- | --- |
| GEPA | 对装配选中的全部参数比较最终值，区分缺失与空值。先去重，再让通过的候选做同批探测。算法阈值在新轮开始前判断。 | Select 产生父本，Population 先登记它。默认 Filter 比较新候选与已入种群版本，重复候选跳过 Probe。探测通过后，正式评估交给 Gate 决定种群准入。编排器按累计评测次数决定是否再开轮，框架继续执行独立的 Token、费用和时间限制。 |
| ACE | 以 current 为编辑入口，允许同一份反思驱动连续的计数与修订。 | 编排器登记 current；Diagnose 把反思、条目标记和证据写成结构化产物。tally 用 V0 的反思更新 V0 得到 V1；需要 curate 时，原产物仍作证据，编辑目标改为 V1。两步按各自父本与调用键恢复，通过 Filter 的更新成为 current。 |
| AHE | 固定归因 Gate，标准路径 Filter 校验声明修改范围。用可比的完整 Train 报告归因，允许 MIXED 的有效候选继续演进。 | 执行时先登记 current，Optimize 交付 `ahe-manifest`。编排器将声明路径交给 Filter，并在评估前核对清单与实际 Diff，确保归因和回滚证据覆盖候选改动。固定 Gate 读取父子报告和清单，发布 `ahe-attribution`。编排器保存清单与归因的生产键，下轮 Diagnose 通过它们取回证据，并结合逐题结果继续诊断。 |
| Wallace | 移植既有算法，树、WRS、分流、间隔规则、放置与留出选取均调用 Wallace 自己的模块，CO-RSI 只改变步骤的执行方式。改写 Agent 在标准 LiteAgent 上运行，与其他方法可比；不托管 Wallace 引擎。 | 每次抽取是以派生节点为父本的尝试 `draw-<n>`：Diagnose `wallace_digest` 写摘要与假设，Optimize `wallace_agent_proposer` 由带研究子 Agent 的改写 Agent 写出候选，各题 Episode 作为单题 Train 评测提交，固定 Filter `wallace_placement` 按间隔规则判定活节点或死节点。编排器以一个托管搜索（`runtime.search`）并发推进多个抽取：每次决策接收已完成的工作，推进等待它的步骤，再把树、Episode 账本、计数、研究数据库收到的行和各未结抽取的进度作为状态，与这些步骤请求的工作一并提交；状态按内容分块记录，未变的块不重复写入。恢复时从最后提交的决策继续，不重放。共享状态经 `run_state` 供算子读取，恢复时由提交的状态重建。摘要器与研究子 Agent 可分别使用 `worker.models.digester` 与 `worker.models.research`。 |

显式阶段配置及固定 Gate 的解析和冻结见第 4 类。合并交付已覆盖正式入口、结构化交接和中断恢复；部署中的 WorkSwarm、独立 JiuwenSwarm 环境及真实模型的完整方法链路仍待补验。历史冻结运行需要匹配的实施身份。 [阶段绑定](../D-20261105-recipe-assembly/design.md) · [编排契约](../../specs/S-21-orchestration.md#9-ace-与-ahe-编排) · [专项评审](design.md) · [实施与验证](../D-20261105-operator-library/design.md)

启用 Validation 选版时，AHE 编排器保留 Train 的激活链，在搜索正常结束后通过受管评估比较初始版本与保留候选，再提交晋升。稳定的候选评估键与选版记录用于恢复，最终 Test 消费晋升后选中的版本。

选版提交前，已提交但不完整的候选 Validation 可通过内核显式接续。内核先验证旧执行已经退出并完成清理，再持久化同一逻辑评估到新评估 ID 的绑定。评估器仅执行未评分项，接续报告携带实际评估 ID 和来源记录。AHE 重用原搜索历史及其余已完成的报告，并按既有可比条件与选版规则消费接续结果。 [评估身份与接续](../../specs/S-05-evaluation-engine.md#21-评估身份与可比条件) · [运行恢复入口](../../specs/S-07-kernel-runtime.md#47-尝试终态运行停止与审计)

## 通用产物的单体与群体编排

单体沿用默认编排，由任务提供知识、目标和评价规则，由通用算子诊断或修改产物。群体选择 `artifact_group`，因为每个角色需要独立生成候选、同条件评价并作晋升判断，轮末才形成一个可交给下一轮的完整阵容。角色目标和可编辑文件由任务声明，底座用 Scope 限定实际写入。

1. 编排器从冻结任务读取角色，记录本轮父阵容、种子和循环座位顺序，用该计划取得父本 Val 基线。
2. 编排器安排角色并行调用单角色 Optimize。各角色读取同一父阵容并提交自己的候选。开启持久会话时，每个角色沿用自己的会话。
3. 编排器逐角色检查候选并替换该角色，保留其他父本对手。Target 执行同一计划，Benchmark 返回任务指标。Gate 消费可比的父子报告，按任务指定指标裁决该角色是否晋升。
4. 框架提交各角色终态。编排器等齐后组合已接受的变更，未晋升角色沿用父本。下一轮读取发布的阵容；中断恢复复用冻结计划、已完成调用和评价。

Tetris 以角色排名和存活时间为比较指标，训练方向和比赛评价在案例维护。轮数、并发和时限从案例 Recipe 读取。 [Tetris Recipe](../../../../examples/tetris_group/recipe.yaml) · [算子名称](../../specs/S-01-operator-contracts.md#8-算子注册与查询) · [角色算子](../../specs/S-08-basic-operators.md#通用产物策略与任务知识) · [群体编排](../../specs/S-21-orchestration.md#14-群体产物编排) · [专项设计](../D-20261105-operator-library/design.md)


## 行为契约与经验

- [演进编排接口规约](../../specs/S-21-orchestration.md)
- [算子扩展、注册与阶段能力规约](../../specs/S-01-operator-contracts.md)


## 搜索停止与最终审计

方法搜索终态、正式选择和最终留出是不同事实。只有已完整评估并正式选中的版本才能进入最终审计；搜索次数或方法局部测量额度不能误作留出阶段的额度。独立最终评估仍受其执行时限及共享模型预算、取消条件约束，不能为完成报告重置已用预算。当前方法终态见 [S-21](../../specs/S-21-orchestration.md)，入口见 [S-12](../../specs/S-12-unified-cli.md)。

已提交的不完整 Test 通过显式审计接续补评。内核按已选版本核对来源与新评估身份，评估层核对冻结条件和原有评分证据，并在新评估下补齐未评分项。优化终态、原审计和接续审计各自有可追溯记录。接续契约见 [S-05](../../specs/S-05-evaluation-engine.md) 与 [S-07](../../specs/S-07-kernel-runtime.md)。

默认串行编排可显式接续活动轮次中已结束但覆盖不完整的 Train。内核为原逻辑评估持久化新的执行身份，原采样计划和 Rollout 调用身份继续作为阶段输入与终态的依据。评估层复用原有评分并补齐缺题。编排读取接续后的完整 Train，再执行当轮 Diagnose。源评估、接续评估、旧失败用量和新调用均可独立核验。

## 来源与署名

原署名与原文 Git blob 保存在 frontmatter 的 `sources`；可用 `git show <git_blob>` 读取。历史验证不作为本次验证结果。

| 来源 | 原作者 | 原邮箱 |
| --- | --- | --- |
| `D-20261116-1028-evolution-orchestrator` | zhangzhongteng | zhangzhongteng1@huawei.com |
| `D-20261125-1157-tree-parallel-exploration` | guoyork | yongkang_guo@pku.edu.cn |
| `D-20261105-1718-operator-registry` | zhangzhongteng | zhangzhongteng1@huawei.com |
| `D-20261112-1950-corsi-yaml-native-methods` | longyongliu | longyongliu@huawei.com |
| `D-20261120-1521-method-operator-contracts` | zhangzhongteng | zhangzhongteng1@huawei.com |
| `F_20261125_1237_tree-parallel-exploration` | guoyork | yongkang_guo@pku.edu.cn |
| `F_20261126_1623_checkpoint-branch` | zhangzhongteng | zhangzhongteng1@huawei.com |
| `B_20261117_1934_gepa-final-audit-budget` | longyongliu | longyongliu@huawei.com |
| `B_20261117_1915_experiment-deadline-sealed` | guoyork | yongkang_guo@pku.edu.cn |


## 轮间配置修订

运行入口验证算子、Worker 与资源补丁，内核在最外层业务轮次固定修订水位；编排器通过 runtime.rounds 进入该边界。同轮分支和轮内恢复沿用已提交组合，只有变化角色创建新状态目录；累计预算、原开始时间和已派发截止时间保持原语义。当前行为由 [S-21](../../specs/S-21-orchestration.md#16-轮间组件配置修订) 规定，状态身份与迁移取舍见 [N-20261203](../../notes/N-20261203-component-hotfix.md)。

## Composite 的阶段交接

Composite 为每次阶段调用创建 ScopedRuntime。阶段策略继续使用通用算子和评估接口，ScopedRuntime 负责限定可见文件和算子角色，并为调用键加上阶段实例标识。Composite 在阶段结束时选定交接快照，并把可用的 Train 诊断交给下一阶段。内核管理候选提交和恢复。

## 编排器持有的运行状态

有些方法在步骤之间共享运行中持续变化的状态，例如一个步骤的 Agent 读取研究数据库，另一个步骤同时向其中写入。状态由编排器持有，编排器在 `runtime.call`、`submit_call` 或搜索流传入处理函数，Optimize 与 Diagnose 在调用进行中以 `ctx.run_state(request)` 读取或更新。请求与答复沿用 history 和 probe 的方式，以文件形式放在执行目录，协调器每次调度时作答。请求不进入调用身份，也不重放，因此复用已提交结果的调用不再发送请求。需要跨恢复保留的状态由算子在结果中一并返回，由编排器重放结果时重建，或随搜索决策提交。当前行为由 [S-21](../../specs/S-21-orchestration.md) 规定。
