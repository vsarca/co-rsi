---
title: 演进编排接口规约
author: zhangzhongteng
author_email: zhangzhongteng1@huawei.com
type: S
id: S-21-orchestration
modules:
- orchestration
files:
- src/corsi/orchestration/configuration.py
- library/common/orchestrators/default.py
- library/common/orchestrators/composite.py
- src/corsi/orchestration/runtime.py
- src/corsi/orchestration/search.py
- src/corsi/orchestration/operators.py
- library/algorithms/gepa/orchestrator.py
- library/algorithms/skillopt/orchestrator.py
- library/algorithms/skillopt/config.py
- library/common/orchestrators/multi_candidate.py
- library/algorithms/opro/orchestrator.py
- library/algorithms/ace/orchestrator.py
- library/algorithms/ahe/orchestrator.py
- library/algorithms/ahe/operators/optimize/ahe_liteagent_mutator.py
- library/common/orchestrators/artifact_group.py
- tests/system_tests/library/common/orchestrators/test_artifact_group.py
- src/corsi/kernel/scheduling.py
- src/corsi/orchestration/recipe.py
- src/corsi/run/native_methods.py
- src/corsi/run/hotfix.py
- src/corsi/kernel/hotfix.py
---


# 演进编排接口规约

编排层负责算法流程，运行入口负责执行与持久化。本规约定义编排入口、受管调用和版本采用，实施证据见[实施记录（当前设计）](../designs/D-20261105-run-entry/design.md)。

## 1 当前入口与职责

编排入口为 run(ctx)。OrchestrationContext 提供独立的 config、operators、runtime 和初始 root。Kernel 取得运行锁并恢复初始化事实后，只调用已装配的编排绑定；算法名称到入口模块的对应关系由 Library 的 `orchestrators.BUILTINS` 声明，框架按同一入口契约加载、准备和绑定实现。默认流程、multi_candidate 和 population 在各自编排入口执行正式基线初始化，ACE/AHE 按各自任务流初始化。

当前 runtime 是 Kernel 能力的适配入口，暴露尝试开始、终态读取、停止检查、算子调用、候选记录、Gate 证据确认、失败记录、经验记录及结束能力。默认编排不直接读写 Archive 或 Journal。population 已由 PopulationOrchestrator 通过同一 runtime 推进；multi_candidate 由 MultiCandidateOrchestrator 调用各阶段，ACE、AHE 分别由 ACEOrchestrator、AHEOrchestrator 实现 run(ctx)，直接从上下文取得配置、runtime 和 root，并通过 runtime 调用算子。

RSI Lab 是这些正式记录的管理消费者，读取、展示与控制边界由 [RSI Lab S-33](S-33-run-control.md) 维护。Lab 恢复提交原框架入口，不自行重放算子、合并调用结果或补写终止证明；已保存调用结果与框架恢复检查保持同一来源。

### 1.1 框架与内置实现

`src/corsi/orchestration/` 仅保存 context、runtime、operators、assembly 和公共 configuration。`assembly.load(use)` 加载 Library 声明的入口模块，`assemble(use, config)` 创建编排实例并绑定上下文。入口模块导出 `Orchestrator`、`normalize_config(config)` 及 `prepare(config, **requirements)`；prepare 返回规范配置、运行身份、评估额度和是否需要逐任务版本分数，框架保存这些通用要求。入口用 `configurable_operators` 声明调用的可配置阶段，用 `fixed_operators` 提供方法固定引用。默认声明六个阶段。编排入口可用 required_training_splits 声明搜索所需题集，缺省为 Train 和 Validation。编排入口可用 `validate_recipe` 校验算法配置。有效绑定的解析与冻结由 [S-11](S-11-recipe-assembly.md) 管理。

通用编排位于 `library/common/orchestrators/`。GEPA、ACE、AHE、RRSI 和 OPRO 在 `library/algorithms/` 各自维护编排、配置、算法策略和唯一默认 Recipe。Recipe 的 population 入口绑定 GEPA。领域专用策略随领域或场景维护。

ACE 经验编号、去重、计数与 ADD 校验由 ACE Optimize 实现；共用格式解析由 `library/algorithms/ace/operators/_shared/ace/playbook.py` 维护。AHE Optimize 提取回复、过滤新运行文件、解析并保存规范 manifest；字段无法解析时记录 ahe-declined 并返回原文件，无修改保持 no_change。AHEManifestFilter 先执行 ResourceGuard，再用实际 Diff 核对声明路径。JiuwenSwarm 源码 Filter 在身份提示探测前执行同一项核对。自定义 Filter 接受候选后，AHE 编排器也在候选 Train 派发前核对声明和已提交 Diff。缺失、额外、重复和非法路径记录 rejected_filter。存在实际变更时，空 changes 同样形成拒绝。AHE Gate 对照预测与实际成绩输出归因，继续保留所有完成评估的编辑；Gate 与 Debugger 复用框架 task_scores。父本已存在的运行文件修改及删除不能被交付过滤隐藏。执行、持久化与恢复继续由框架负责。算法适配原则见[三层协作（当前设计）](../designs/D-20261116-orchestration/design.md)。

内置 LiteAgent Optimize 在无实际改动时通过 `ahe-declined.attempt_reason` 区分清单未声明改动、编辑轮次用尽、清单无效和清单与交付不符。清单未声明改动时，终态附上有长度限制的编辑器说明。编排仅将 `attempt_reason` 用于本次 `no_change` 终态，下轮诊断使用原有 `problem` 反馈。旧归档和未提供 `attempt_reason` 的 Optimize 继续用 `problem` 作为终态原因。

可选 `validate_loop(config, loop)` 在 Recipe 规范化后检查算法与运行轮数的组合约束。

编排对象可选实现 `recover(ctx)`，在最终结果复用或新调用前投影已提交的算法决议；该钩子替代通用终态经验恢复。没有该钩子的编排器继续使用既有恢复路径。RRSI 据此只投影已提交轮次，保持未决议 sibling 的经验隔离。

## 2 状态与恢复约束

默认尝试标识继续使用 `attempt-{index}`。已存在终态时，编排读取该终态，恢复历史与可选版本，不重新执行尝试。新尝试开始前检查停止条件；已开始尝试沿用底座的执行和截止时间检查。

调用失败与预算耗尽保持原有区分。可归属于尝试的执行、评估、算子输出或 Scope 错误记录为尝试失败；预算耗尽结束运行。状态未知的执行异常继续向调用方传播，不被转为普通失败。只有 promoted 终态将候选加入默认算法的可选版本集合。

通用 ResourceGuard 比较初始版本、当前父本和以 promoted 或 rejected_gate 结束的历史候选。多候选编排按槽位顺序加入本轮已通过 Filter 的兄弟候选。恢复跳过终态槽位时，从其已提交的 Filter 裁决恢复相同参考对象。默认、多候选和制品组编排提交轮次检查点时保存历史参考快照。制品组按角色引用历史，分支运行可以从自身归档读取这些快照。OPRO 将初始版本及已完成的 Train 评分纳入跨轮参考，同轮还比较已通过 Filter 的候选。GEPA 使用编排给出的种群。AHE 按顺序保存及比较初始版本和保留的已评估候选，包含低分候选。

## 3 算子调用与执行边界

默认六步的顺序由 `DefaultOrchestrator.attempt` 编排，各步骤使用 `runtime.call`。Rollout 绑定封装任务计划、执行或复用以及结果校验，向编排返回评估报告。Kernel 保留阶段执行、工作区、计量和持久化底座。算法配置校验、轮次停止和最终版本选择由对应编排器维护。Kernel 执行实验的 Token、费用和时间限制。

算子业务契约以 [S-01](S-01-operator-contracts.md) 为当前实现依据，执行恢复以 [S-07](S-07-kernel-runtime.md) 和 [S-10](S-10-managed-execution.md) 为准。

### 3.1 受管调用的输入

call 的签名为 `call(operator, *, stage_input, key, adapt_inputs=None, run_state=None)`，map 为 `map(operator, *, inputs, keys, batch_key=None, max_concurrency=None)`。stage_input 是阶段绑定校验的字典；每次调用均包含 attempt 和算子 ctx。相同 attempt 可安排多个不同 key 的同类调用。下表列出内置绑定所需的业务字段；框架根据角色适配到 S-01 的算子方法。

`run_state` 仅用于 Optimize 与 Diagnose。编排器持有某些在步骤之间共享且运行中持续变化的状态（例如一个步骤的 Agent 读取、另一个步骤同时写入的研究数据库）时，在 `call` 或 `submit_call` 传入处理该状态的可调用对象，它接收并返回 JSON 对象。`runtime.search(name, initial, *, run_state=None)` 的 `run_state` 按调用请求的逻辑键返回该调用的处理函数或 None，`call_for_decision` 同样接受 `run_state`。算子以 `ctx.run_state(request)` 在调用进行中读取或更新该状态，同一步骤的多个线程可同时发送请求。算子等待答复，所以一次更新对之后作答的所有请求可见。协调器在每次调度时作答。处理函数与请求都不属于调用身份或搜索日志，也不重放：恢复时复用已提交结果的调用不再发送请求，重新执行的调用重新发送，恢复的搜索流重新取得处理函数。因此需要跨恢复保留的状态必须能从已提交事实重建：更新运行状态的算子同时在结果中返回这些更新，由编排器重放该结果时再次应用，或随搜索决策的 `state` 一并提交。可调用对象抛出的异常以 `{"error": ...}` 返回给算子，不使运行失败。是否传入 `run_state` 记入执行请求：恢复已派发但未提交的调用时，必须与首次派发同样传入或不传，否则按执行身份冲突处置。搜索流的 `run_state` 因此对同一逻辑键始终作同样的选择。

| 角色 | stage_input 的业务字段 | 返回值 |
| --- | --- | --- |
| select | versions、history | Selection |
| rollout | parent、tasks、cached | 已执行或复用的 Train 报告 |
| diagnose | parent、report | DiagnosisReport，保留 findings 集合 |
| optimize | parent、diagnosis、history | snapshot_id 与实际 diff；无修改时 snapshot_id 为 None |
| filter | parent、mutation、report、history | Decision |
| gate | child_report、parent_report | Decision |

`rollout_input(attempt, parent, ctx, key=None)` 可从已有基线构造任务与冻结缓存；重复 Rollout 使用独立 key 保存缓存。Rollout 默认按调用 key 分配独立评估身份，原六步位置保留旧评估名以支持恢复。显式 evaluation_id 用于编排指定的复用或任务流。

`stage_input.inputs` 为本次调用显式提供的具名数据，`stage_input.artifacts` 为具名的 `ArtifactRef(call_key, name)`。逻辑调用身份保存原始引用。绑定层只从同一运行的成功终态及其实际成功执行读取源产物，核对阶段可见性和内容摘要。消费前解析结构化 JSON。编排器可指定受管输入适配，保留原产物引用并向 Worker 交付需要的字段。缺失、损坏、阶段或候选关联错误进入调用失败。Filter 与 Gate 引用 Optimize 产物时，生产调用的候选须与输入一致。Train Diagnose 可读来自完整 Train Gate 输入的证据。消费者恢复沿用原生产键，成功终态可直接复用。公开给算子的字段及能力见 [S-01](S-01-operator-contracts.md)。

Kernel 使用受管调用绑定的具体 Diagnose 或 Optimize。Diagnose 的报告对应当前父本的 Train 评测。指令方法限制当前步骤可见的历史与经验，OPRO 将可比历史作为轮输入传给确定性的 Diagnose。可见产物沿用本节的来源校验。框架按绑定的 Worker 执行请求并保存回执及失败证据。

Optimize 通过候选工作区接口写入独立副本。框架按冻结的 `workspace.max_operations` 逐次计算写入、删除并应用资源校验，阶段成功后提交一份候选快照和真实 diff。操作失败或资源校验拒绝时，未提交的修改不进入候选树。策略的编辑预算由具体算子解释，ACE 的 ADD 条目计数独立于工作区操作数。

## 4 验证入口

`tests/system_tests/kernel/test_kernel_runtime.py` 与 `tests/system_tests/kernel/recovery/test_kernel_runtime.py` 从实际 Kernel 入口检查六步执行、终态复用、进程中断恢复、运行锁、超时、计量和晋升提交。这些用例同时检查 Kernel 到默认编排的接线，具体运行结果维护在实施记录。

## 5 受管调用身份与批量结果

OrchestrationRuntime 已提供 call、map、load_state 和 save_state。BoundOperator 绑定阶段、输入适配及结果校验，供内置编排调用既有算子接口。

call 在执行前检查尝试已开始，并保存调用标识、输入及实现身份。同一标识对应不同输入时报冲突，已提交结果可复用。输入字典的键顺序不影响身份，列表顺序、元组和模型类型仍参与身份比较。map 按冻结计划调度并按输入顺序返回 CallResult（默认并发度为 1）；普通执行或输出错误保存在对应结果中，并记录独立调用的失败事实，预算及运行级异常继续传播。批量长度不匹配、重复标识及保留前缀标识在执行前拒绝。每次 Optimize 按逻辑调用键创建独立工作区，至多返回一个候选；内容相同的候选可以拥有相同快照身份，调用与工作区仍相互独立。

save_state 以独立键保存状态，读取返回反序列化内容；同一键不同内容拒绝。新的进度使用新键，不能覆盖已有推进决定。调用与角色在候选树中的投影见 [S-04](S-04-version-records.md)。行为验证入口为 tests/unit_tests/orchestration/test_call_contracts.py。


## 6 默认流程的验证与采用

Gate 调用返回判定，不直接记录晋升。默认编排根据判定请求结束尝试，runtime 核对判定与已保存 Validation 结果一致，并核对评估报告中的父本与候选身份。接受时记录 promoted，拒绝时记录 rejected_gate，两者均保存评估引用。population 使用相同证据检查，接受时记录 admitted，在全部迭代结束后独立选择并晋升最终版本。ACE/AHE 的学习更新见第 9 节。


finish_attempt 只接受无修改、拒绝或失败状态。retain_update 核对已记录的候选修改及通过的 Filter 后保存学习更新；提供训练判定时，还核对已记录判定、报告完整性、可比性和父子关联。版本激活、最终晋升及 finish_selected 要求版本为初始根或具有已记录的保留决定，不能仅凭候选快照存在就提交。正式 Gate 后的准入须满足第 10 节的证据检查。

## 7 Population 编排

PopulationOrchestrator 在新轮开始前比较累计 Train/Val 计划评测项与生效的 `max_metric_calls`。阈值可省略，由任务规模、重复次数和迭代上限推导，并归档为 `effective_max_metric_calls`。阈值达到时以 `metric_budget` 停止，已开始轮次可以完成。完美父本批次结束该轮。已有 admitted 终态用于恢复候选池。最终选择按主指标方向比较，同分保留最早版本。

标准 `library/algorithms/gepa/recipe.yaml` 与 SearchQA/HotpotQA 场景使用 `GEPAMinibatchGuard`。Select 成功后登记本轮父本，编排提供已保留种群作为 Filter 的参照版本。受管 Filter 先比较优化对象的最终值，通过后复用父本报告并评测同批候选。快筛通过后安排正式 Gate。

新路径的调用键为 attempt-N:filter，内部评估使用 attempt-N:probe:<请求摘要>，评估及用量独立持久化并通过候选、attempt 和任务条件关联。内部探测受首次固定的 Filter 阶段截止时间约束，重试和恢复不刷新期限，已提交探测结果不重执行。快筛结果与报告的业务规则见 [S-08 §3.10](S-08-basic-operators.md#310-gepa-与-train-小批量快筛)。


## 8 多候选与 OPRO 编排

`default` 每轮处理一个候选。`multi_candidate` 每轮共享父本和 Select、Rollout、Diagnose。编排按 `candidate_count` 串行调用 Optimize，候选分别执行 Filter 和正式 Gate。通过 Filter 后由公共 `gate_reports` 读取 `loop.candidate_train`。设为 `true` 时，在 Validation 前执行候选 Train 评估，评估键为 `<attempt>:candidate-train`。缺省或设为 `false` 时跳过候选 Train 评估。恢复复用已归档的评估。一个候选的失败独立记录，下一轮才使用本轮接纳的版本。编排和受管执行分别保存轮次、调用结果与评估，首次 Select 前冻结包括版本摘要在内的输入。同轮新增的 Validation 不改变已提交 Select 的身份。旧 `batch` 入口随原版本恢复。

### 8.1 OPRO

编排从初始快照的 Scope 解析并冻结 UTF-8 文件路径及全文，Target 在执行每个候选时消费这些文件。初始评估使用完整 Train，并以其报告作为 Diagnose 父本证据。所有候选均从初始快照创建，使用相同的评估条件。每轮以稳定的 Diagnose 键冻结历史与公开示例，独立 Optimize 调用共享该结果。Filter 与历史及同轮已通过 Filter 的候选比较完整文本集合。

框架核对通过 Filter 的候选、完整 Train 报告和当前评估条件，保存 `evaluated` 终态及报告引用。编排将所有可比报告交给最终选择，按 Benchmark 主指标方向取最优，同分取提交最早的版本。选择依据包含初始结果，保存在 `selected_version` 与 `selected_evaluation`。每轮搜索只使用 Train。独立 Test 读取归档中的选中版本，Test 结果不参与选版。预算在完整 Train 报告提交时耗尽，已评分候选仍参与选版。OPRO 轮末分支继承原 Scope 与评估条件。旧 OPRO 冻结运行需使用原版本恢复。

## 9 ACE 与 AHE 编排

ACE 登记当时的 current，调用 Rollout、Diagnose、Optimize、Filter。正式 ACE 绑定直接执行 ACEPlaybookReflector、ACEPlaybookUpdater 和 ACEPlaybookGuard。首次 Rollout 交付原任务评估，后续评估使用原诊断调用提交的反思。tally 与 curate 独立启动，引用同一份最后反思，并各自从当时的 current 修改。Filter 通过时保留并激活，在线交付最后学习版本，离线交付验证最佳版本。

AHE 从同一个 Optimize 清单提取声明路径交给 Filter，Gate 读取完整清单。AHE 登记当时的 current，调用 Rollout、Diagnose、Optimize、Filter 和固定的 `AHEAttributionGate`。Rollout 复用与 current 关联的完整 Train 报告。Filter 检查候选，通过后使用相同任务与条件评测，并由 Gate 引用 Optimize 的 `ahe-manifest` 发布 `ahe-attribution`。下一轮引用同一生产调用及其清单和归因，结合有界的回滚材料与近期失败诊断。完成可比评测的有效候选成为 current。默认在正常结束时交付 current，deadline 按已完成的 Train 评测选择最佳版本。

AHE 在初始完整 Train 报告提交后，以及每个有效候选完成评测、归因并激活后判断达标。主指标 `maximize` 时取当前值 ≥ `target_score`，`minimize` 时取当前值 ≤ `target_score`，阈值沿用 Benchmark 声明的单位。基线达标时结束且没有尝试，最后允许的候选达标时终态也记录 `target_score`。这一判断复用已保存的完整报告。

启用 `select_on_validation` 的 AHE 在正常搜索结束后，用同一 Validation 切分评估初始快照和各个已完成 Train 评估的不同保留快照。初始报告必须完整，各报告条件须一致。不完整的候选报告单列，预算或截止时间中断选版时不发布 Test 候选。按主指标排序，平分按保留顺序优先，初始快照同分优先。选版记录与评估使用稳定键，恢复复用已提交结果。

`target_score` 仅表示整轮停止条件。逐题判定由 Benchmark 的任务标签或分值编码定义。现行 AHE Gate 将非失败计分记录中的单题主指标正分解释为通过，因此其修复与风险归因要求 Benchmark 使用兼容的逐题编码。对于错误率或耗时等连续指标，聚合阈值本身不提供逐题通过标签。


## 10 正式判定与快筛边界

候选快筛只有 Filter 路径，TrainProbe 是受限训练评估能力，不作为独立算子角色。Population 不再显式安排候选 probe 或附加训练 Gate；配置拒绝行为见 [S-11](S-11-recipe-assembly.md)。旧 probe_gate 角色、TrainGainGate 和独立调用键不保留执行或迁移入口。

Filter 通过后才安排正式 Gate，快筛本身不准入或晋升。结束正式验证时，runtime 检查记录角色为 gate，父子报告与该调用输入一致，且用途为 val。报告还必须与当前运行的已记录评估一致；manual evaluation 不能作为演进采用证据。即使将 Filter 结果写入形式上相同的调用键，也不能将其作为正式采用证据。


## 11 运行记录兼容依赖

恢复通过 [S-22 运行记录格式与恢复入口](S-22-run-record-migration.md) 验证运行目录，并按冻结绑定和调用身份继续执行。

## 12 冻结批次与完整调用终态

map(operator, *, inputs, keys, batch_key=None, max_concurrency=None) 在执行前冻结有序调用 key、业务输入身份、阶段/角色、实现身份、有效调用并发及 input_order 汇总方式。显式 batch_key 在运行内标识同一计划；省略时根据有序 keys 生成兼容标识。重复提交同一计划允许复用；同一批次标识下改变输入、顺序、实现或有效并发时报身份冲突。批次覆盖为正整数，只降低 run 级 max_operator_calls 上限。调用与执行额度配置归 S-07，执行额度口径归 S-10。

### 12.1 调用终态与后处理

每个逻辑调用先核对原输入及实现，再读取 call:<key>:terminal。成功终态保存反序列化所需的最终值；失败终态保存结构化错误类别、原因及适用的执行结果或 Scope 违规细节。Runtime 重建原错误对象，不重新调用算子、重复执行后处理或再次消耗恢复次数。预算、取消、记录故障和执行状态未知属于运行控制或基础设施异常，不冻结为业务失败。

BoundOperator.complete 是逻辑调用的一部分。算子阶段结果已经保存但后处理尚未完成时，复用阶段输出并继续同一 evaluation_id 的逐项恢复；后处理完成后才保存调用终态。call_result 正式事实引用该终态产物，阶段与角色保存在 metadata，不能与 stage_result 混为同一个完成边界。按 stage 查询保持阶段事实的既有语义，算法历史不直接读取调用终态和管理轨迹。

### 12.2 调度与兼容

map 在完成时立即保存单项结果，其他项继续推进，返回顺序始终与冻结计划一致。新格式 call 和 map 共用 Coordinator 路径；旧运行按保存的格式版本保持串行兼容，不接受新批次参数升级旧计划。真实验收入口为 tests/unit_tests/kernel/test_durable_concurrency.py 与 tests/unit_tests/kernel/test_durable_concurrency_recovery.py，覆盖错序完成、两层额度、批次中断、Rollout 后处理、预算、取消、固定 deadline 与结束未知。

批次完成后，batch:<batch_key>:result 只保存有序调用 key 与状态，不复制每项业务结果，也不计算或保存批次耗时投影。已有批次结果中的历史时间字段保持原样读取，恢复仅核对 key 与状态。正式调用和执行事实保留原时间；统计口径与展示留待后续设计。

### 12.3 异步句柄

- `submit_call` 和 `submit_evaluation` 在当前格式的运行中排队并立即返回句柄。调用和评测沿用各自的稳定标识、输入核对、归档记录和停止约束。同一逻辑标识已有执行在途时，重叠执行报身份冲突。`submit_call` 与 `call` 一样接受 `run_state`，规则见 3.1。
- `wait_any(handles)` 接受当前运行中的非空句柄集合，驱动调度器，返回集合内最先被确认完成的一个句柄。编排器从待处理集合移除已处理的句柄。`handle.result()` 在完成后返回 `CallResult`。算子业务失败保存在 `CallResult.error`，设施和预算异常由 `result()` 抛出。
- `cancel(handle)` 返回是否接受了新的取消请求。未派发的物理执行可撤销。已启动执行通过监督器取消，并等待现有执行路径归档结果和用量。取消与自然完成竞争时，先产生的物理结果仍可归档。取消终态的 `result()` 抛出 `CancelledError`。终止确认失败时由 `result()` 抛出执行异常。
- 句柄、完成交付顺序和取消请求只在当前进程中有效。发布运行终态前须等待在途句柄结束。同步 `map` 继续按输入顺序返回。

### 12.4 恢复搜索决策

- `runtime.search(name, initial, *, run_state=None)` 冻结根请求及其顺序。恢复使用相同根请求。一个流内的工作键唯一，后继请求保留类型、输入和逻辑键，由现有受管接口执行。`run_state` 不属于流的身份，按 3.1 为各调用请求取得处理函数。
- `search.wait_completed()` 先记录当前实际交付的完成集合及其顺序，再返回结果。恢复同一次未提交的决策时，只交付这个集合，后续完成的活跃工作留给下一次决定。
- `search.commit(state=..., successors=..., cancel=...)` 在同一条记录中提交当前交付的全部键、算法状态、后继请求与放弃的待处理键。决策编号单调增加。恢复跳过已提交的决策计算，按原身份派发或核对后继。
- `search.call_for_decision(child_key, ...)` 以流、决策序号和子键标识受管调用。已提交的子调用结果可以复用。启动后的中断仍按执行结束证明、重试资格和剩余期限处置。它同样接受 `run_state`。
- 放弃只适用于尚未消费的待处理请求。迟到结果保留原执行计量，之后的完成交付排除该请求。`search.drain_cancelled()` 在结束前等待取消的结算，并传播执行终态确认失败。

## 13 方法终态和最终选择

完成判据以可完整读取的报告和 `selected_version` 为前提。`attempt_limit`、`evaluation_only` 适用标准入口；方法正常搜索终态由冻结的编排解释。GEPA 接受 `epoch_limit` 或 `metric_budget`，ACE 接受 `stream_finished`，AHE 接受 `max_steps` 或 `target_score`。预算保护停止和取消不视为正常完成。已有选中版本的 deadline 终态可在允许的入口触发最终审计，原停止原因仍保留。最终审计、可比报告和冻结迁移从正式选择事实出发，各自核对其条件。 [当前终态判定](../../../src/corsi/run/native_methods.py) · [CLI](S-12-unified-cli.md#310-experiment-执行模式与最终留出)

### 13.1 生成记录与正式评测依据

- `record_candidate` 的 `parent` 必须是候选快照的编辑基线，并与尝试已登记的父本一致。`additional_sources` 使用已记录的生成尝试 ID，`reference_evaluations` 使用当前运行非手工 Train 评测 ID。一个尝试的重复提交必须保留原快照与原声明。
- 顶层编排通过 `commit_candidate_decision` 提交一项候选裁决。候选必须来自同一尝试已成功提交且通过 Scope 校验的 Optimize，并已有生成记录。算法声明状态、原因、具名挂载、候选侧评测及独立参照。挂载目标必须已有生成记录。重复提交必须与冻结裁决一致。
- 搜索证据可使用冻结任务集中的 Train 子集或完整 Validation，由同一运行的受管评测提供。框架验证已提交的计划、逐项结果、聚合和归档摘要。候选侧必须匹配该尝试及候选，参照侧必须评测其他版本。手工评测及封存 Test 不能进入裁决。编排的评测与报告读取入口封存 Test。
- `finish_candidate_search` 只接受已有算法裁决的输出尝试，所选评测须属于被选尝试的候选侧证据。顶层编排决定哪些状态或关系可进入搜索输出，结果以 `selected_search` 公布，无需增加正式 Gate 晋升。
- 默认 Gate、Validation 排名及显式 `finish_selected(..., selected_evaluation=...)` 核对正式报告的版本、split、完整任务及内容身份、重复、评分条件和逐项聚合。Train 正式选择和 Train 比较按对应完整 Train 条件核对。ArtifactGroup 用冻结的座次任务全集校验成对评测。
- 允许算法依自身策略提交已保留的版本。提交时未提供正式选优评测的，结果保留其算法选择事实。生成记录的参考评测不能充当正式裁决依据。

## 14 群体产物编排

`artifact_group` 每轮冻结父阵容、种子和初始角色顺序的全部循环座位。编排器为每道 Val 任务和每个座位顺序创建衍生任务，设置 `public_input.optimization_group={seed,order,round}` 和 `Task.seed`，把计划绑定到 `Task.content_id`。Target 按计划执行，Benchmark 按任务声明计分。缺少 Val 任务或父阵容未取得完整且逐题已评分的报告时，本轮无法进行候选对比。

编排器用受管 `runtime.map` 安排角色 Optimize，输入同一个父阵容和各自的角色任务及历史。候选并发度受角色数、`optimization_workers` 及框架并发额度约束。每个返回的候选先校验角色文件范围，再交给 Filter。通过后，只替换本角色并沿用相同的父本对手、种子和座位计划做 Val。评价不完整或存在未评分任务时记录拒绝，跳过 Gate。其余候选交给 Gate 比较两个报告，框架提交每个角色的裁决与评估引用。 [角色输入和 Gate 契约](S-08-basic-operators.md#通用产物策略与任务知识)

失败、无变化、Filter 拒绝或 Gate 未接受的角色保留父本。全部角色取得终态后，编排器请求组合接受的修改并发布本轮保留阵容。该组合是下一轮的唯一父本。正式报告按各角色取其正式对照结果，组合快照本身不产出一个额外的全局评价。恢复沿同一轮键读取冻结计划、已完成调用、评价和正式裁决。已有轮末记录时直接复用发布的阵容。 `loop.max_attempts` 规定最多执行的群体轮数，独立时限与预算仍由框架检查。 [实现](../../../library/common/orchestrators/artifact_group.py) · [同计划评价、独立晋升与中断恢复](../../../tests/system_tests/library/common/orchestrators/test_artifact_group.py)

### 11.2 调度与兼容

批次完成后，batch:<batch_key>:result 只保存有序调用 key 与状态，不复制每项业务结果，也不计算或保存批次耗时投影。已有批次结果中的历史时间字段保持原样读取，恢复仅核对 key 与状态。正式调用和执行事实保留原时间；统计口径与展示留待后续设计。

## 六步并行 tree_exploration

Select 先选有潜力的多个父本并冻结理由，Rollout 完成后由一次受管 Diagnose 调用联合比较全部父本，再以 map 执行 Optimize 和 Filter，默认四路；所有交付与初筛结束后才统一 evaluate_many 和逐分支 Gate，最后调用底座 commit_evolution_round。各分支拥有独立父本、上下文和稳定阶段 key。实现/Filter 的局部分支失败不阻断其他分支；任一父本缺少 Rollout 或联合诊断失败时，本轮不发起实现。预算与不确定执行保持原内核语义。保留的探索池与最终选中分离。

PreparedRun.evolution_tree、runtime.evolution_tree、历史 query(kind=tree) 和 read_report.evolution_tree 暴露底座同一公开树投影；旧单线流程无需切换编排即可读取。历史查询保留阶段开始时冻结的事件范围。


## 批量 Rollout 与诊断返修

树探索先通过 defer_evaluation 收齐 RolloutPlan，再用 evaluate_many 执行计划中的公开 Train 任务，供一次联合诊断。最终 Gate 之前统一提交每个分支的 parent-val/candidate-val 请求，并用相同 dispatch_group 标注对照关系。具体卡号策略归 Benchmark，框架处理分波与稳定身份。

联合诊断的调度校验拒绝后，允许一次修复调用（稳定 diagnosis-repair-1 key），输入完整父本上下文、错误和原交付。原交付只从已完成 worker、因 InvalidOperatorOutput 被拒绝的 Diagnose 调用读取；执行失败或无原交付不进入返修。第二次校验失败则本轮不实现。各调用独立记录用量；分支来源指向最终成功的调用。

## 15 轮末状态与分支导入

Orchestrator 在本轮裁决完成后声明轮末。Checkpoint 模块以归档事件发布轮末清单，导入时校验选择身份和依赖内容，再发布独立的 Recipe 运行目录。新运行保存来源、确定性规划所需的游标和依赖，框架维护本次开始后的执行与计量。

default、multi_candidate 和 population 保存有序候选池及尝试历史。population 额外继承算法评测预算进度。artifact_group 保存当前阵容、各角色历史及群体轮次结果。ACE 保存学习版本、最佳版本和流式评分，AHE 保存当前版本、参考评分、拒绝及归因证据，RRSI 保存 incumbent、校准、测量轨迹、尝试序号和搜索反馈。OPRO 保存有序的完整 Train 报告及其快照，轮末分支要求相同评估条件。evaluation 提供根候选，无演进轮末。

`tree_exploration` 在正式轮裁决后发布 checkpoint。清单携带有序完整 frontier、选中版本、已提交候选谱系及尝试历史。谱系保留无变化和失败分支，供下一轮 Select 计算访问、收益和停滞。frontier 最近的正式 Validation 与可复用 Train 报告随分支导入，Rollout 继续按冻结的种子和绝对轮号生成计划。旧轮内在途调用继续由原运行的稳定键恢复。轮末分支保持原评测条件，需改变条件时可选择候选并从首轮开始。 [归档事件](S-04-version-records.md#历史选择与轮末提交)

分支导入器用当前 Target、Benchmark 和固定任务生成评测条件，再逐份比较原报告。预览、创建和运行复用同一个条件生成逻辑。报告条件变化时保留旧评分及其来源，续接只补齐下一轮候选池缺失的 Validation。Benchmark 无法消费旧准备结果时，目标分支重新准备。运行装配再次核对已导入评分，要求导入后的条件保持一致。

## 16 轮间组件配置修订

最近一次修订日期：2026-12-03。

`corsi hotfix --output RUN --patch PATCH.yaml` 和 `corsi.run.hotfix.submit` 验证并追加修订；省略补丁时查询记录。RUN 接受 Experiment 根目录或直接 Recipe 目录。补丁仅开放装配后 Recipe 的 orchestrator.operators、worker、workers.<role> 和 loop 资源字段。不能增删角色或替换算法固定阶段；参数递归合并，指定新实现时替换完整绑定。明文凭据、数据集、Target、Scope、评分协议与价格表变更被拒绝。expected_revision 防止并发覆盖；无效补丁不发布请求。

运行进程在最外层业务轮次通过 runtime.rounds 固定水位，然后检查停止条件和派发。同轮分支共用配置；轮内恢复使用 Journal 中完整修订快照，不消费后来提交的请求。旧归档已有该轮 attempt_started 而无配置绑定时，先用原配置完成该轮。冻结 Recipe/run 身份保持不变；请求在独立 hotfix 目录发布，Archive 仍由运行进程单写。

变化角色获得新的 component_revision、component_state_dir 和修订内 component_step；未修改角色延续状态，回滚也创建新状态目录。初始执行提供 revision=0 的目录，但不将这些新增字段加入旧调用的公开身份；已开始调用继续用已保存参数。内置连续会话随修订隔离，自定义状态需使用受管目录。共享 Worker 调整只影响共享消费者，显式按角色绑定保持不变；独立本地 Broker 环境只传给对应子进程，不修改 Target 连接。

loop 开放 max_attempts、stage_timeout、stage_overrides、max_retries、total_timeout、concurrency、budget.token_limit 和 budget.cost_limit。累计用量不清零，总时间以原 started_at 计算，已派发调用截止时间不改。显式扩展轮次时 EpochBatchSampler 延续原随机序列；修改采样器时重启局部计划。算法自身停止条件继续生效。终态运行拒绝修订，审计和手工评估只恢复已生效配置；报告增加 hotfix_rounds/hotfix_revisions。

旧配置无需新增字段；旧实现须保持可加载，不支持同名源码在线覆盖。RSI Lab 尚无热修复编辑界面。详见[使用指南](../../../docs/zh/how-to/hotfix-run.md)。


轮间资源修订只有确实扩大初始 max_attempts 时才允许 epoch 采样超出原容量；普通运行、降低或恢复原上限继续执行 num_epochs 校验。GEPA 显式 limit=None 保持无上限，仍受已声明的评测预算约束。Worker 修订继承 connection 的 offline 策略；外置 Broker 在能力和预算校验后继续使用，已固定本地 Broker 的角色与外部连接冲突时拒绝，不能由缓存跳过来源检查。

## SkillOpt 双时间尺度编排

`skillopt` 只观察并编辑 `skills/` 文本资源，要求非空 Train 和 Validation。采用原版默认 patch 路径：epoch 从 1 编号，按 `seed + epoch * 1000` 洗牌；先分成功与失败，再分别按批次种子及其加 1 洗牌切反思小批次。默认 cosine 编辑预算，支持 constant、linear、autonomous。提案按来源分层合并、失败优先，需要时排序至预算内；完整校验后才写入。非法、空或不变补丁不安排候选 Validation。

快速候选通过 Filter 后，以完整 Validation 与真实父本可比报告执行严格 Gate，同分拒绝。第二个完整 epoch 起，按 `seed + epoch * 2000` 洗牌抽取相同 Train，比较前一 epoch 结束版本与当前快速更新结束版本。慢指导只更新已有 Skill 的保护区域。`slow_update_gate_with_selection` 默认 false，无条件保留通过 Filter 的慢指导作为 current；true 时先过严格 Gate。current 与 Validation-best 分开保存；正常结束时为未验证的最终慢版本补做 Validation，交付验证最佳版本。预算或取消阻止终评时保留已验证最佳。原版慢更新后的旧分数缓存不冒充新快照报告，下一次 Gate 重评真实父本。

元经验独立开关，供反思、合并、排序使用，生成下一份时提供旧元经验，不进入 Target。epoch 步骤缓冲记录接受/拒绝步骤、训练失败模式及被拒补丁的 Validation 前后分数，新 epoch 清空。SearchQA 可显式开启 Train 参考答案反馈；Validation 逐题事实和 Test 不进入优化者。

`loop.max_attempts` 和方法 `max_steps` 限制快速训练批次；在上限处完成的 epoch 仍可执行慢阶段，未完成的 epoch 不执行。阶段和评估使用稳定键。轮末携带 current、best、对应 Validation 引用、前一 epoch 版本、元经验和步骤缓冲，恢复复用已完成调用。分支复制两种版本及所需报告，要求方法配置、Scope 和评分条件不变。旧 `skillopt_fast` 策略与专属类已移除，旧配置不再接受，也不自动映射到新方法。旧运行使用原版本环境恢复，新实验使用 `skillopt` 和独立输出目录。实现位于 `library/algorithms/skillopt/`，配置见[支持清单](../../../docs/zh/reference/supported-components.md)。

SkillOpt 的配置、分组、调度、补丁与反馈边界由 `tests/unit_tests/library/algorithms/skillopt/test_skillopt.py` 验证；`tests/system_tests/library/algorithms/skillopt/test_skillopt_runtime.py` 从正式 Recipe 验证严格准入、步骤缓冲、当前/最佳版本分离、调用复用及来源离线后的分支继续。SearchQA 的 Train 参考答案开关与 Validation/Test 隔离由 `tests/unit_tests/adapters/benchmarks/searchqa/test_searchqa_scenario.py` 验证。

## Composite 阶段编排

`composite` 支持 `sequence`、`dag` 和 `agent_router`。每个阶段拥有独立的算子绑定、尝试预算和可选 Scope。阶段 Scope 只能收窄根 Scope，候选提交时同时核对两者。

阶段基线和 Gate 的父本验证可以引用运行基线或该快照晋升时的候选报告。复用要求快照一致、报告完整，且验证条件与运行基线一致。阶段记录保存原评估 ID，恢复时沿用该引用；已有独立评估记录的调用继续该评估。候选验证、训练和最终审计仍按各自的调用执行。

Recipe 冻结阶段算子的实现身份。阶段计划和完成记录使用稳定的步骤编号。恢复使用已保存的计划和阶段结果，沿用当时的输入快照、已执行尝试和交接版本。
