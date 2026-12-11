---
title: 算子扩展、注册与阶段能力规约
author: zhangzhongteng
author_email: zhangzhongteng1@huawei.com
type: S
id: S-01-operator-contracts
modules:
- orchestration
files:
- src/corsi/contracts/interfaces.py
- src/corsi/contracts/models.py
- src/corsi/contracts/validation.py
- src/corsi/kernel/registry.py
- library/common/orchestrators/__init__.py
- tests/unit_tests/kernel/test_registry.py
---


# 算子扩展、注册与阶段能力规约

模块机制与相邻边界见[Design](../designs/D-20261116-orchestration/design.md)。

本规约面向六步算子的实现者与调用方，定义业务输入、阶段能力、输出和校验责任。算子实现具体方法，Orchestrator 安排算法流程，内核协调执行，底座维护文件、评估及正式状态。

## 1. 范围与适用条件

六个扩展入口分别承担父本选择、Train 观察计划、诊断、候选修改、前置检查和接纳决策。算子可以调用模型或执行检查；可用操作取决于本阶段提供的能力。

父本与候选的文件行为见 [快照规约](S-02-snapshot-management.md)，访问权限见 [Scope 规约](S-03-surface-permissions.md)。评估报告见 [评估规约](S-05-evaluation-engine.md)，运行推进与终态见 [编排规约](S-07-kernel-runtime.md)。这些规则由各自规约维护。

## 2. 对象、能力与不变量

业务类型由 [models.py](../../../src/corsi/contracts/models.py) 定义，接口与阶段能力由 [interfaces.py](../../../src/corsi/contracts/interfaces.py) 定义。可选版本与可读历史分别提供：前者限定 Select 的选择，后者可以包含失败尝试。

`ctx` 携带调用标识、配置及阶段能力。它不默认提供全局工作区或完整评估器。文件视图与评估反馈分别由 Scope 和评估用途限定，能力提供方负责执行相应检查。

- **I-1** 返回的父本、任务和复用引用须属于本次提供的可选范围。
- **I-2** 只有 Optimize 获得候选写入能力；其他阶段消费只读文件视图。
- **I-3** 返回值经结构与语义校验后才能被后续步骤消费。
- **I-4** 算子返回策略结果，正式成绩、快照和版本资格由对应底座维护。

## 3. 六步接口契约

所有入口的精确签名以接口定义为准。以下说明各调用的输入含义、输出和交接条件；通用校验规则集中在第 4 节。

### 3.1 Select 与 Rollout

`select(versions, history, ctx)` 在单线流程返回 Selection，多父本流程返回 ParentSelection；父本须属于 `versions`。可读历史中的失败记录或不可选版本不会扩大可选集合。

`plan_rollout(parent, train_tasks, cached_results, ctx)` 返回 RolloutPlan，声明 Train 任务或复用请求。底座校验任务、结果引用与当前父本的关联后执行计划；算子不直接发起正式 Validation 或 Test 评估。Orchestrator 通过 runtime.call 调用 Rollout 时，执行服务封装计划与执行，直接返回报告。

输入摘要与缓存引用遵循以下约束：

- **版本摘要：**`VersionSummary` 包含正式汇总 `metrics`、`metric_definitions` 和 `conditions_id`，不含逐题 Validation 数据。无法测得完整成本时，不提供可用于成本策略的汇总。
- **缓存复用：**`CachedRollout` 携带允许的 Train 报告。`reuse_result_id` 只允许整批任务集合完全匹配，不能引用整份报告代表其子集。

### 3.2 Diagnose 与 Optimize

`diagnose(parent, rollout, ctx)` 接收父本的 ScopeView 和本次 Train 反馈，返回 DiagnosisReport。字段 `summary` 保存非空摘要文本，可使用 Markdown。归档解码兼容旧字段 `summary_markdown`。可以按所注入的能力开展分析，输出应保留后续修改需要的诊断及证据关联。

`optimize(candidate, diagnosis, ctx)` 接收 CandidateWorkspace 与诊断，返回 `None`。文件操作通过候选能力完成，实际变化由快照模块确定；无需返回修改文件清单。一次受管 Optimize 调用使用独立工作区，产生零个或一个候选，多候选由编排安排多次调用。文件读取、写入、删除及新增路径授权遵循快照与 Scope 规约。

诊断字段与修改历史的可见范围分别如下：

- **诊断结果。** `DiagnosisReport.findings` 默认空元组，`plan` 是默认为 `None` 的可选文本。具体 Optimize 决定是否需要计划及其格式。
- **计划格式声明。** 扩展 Diagnose 用类属性 `provided_plan_formats` 声明成功时保证交付的版本化格式。依赖计划的 Optimize 用类属性 `required_plan_format` 声明一个必需格式。组件检查拒绝所选 Diagnose 未声明该格式的配方。普通算子可沿用默认空声明。运行时仍由具体 Optimize 校验实际计划及绑定。
- **诊断证据：**`DiagnosticFinding` 区分 `observation`、`hypothesis`、`task_ids`、`paths`、`components` 与 `insufficient_evidence`。任务及文件引用必须属于本轮允许输入，结构化诊断不扩大 Scope。
- **修改历史：**`OptimizeContext.history` 只提供尝试身份、父子快照、状态及失败阶段。`reason` 使用状态文本，不传递任意 Gate 或错误正文。

### 3.3 Filter 与 Gate

`check(parent, candidate, diff, rollout, ctx)` 接收父子只读视图、实际 Diff 和允许的 Train 反馈，返回包含接受或拒绝结论及原因的 Decision。受限 TrainProbe 仅可使用提供方授权的绑定父本或候选和部分或全部 Train 任务，不可访问 Validation/Test。

Filter 承担正式评估前的一次候选快筛，可组合合法性、修改去重和 Train 增益探测，并按前项结果决定是否继续检查。接受表示快筛通过；后续调度、正式验证和版本采用由编排及 Runtime 处理。探测设施失败、取消或预算耗尽沿执行错误路径处理，不生成低增益拒绝结论。

`decide(candidate_val, parent_val, ctx)` 接收底座已校验的完整、可比报告，返回 Decision。报告准备和有效性由评估与编排模块负责；Gate 不生成替代成绩，也不直接晋升版本。训练增益快筛由 Filter 内部使用 TrainProbe 完成，不新增 Gate 执行角色；快筛通过不能替代正式 Gate 资格。

FilterContext.history 为 ChangeSummary，包含父本、Train 条件摘要、可见修改指纹和带路径及增删标记的变更 token 集。恢复沿用已保存输入。

## 4. 能力提供与结果校验

调用前由内核建立阶段上下文，所提供的能力与本次输入范围绑定。候选能力提供路径列举、权限查询、字节读取、写入和删除；模型能力提供调用与流式结果；受限探测能力校验快照及任务范围。相关文件状态、用量归属及探测结果分别遵循 S-02、S-06 和 S-05。

进程内与子进程调用均执行同一套结果检查：结构检查验证返回类型及必需字段，语义检查验证选择范围与本次调用关联。无效结果报告 InvalidOperatorOutput，由内核记录失败；不得自动替换父本、删除非法任务或默认放行。校验入口见 [validation.py](../../../src/corsi/contracts/validation.py)。

`OperatorContext.config` 保存标量策略与运行参数，`OperatorContext.inputs` 提供本次调用的具名结构化值。Diagnose、Optimize、Filter 及 Gate 可读取框架绑定的数据。使用 `ctx.record(name, value)` 交付具名 JSON 产物。ACE Diagnose 的 `ace-reflection` 包含反思、标记、证据及来源快照，Optimize 另外取得目标快照与操作。AHE Gate 的 `ahe-attribution` 保存预期与实测变化，`Decision.reason` 用于报告说明。来源校验与恢复见 [S-21](S-21-orchestration.md)。

算子异常与正常拒绝分别返回或记录。底座保留已产生证据，由 [受管执行规约](S-10-managed-execution.md) 确认执行结束，再由编排模块决定恢复或终结尝试。算子返回成功只表示本阶段结果可供校验，阶段提交和版本晋升仍由内核完成。

## 5. 可用能力与限制

当前内核在配置 Worker 时为 Diagnose 和 Optimize 注入 `model` 与 `record`；Worker 声明命名模型 `worker.models` 时，两者另得 `models`，按名称提供各模型的已计量模型能力，与 `model` 共用同一执行内的用量计量和预算，用量按各自提供方与响应模型归入 worker_usage。未声明时 `models` 为空映射；编排器调用时传入 `run_state` 的，两者另得 `ctx.run_state`，在调用进行中读取或更新编排器持有的运行状态，规则见 [S-21](S-21-orchestration.md)；Filter 获得绑定父本、候选及 Train 集的 `probe`。FilterContext 增加缺省为 None 的 model、record；仅 required_capabilities 声明 model 的 Filter 在配置 Worker 时获得已计量模型能力，消耗归 worker_usage，报告使用 worker_filter 分组展示，不重复计账。其他 Filter 默认仍无模型。`ask` 仍不可用。Recipe 对能力声明进行装配检查。

Scope 限定接口与候选提交范围。进程级文件系统隔离的支持边界见 S-10。默认算子策略见 [S-08](S-08-basic-operators.md)，实现默认策略不会改变本规约的扩展边界。

## 6. 关联与验证索引

[整体架构](../README.md)说明能力装配与六步协作。验证以外部可观察结果为准：范围外父本或任务被拒绝；历史不会扩大可选范围；Optimize 不返回文件清单仍可完成提交；未注入能力明确不可用；拒绝、无修改和执行异常交给内核后保持不同含义。

接口与校验入口为 [test_interfaces.py](../../../tests/unit_tests/contracts/test_interfaces.py) 和 [test_validation.py](../../../tests/unit_tests/contracts/test_validation.py)；六步接口组合见 [test_operator_composition.py](../../../tests/unit_tests/contracts/test_operator_composition.py)。底座策略的具体边界测试由对应规约维护。

## 7. 策略数据扩展

VersionSummary 增加正式汇总 metrics、metric_definitions 和 conditions_id，不含逐题 Validation 数据。无法测得完整成本时不提供可用于成本策略的汇总。CachedRollout 携带允许的 Train 报告；reuse_result_id 只允许整批任务集合完全匹配，不能引用整份报告代表其子集。

一次 DiagnosisReport 可含多个诊断角度，map 对多次调用保留各自的报告与内部 findings，不自动展平。DiagnosisReport 的 findings 默认空元组，保持基础诊断调用兼容。DiagnosticFinding 区分 observation、hypothesis、task_ids、paths、components 与 insufficient_evidence；任务及文件引用必须属于本轮允许输入。结构化诊断不扩大 Scope。

内置 rrsi_patch 消费已校验摘要及完整 findings，模型请求和实际投影边界见 S-08；不能只保留摘要而丢弃结构化证据。空 findings 不要求基础诊断生成替代内容。

OptimizeContext.history 只提供尝试身份、父子快照、状态及失败阶段，reason 使用状态文本，不传递任意 Gate 或错误正文。FilterContext.history 为 ChangeSummary，包含父本、Train 条件摘要、可见修改指纹和带路径及增删标记的变更 token 集。恢复沿用已保存输入。

启用 `history_enabled` 的 Optimize 可查询候选摘要、公开 Train 评测、受限快照视图和已发布的执行证据。查询范围固定到本次逻辑调用冻结的归档序号。Optimize 的候选摘要可按框架终态或算法裁决状态筛选。对已有算法裁决的节点，仅额外显示 `search_status`，裁决原因和证据引用仍留在归档。快照须由当前运行记录并已有受管 Train 评测。读取或枚举路径须同时满足运行 Scope 和本次编辑 Scope 的读取权限。执行证据按 Train 评测、任务、重复号及公开名称读取，来源为该项成功评分发布的脱敏投影。手工评测、Validation、Test、私有产物、原始回执及归档路径均在授权范围之外。分页以脱敏后的字符计数。LiteAgent 容器编辑 Worker 调用同一个 HistoryService，沿用其已冻结目录、投影和配额。

显式 RRSI 的额外标量 JSON 输入只承载授权汇总和本次阶段 metadata，见 S-07；不改变原 history。metadata 从已提交执行的带摘要 artifact 读取，失败重试产物不能替代成功证据，不授予算子归档或 Test 读取能力。

RRSI screening 的正常拒绝也须产出 corsi.rrsi.screen.v1 回执：parent_id、candidate_id 与本候选吻合，accepted=false、components=[]，reason 为至多 600 字符的公开理由摘要，reason_truncated 表达是否截断。控制器只投影这个回执，不传递任意 Gate 或异常正文；被拒编辑保持未测量状态，声明标签不变成已验证组件。

## 8. 算子注册与查询

算子注册表的公开入口位于 `corsi.kernel.registry`。实现者先实现本规约的阶段协议，再使用以下接口登记或查询实现。

- `register(stage, name, module=..., implementation=..., scope="generic")` 按阶段和名称登记 Python 实现引用。名称在同一阶段内唯一。
- `resolve(stage, name)` 只在指定阶段查找名称，返回不可变的 `OperatorEntry(stage, name, module, implementation, scope)`。
- `list(stage=None, *, scope=None)` 可按阶段及 `generic`、`specialized` 分类筛选，默认列出全部条目。结果按阶段和名称排序，无匹配时返回空元组。

`OperatorRegistry()` 创建空注册表，`builtin_registry()` 返回独立的内置注册表。注册和查询只处理引用，无需导入实现、创建客户端或调用用户组件。第三方组件通过显式登记接入。调用方在加载 Recipe 前完成登记，注册表不提供并发修改保证。

`stage` 取小写阶段名，支持六个标准阶段和 `experience`。历史 `mutate`、`guardrail` 在兼容入口归一化。注册名匹配 `[a-z][a-z0-9_]*`，系统按原大小写和空白检查。 `module` 和 `implementation` 必须是非空的点分 Python 标识符，`implementation` 可指向嵌套类。非法阶段、名称、引用、分类、重复注册及未知解析均抛出 `RegistryError`。失败注册保留原注册表。

例如在 `builtin_registry()` 返回的注册表中以 `stage="select"` 注册 `my_selector`，再用 `list("select")` 核对它与 `greedy_best`。 `resolve("select", "my_selector")` 返回登记的实现。RRSI 条目需配合同名编排使用，连续会话算子经显式引用选择。CANNBench 当前通过任务文件选择通用算子；旧专用注册表已退役。 [CANNBench 实现归属](S-17-cannbench-product-tuning.md#实现归属)

注册时校验引用形态。Recipe 选择引用后才校验实现接口、参数、重试和能力声明。 [Recipe 算子引用](S-11-recipe-assembly.md#322-算子引用与冻结身份) · [注册表测试](../../../tests/unit_tests/kernel/test_registry.py) · [Recipe 绑定测试](../../../tests/unit_tests/kernel/test_recipe_registry.py)

原 S-13 §1–2 的注册表规则和原 S-19 的 `generic`、`specialized` 分类由本节承接，专用算子注册表由装配入口选择。原 S-13 §3–4 的引用与冻结身份见 [S-11 算子引用与冻结身份](S-11-recipe-assembly.md#322-算子引用与冻结身份)。

产物策略可通过阶段和注册名解析。Diagnose 提供 `artifact_diagnoser`、`artifact_agent_diagnoser`。Optimize 提供 `artifact_patch`、`artifact_agent`，以及需要角色上下文的 `artifact_single_patch` 和 `artifact_single_agent`。后者通过 `config.session.enabled` 启用按角色续接。Gate 提供 `group_lexicographic`。`artifact_group` 由编排注册入口加载。已撤下的开发草稿名称 `multi_agent_artifact` 和 `multi_agent_artifact_agent` 不可解析。 [产物算子行为](S-08-basic-operators.md#通用产物策略与任务知识) · [群体编排](S-21-orchestration.md#14-群体产物编排)

## 多父本选择契约

单线 Select 继续返回 Selection。tree_exploration 的 Select 返回 ParentSelection(parent_ids, reasons)，各字段为等长 tuple；数量与 parents_per_round 一致，所有 ID 属于输入 versions，每项理由非空。可选版本足够时必须互不重复；不足时覆盖全部可选版本后允许重复。多父本选择不隐含一个单父本，分支在 attempt_started 显式登记父本。


## 联合诊断交付

JointArtifactAgentDiagnoser 返回 DiagnosisReport：summary 为总体比较，plan 为 joint-diagnosis-v1 JSON 文本。精确字段为 format、comparison、directions；各方向字段为 branch_slot、parent_snapshot_id、direction、rationale、verification_plan。validate_joint_diagnosis 校验全部槽位恰好覆盖、父本绑定、非空文本和重复父本的方向不完全相同；不推断语义多样性或代替真实测评。单线 DiagnosisReport 契约保持不变。
