# 开发 Co-RSI

Co-RSI 通过 Recipe 组合演进策略、任务评分和执行后端。新增能力时，先确定要改变哪一部分，再在对应模块实现并注册。本文沿仓库中的 GEPA、SearchQA 和 JiuwenSwarm 三个案例，介绍 Operator、Orchestrator、Benchmark 和 Harness 的开发方式。

| 要改变的行为 | 扩展对象 | 案例 |
| --- | --- | --- |
| 如何选择父本、诊断失败、修改和筛选候选 | Operator | GEPA 的 Pareto 选择 |
| 如何组织阶段、维护种群、结束迭代 | Orchestrator | GEPA 的 population 编排 |
| 如何准备任务、解释输出并评分 | Benchmark | SearchQA |
| 如何执行候选或完成编辑任务 | Harness 的 Target / Worker 接入 | JiuwenSwarm |

以下路径相对仓库根目录。先按[安装指南](install.md#从源码安装)准备开发环境；接口与执行机制可查阅[模块参考](../reference/README.md)和[受管执行与恢复](../explanation/execution-and-recovery.md)。

## 1 新增算法：Operator 与 Orchestrator

```text
library/
├── common/
│   ├── operators/{select,rollout,diagnose,optimize,filter,gate}/
│   ├── orchestrators/                  # 通用阶段组合
│   ├── experience/                     # 共用历史整理能力
│   └── recipe.example.yaml             # 通用配方示例
└── algorithms/gepa/
    ├── config.py                       # 参数和运行条件校验
    ├── orchestrator.py                 # 种群、循环和停止条件
    ├── operators/
    │   ├── select/gepa_pareto_selector.py
    │   ├── rollout/gepa_minibatch_sampler.py
    │   ├── diagnose/gepa_reflection_diagnoser.py
    │   ├── optimize/gepa_instruction_mutator.py
    │   ├── filter/gepa_minibatch_guard.py
    │   └── gate/population_admission_gate.py
    └── recipe.yaml                     # 默认策略绑定
src/corsi/
├── contracts/interfaces.py             # 各阶段接口
├── kernel/registry.py                  # Operator 短名注册
└── orchestration/                      # Recipe 装配和受管阶段调用
tests/unit_tests/library/
├── common/                             # 通用策略测试
└── algorithms/gepa/                    # GEPA 策略测试
tests/system_tests/library/algorithms/gepa/ # GEPA 演进与恢复
```

### 1.1 先确定策略与流程的分工

Operator 决定一个阶段怎样处理输入，Orchestrator 决定何时调用这个阶段。只替换诊断或修改策略时，可以复用现有编排；需要种群维护、特殊分支或不同停止条件时，再实现编排器。算法专有实现放在 `algorithms/<算法>/`，可独立复用的策略放在 `common/`。

六类算子是可用的扩展接口，算法只实现需要定制的部分。GEPA 在六个阶段都有专有策略，其他算法可以直接绑定通用算子，或由编排跳过不需要的阶段。各阶段输入输出以 [interfaces.py](../../../src/corsi/contracts/interfaces.py) 为准。

| 阶段 | 策略负责的问题 | 主要方法 |
| --- | --- | --- |
| Select | 本轮从哪个版本开始 | `select` |
| Rollout | 用哪些训练任务产生反馈 | `plan_rollout` |
| Diagnose | 从反馈形成什么修改依据 | `diagnose` |
| Optimize | 怎样修改候选工作区 | `optimize` |
| Filter | 候选改动是否符合筛选规则 | `check` |
| Gate | 根据评分作出什么准入决定 | `decide` |

GEPA 的一次普通迭代是：从种群选择父本，在训练小批次上收集反馈，形成反思并修改指令，通过小批次筛选后再按验证成绩作准入决定。编排器处理满分提前结束、预算耗尽和最终选版。阅读 [GEPA 编排实现](../../../library/algorithms/gepa/orchestrator.py) 可以把这些动作与阶段调用对应起来。

### 1.2 实现阶段策略

以 [GEPAParetoSelector](../../../library/algorithms/gepa/operators/select/gepa_pareto_selector.py) 为例，输入 `versions` 包含各候选的总分、逐题成绩及评估条件身份，输出 `Selection` 指明父本。它先拒绝缺少逐题成绩或评估条件不同的输入，再根据每道题的领先候选构造前沿，按配置种子选择父本。

新增 Select 策略时，继承 `SelectOperator`，实现 `select(versions, history, ctx)` 并返回 `Selection`。配置在 `normalize_config` 中校验，随机性来自显式种子。

其他阶段同样遵守输入输出契约。Diagnose 通过 `DiagnosisReport` 交付修改依据；Optimize 通过传入的 `CandidateWorkspace` 修改文件。读写权限以 Recipe 的 Scope 为准。若两个阶段约定专用计划格式，声明 `provided_plan_formats` 和 `required_plan_format`，让装配阶段检查匹配关系。


下面保留一个可独立实现的 Filter 示例。将它放到 `library/common/operators/filter/prompt_length.py`，按 UTF-8 字节数检查候选提示词：

```python
from corsi.contracts.interfaces import FilterOperator
from corsi.contracts.models import Decision
from corsi.substrate.configuration import fields, integer


class PromptLengthLimit(FilterOperator):
    retry_safe = True

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        result = fields(config, {"max_bytes": 2048})
        integer(result["max_bytes"], "max_bytes", 1)
        return result

    def __init__(self, max_bytes=2048):
        self.max_bytes = max_bytes

    def check(self, parent, candidate, diff, rollout, ctx):
        prompt = candidate.files.get("prompts/system.md")
        if not prompt:
            return Decision(False, "System prompt is missing")
        size = len(prompt)
        return Decision(size <= self.max_bytes, f"System prompt is {size} bytes")
```

这里的 `retry_safe` 表达该实现只读固定输入、重复调用没有外部副作用。上限为 3 时，UTF-8 编码的 `好` 通过，`好!` 超出上限，缺失或空内容也会被拒绝。

### 1.3 通过受管调用组织流程

[GEPA config.py](../../../library/algorithms/gepa/config.py) 校验反思批次、预算和选择策略，并在 `prepare` 中核对任务及评分条件。其编排模块导出 `Orchestrator = PopulationOrchestrator`，由统一入口加载。

下面摘录 GEPA 的父本选择调用。编排使用 Recipe 绑定的阶段对象，并把本轮输入交给 runtime：

```python
choice = runtime.call(
    runtime.operators.select,
    key=f"{attempt}:select",
    stage_input=dict(
        attempt=attempt,
        versions=runtime.versions(versions),
        history=tuple(history),
        ctx=ctx,
    ),
)
parent = choice.parent_id
runtime.register_parent(attempt, parent)
```

同一逻辑步骤使用稳定的 `key`，使恢复能够定位已提交调用。GEPA 通过 `runtime.terminal` 读取轮次结果、`runtime.commit_round` 保存种群与历史，并在结束时选择最佳版本。新增编排时要明确每条分支的轮次终态和停止结果，复用框架的执行、快照与恢复能力。

当后继步骤只依赖先完成的分支时，可以在自定义 Orchestrator 中使用异步句柄。下面的 `jobs` 将稳定调用键映射到阶段输入。

```python
pending = {
    runtime.submit_call(runtime.operators.select, key=key, stage_input=item)
    for key, item in jobs.items()
}
while pending:
    handle = runtime.wait_any(pending)
    pending.remove(handle)
    outcome = handle.result()
    if not outcome.failed:
        # 可在这里根据 outcome.value 调用 submit_call 或 submit_evaluation，
        # 并把新的句柄加到 pending。
        use_selection(outcome.value)
```

`submit_evaluation(key, snapshot_id, split, ...)` 使用与 `evaluate` 相同的评测参数。成功时从 `handle.result().value` 取得正式报告。使用 `cancel(handle)` 请求取消后，仍可用 `wait_any` 等待终态，已取消句柄的 `result()` 抛出 `CancelledError`。句柄只在当前进程中有效。发布运行终态前，等待所有在途句柄结束。需要整批按输入顺序返回时，继续使用 `map`。

#### 恢复按完成顺序推进的搜索

如果后继步骤依赖实际完成顺序，用 `runtime.search(name, initial)` 打开一个决策流。每次进入编排时，用相同的名称和根请求打开。返回的 `search.state` 是上次提交的算法状态，`search.pending` 是下一次可参与决策的逻辑请求键。

```python
search = runtime.search(
    "tree",
    [dict(kind="evaluation", key="A", snapshot_id=root, split="train")],
)
while search.pending:
    completed = search.wait_completed()
    state, successors, abandoned = decide(search.state, completed)
    search.commit(state=state, successors=successors, cancel=abandoned)
search.drain_cancelled()
```

`decide` 由算法实现。它可以把随机状态随树状态保存。每个后继请求在流中使用唯一键。评测请求使用 `kind="evaluation"` 与 `evaluate` 的参数。算子请求使用 `kind="call"`，指定 `operator` 的 Recipe 绑定名和 `stage_input`。查询调用记录或评测报告时，用 `search.managed_key(key)` 取得归档 ID。

如果决定需要模型，调用 `search.call_for_decision(child_key, operator, stage_input=...)`，为每个逻辑模型步骤使用稳定的子键，并传入已配置模型能力的受管算子。恢复会重新运行尚未提交的决定计算，向它交付同一组完成结果，并复用已提交的子调用。决定一旦提交，恢复会从下一次决定继续并按原键核对后继执行。准备发布运行终态前，调用 `drain_cancelled()` 等待已取消工作完成结算。

#### 在调用进行中共享编排器状态

有些方法的步骤在运行中共用持续变化的状态，例如一个 Optimize 的 Agent 查询研究数据库时，另一个 Diagnose 同时写入。这类状态由编排器持有。向 `call`、`submit_call` 或 `call_for_decision` 传入 `run_state`，即一个接收并返回 JSON 对象的函数；搜索流用 `runtime.search(name, initial, run_state=lambda key: handler)` 为每个调用请求给出处理函数或 None。Optimize 与 Diagnose 在调用中以 `ctx.run_state(request)` 读取或更新状态，更新对之后作答的请求立即可见。处理函数抛出的异常以 `{"error": ...}` 返回给算子。

请求不进入调用身份，也不重放。需要跨恢复保留的状态，由算子在结果中一并返回、编排器重放结果时再次应用，或随搜索决策的 `state` 提交。同一逻辑键是否得到处理函数必须始终一致，否则恢复在途调用时报身份冲突。完整规则见 [S-21 3.1](../../../.agents/agent-docs/specs/S-21-orchestration.md#31-受管调用的输入)。

#### 记录候选来源与正式选择

优化阶段仍从一个编辑基线创建候选。提交生成记录时，将实际采用材料的来源尝试与参考过的 Train 评测分别交给编排入口。

```python
runtime.record_candidate(
    attempt,
    edit_base,
    mutation,
    rollout_report,
    additional_sources=[source_attempt],
    reference_evaluations=[reference_train_evaluation_id],
)
```

来源尝试必须已有生成记录，参考评测必须是当前运行已归档的非手工 Train 评测。相同快照可由多个尝试生成，各自保留自己的来源。报告的演进树和详情显示编辑基线、来源尝试、参考评测及正式裁决引用。

顶层 Orchestrator 可把算法状态和参照写入正式尝试记录。例如，先用已冻结的 Train 任务 ID 对同一候选做初筛和复测，再提交裁决。

```python
runtime.commit_candidate_decision(
    attempt,
    candidate_id=candidate,
    status="promoted",
    reason="Won the retest",
    candidate_evaluations=[triage_id, retest_id],
    reference_evaluations=[reference_id],
    attachments={"climb": reference_attempt},
)
runtime.finish_candidate_search(
    "search_done",
    retained_attempts=[attempt],
    selected_attempt=attempt,
    evaluation_id=retest_id,
)
```

状态名由算法定义，例如 `dead`、`specialist` 或 `promoted`。挂载关系可指向另一个已生成的尝试，候选的编辑基线仍由原快照父本确定。复测报告必须与当前尝试和候选相符，参照报告必须来自另一个版本。搜索裁决只接受同一运行的受管 Train 子集或完整 Validation 报告。恢复时沿用调用键和评测 ID，已提交的裁决必须原样重放。通用报告在尝试上显示 `search_decision`，在最终结果上显示 `selected_search`。

使用 `finish_selected(reason, versions, selected, selected_evaluation=val_id)` 发布带正式评测依据的选择时，`val_id` 必须指向所选版本的完整配方 Validation 报告。框架核对快照、split、任务内容身份、重复和评分条件，并从逐项分数重算聚合。Train 子集可用于算法内部搜索。默认 Gate 使用成对的完整 Validation 报告。ArtifactGroup 的角色比较使用它从冻结轮计划构造的完整座次任务集。

#### 在 Optimize 查询训练反馈

自定义 Optimize 的配置应接受 `history_enabled: true`，也可接受 `history_max_queries` 和 `history_max_chars`。算子通过 `ctx.history_query.query({"kind": "candidates"})` 查看候选摘要，从候选的 `evaluations` 取得 Train 评测 ID，再用 `{"kind": "evaluation", "evaluation_id": evaluation_id}` 读取逐题公开反馈。启用后，每个调用使用自己的预算，默认可查询 8 次，每次最多 12,000 字符。响应的 `next_offset` 可用于继续读同一查询。

使用同一逻辑调用 key 恢复时继续读取调用开始时可见的历史。其他分支及已淘汰候选可以提供以下受限材料。用 `{"kind": "candidates", "status": "dead"}` 查找算法裁决为 `dead` 的候选。结果的 `status` 是框架终态，`search_status` 是算法状态。

| 查询 | 必填选择字段 | 返回内容 |
| --- | --- | --- |
| `snapshot_view` | `snapshot_id` | 当前运行已有受管 Train 评测的快照中，运行 Scope 与本次编辑 Scope 均可读取的路径。传 `path` 读取该文件的脱敏文本。 |
| `execution_artifacts` | `evaluation_id`、`task_id`、`repetition` | 该 Train 评分公布的摘要名称。传 `name` 读取对应脱敏文本。 |

两项查询接受 `offset` 和 `limit` 字符范围，从返回的 `next_offset` 继续翻页。Benchmark 可在成功 Train 评分的 `TaskScore.public_feedback["execution_artifacts"]` 中发布名称到可披露文本的映射，例如 `{"compiler_summary": "Compilation succeeded"}`。评测侧保留完整工件，Optimize 查询只提供显式发布的摘要。手工评测、Validation、Test、私有评分内容、原始日志和归档引用均在此查询的授权范围之外。受管 Python 算子与容器内工具使用同样的权限与分页规则。

将 Optimize 绑定为 `library.common.operators.optimize.native_agent` 模块的 `NativeOptimize`，在该绑定的 `config` 中配置 `history_enabled: true`，并选用 LiteAgent 容器 Worker。模型可在编辑过程中调用 `history_query`，使用算子的查询范围和预算。用 `corsi doctor --recipe recipe.yaml --components` 检查 Broker 就绪状态，确认 Broker 支持 `worker_history_v1`，并选用包含上述查询类型的 LiteAgent 镜像。编辑范围仍按 `NativeOptimize` 的 Scope 规则校验。

### 1.4 注册并装配 Recipe

Operator 短名登记在 [builtin_registry](../../../src/corsi/kernel/registry.py)，映射到模块和类；Recipe 也支持显式 `module`、`name` 引用。Orchestrator 短名登记在 [BUILTINS](../../../library/common/orchestrators/__init__.py)。当前 `population` 对应 `library.algorithms.gepa.orchestrator`，因此算法目录名和公开编排名并不相同。

[GEPA recipe.yaml](../../../library/algorithms/gepa/recipe.yaml) 保存算法默认组合。以下为绑定部分的摘录：

```yaml
orchestrator:
  use: population
  operators:
    select: {use: gepa_pareto_selector}
    rollout: {use: gepa_minibatch_sampler}
    diagnose: {use: gepa_reflection}
    optimize: {use: gepa_instruction}
    filter: {use: gepa_minibatch_guard}
    gate: {use: population_admission_gate}
```

实际配置还需使用该文件中的编排参数和算子配置。`library` 下的 Recipe 是策略装配片段；完整运行还需要任务资源、Scope、Target、Benchmark 及必要的模型或 Worker 配置。算法参数与任务后端分别绑定，便于复用算法实现。

自定义实现可在完整配置的阶段绑定中直接使用模块和类名。例如，将 Filter 绑定替换为：

```yaml
filter:
  module: library.common.operators.filter.prompt_length
  name: PromptLengthLimit
  config: {max_bytes: 2048}
```

需要通过 Python API 注入短名时，使用阶段注册表：

```python
from corsi.kernel.registry import builtin_registry
from corsi.kernel.recipe import load_recipe

registry = builtin_registry()
registry.register(
    "filter", "prompt_length", module="library.common.operators.filter.prompt_length",
    implementation="PromptLengthLimit",
)
recipe = load_recipe("recipe.yaml", registry=registry)
```

默认 ACE 配方把 Playbook 放在 `prompts/system.md` 的末尾。可从普通指令文件开始。预置 Playbook 时，在指令后留一个空行，再写入独占一行的 `<!-- flashrsi:ace-playbook -->`，后续各行填写 Playbook 内容。 [默认 ACE 配方](../../../library/algorithms/ace/recipe.yaml)

使用独立 JSON Playbook 时，在候选目录创建 `knowledge/playbook.json`，初始内容可为 `{"entries": []}`。在 `default` 编排下选择 `ace_reflection` 和 `ace_playbook`，分别配置 `optimization_object: {kind: playbook, paths: [knowledge/playbook.json]}`。诊断配置的 `components.playbook` 指向同一文件，并在 Scope 中将该文件设为可编辑。

### 1.5 接口与行为要求

Operator 的输入输出应符合阶段接口，配置在装配时完成校验。Orchestrator 通过受管 runtime 调用阶段，为逻辑步骤使用稳定的调用键，并明确各分支的终态和停止条件。开发者根据自己的策略保证实现与这些约定一致。

使用受管 Agentic Worker 的 Optimize 可以通过 `session_scope(ctx)` 返回稳定的对象或角色标识。配方在该算子绑定的 `config.session.enabled` 开启续接。算子组织本轮修改请求并解释交付结果，Worker 管理会话租约、工作区和回执。 [连续会话配置](../../../library/README.md#显式连续会话-optimize)

## 2 新增 Benchmark

接入一个 Benchmark，需要定义一道题给 Target 看什么、怎样评价它交回的结果，以及多个任务的成绩怎样汇总。框架负责装配、执行和归档。下面是常见的目录布局，可选文件按实际用途添加。

```text
adapters/benchmarks/
└── <name>/
    ├── benchmark.py   # 配置、任务准备和单题评分入口
    ├── data.py        # 可选：数据读取和转换
    ├── tools.py       # 可选：提供给阶段 Agent 的工具
    └── assets/        # 可选：随实现发布的资源和来源说明
```

### 2.1 把数据转换为可核对的任务

为每道题分配稳定的任务身份，明确哪些内容用于作答、哪些材料仅供评分。对需要采样的数据，记录数据来源、切分、种子和成员顺序，以便恢复时使用相同的任务。

例如 SearchQA 将问题和上下文放进公开输入，把参考答案保存为私有工件。Target 只能看到题目；评分时 Benchmark 通过框架上下文读取和核对答案。

需要在 Git 仓库中作答时，由 Benchmark 在 `prepare()` 返回的 `conditions.execution` 中声明工作区和结果格式。下面是仓库修复题的声明。

```yaml
conditions:
  execution:
    workspace:
      kind: git
    result:
      kind: git_patch
```

每道题在 `Task.execution_input.workspace` 中提供完整的 `base_commit` 和包含 `key`、`sha256` 的仓库工件回执。题面仍放在 `public_input`，参考答案和官方测试留给评分器。仓库问答可以声明 `workspace.kind: git` 和 `result.kind: text`。省略执行声明时，沿用 Harness 的普通工作目录并收取文本回答。 [执行声明与逐题输入](../../../src/corsi/contracts/benchmark.py)

### 2.2 实现评分协议

在 `benchmark.py` 实现 [Benchmark 契约](../../../src/corsi/contracts/benchmark.py)的四个方法：

- `resolve_config(config, *, base_dir)` 校验专用配置，解析相对路径。
- `prepare(config, context) -> PreparedBenchmark` 生成任务，保存所需工件，并声明主指标、单位、汇总方式和执行失败时的替代分数。
- `create(prepared, context)` 用准备好的任务、评测条件和运行上下文构造实例。
- `grade(task, result, *, timeout) -> TaskScore` 解释执行结果，返回单题分数及相关证据。框架按指标声明取平均值、最小值或最大值。

外部环境可以在执行时完成评分，由 Target 在结果顶层附带 `score_receipt`。
回执绑定快照、任务内容、重复序号、评估条件、指标和证据引用；框架只校验交接结构，
Benchmark 仍须校验条件、评分协议与原始证据后返回正式 `TaskScore`，不会自动信任外部分数。
字段示例见 [Target 接入模板](../../../examples/target_bridge/README.md)。
CANN Target 负责执行与测量；Benchmark 有回执时只校验接纳，无回执时调用同一测评执行器一次。
已有回执校验失败直接报错，不触发再次测评；回退不调用 Target 或 grade，避免循环和重复执行。

文本评分从 `ExecutionResult.answer` 读取回答。对于 Git 补丁，框架发布 `result_artifacts.git_patch`，评分器用 `context.read_execution_artifact(result, "git_patch")` 读取已核对摘要的原始字节，然后按自己的评分协议解释补丁。 [SWE-bench 评分示例](../../../adapters/benchmarks/swebench/benchmark.py)

评分规则应当能用具体输入核对。例如参考答案为 `New York`、预测为 `York` 时，SearchQA 的 `skillopt-hard-f1` 给出 Hard 分 0、词级 F1 分 2/3。这里的 0 是完成评分后的实际成绩。

### 2.3 注册名称和评测模式

在 Benchmark 包的[注册表](../../../adapters/benchmarks/registry.py)中将正式名称绑定到实现，用户即可通过 `use` 选择。一个 Benchmark 有多种评测方式时，用 `variant` 区分，并说明每种方式下成绩代表什么。模式可以改变评分规则，也可以改变任务切分。例如下面的配方选择 SearchQA 的文本评分规则，所用数据清单须与该规则一致。

```yaml
evaluation:
  benchmark:
    use: searchqa
    variant: text-em-f1
    config:
      source: local
      manifest: dataset/manifest.json
```

自定义实现也可以在 `evaluation.benchmark` 下直接填写 `module`、`name` 和 `config`，使用同一套配置和产物校验。

### 2.4 可选：向阶段 Agent 提供工具

如果 Agent 需要在执行任务途中主动请求某项操作，在 `tools.py` 声明工具名称、参数、输出格式和处理函数，再由 Benchmark 类的 `stage_tools(config)` 返回当前模式支持的工具。工具通过 `invoke(arguments, *, context)` 接收调用并返回 `ToolResult`。Agent 提供业务参数，框架在调用时提供获准的工作区、截止时间和阶段共享状态。字段定义见[工具契约](../../../src/corsi/contracts/benchmark_tools.py)。

配方通过算子配置中的 `benchmark_tools` 指定本阶段可以使用的工具，Harness 将它们注册到对应会话。例如，CANNBench 固定算子模式下的 Optimize 阶段可这样配置：

```yaml
optimize:
  config:
    benchmark_tools: [validate_public]
```

`validate_public` 检查当前源码。若 Agent 在注册后修改了源码，验证回执应对应调用时的版本；交付前再次修改源码，原回执就不能用于证明新版本通过验证。

### 2.5 验收与发布

通过用户实际使用的入口验证三件事：

- **准备与恢复**：按名称或自定义模块加载实现，核对任务成员、公开输入和私有工件；中断后能从归档恢复相同的任务与评分条件。
- **评分与汇总**：用已知结果核对单题分数、汇总值和执行失败时的处理，区分有效零分与失败替代分。
- **仓外安装**：将数据、提示词等运行资源及许可随模块发布，从安装包加载正式名称并运行代表性任务。正式支持项同步到[支持清单](../reference/supported-components.md)。

### 2.6 让外部 Target 声明 Broker 需求

在独立环境中安装 CO-RSI，使自己的 Target 模块可被同一 Python 导入，然后在 Recipe 的 `target.adapter` 填写 `module`、`name` 和 Target 的 `config`。实现 `from_runtime(config, runtime)`、`execute(snapshot_id, task, *, timeout)`，并声明 `execution_timeout`。容器型 Target 还可通过类方法声明 Broker 需求。

```python
@classmethod
def broker_requirements(cls, config):
    return {
        "container_image": config["image"],
        "gateway_binding": "solver",
        "max_calls": 1,
        "execution_artifacts": {"result.json": True},
    }
```

使用 `corsi doctor --recipe recipe.yaml --components` 检查组件声明及 Broker 能力。本机自动 Broker 需要匹配所安装版本的框架镜像，使用自备 Task 镜像时须将镜像名加入宿主的 `CORSI_TRUSTED_TASK_IMAGES`。外部 Broker 需提供 `external_tasks_v1`，并由服务部署允许声明的镜像和网关绑定。

Target 可用 `BrokerClient.execute(request)` 启动原始容器 Task，向请求传递 `image`、`gateway_ref` 和 `max_calls`。原始 Task 使用 Chat Completions。可选的容器资源和模型请求期限沿用 Broker 的对应字段。要把示例声明的产物收回运行归档，在请求中传入同一份 `execution_artifacts`，并调用 `client.execute(request, artifact_archive=archive)`。`archive` 是用 `from_runtime` 收到的运行目录和运行 ID 打开的 `Archive`，其运行 ID 必须与请求一致。从回执的 `archived_execution_artifacts` 读取清单和归档引用，将它们作为执行事实交给评测。

自备镜像需提供 `/opt/corsi-env/bin/python` 供 Broker 启动可信网关。构造 Task 请求时，将受管调用提供的 `CORSI_EXECUTION_ID` 用作 `execution_id`，在当前超时与 `CORSI_EXECUTION_DEADLINE` 之间取较早的截止时间。这样恢复时可以沿原执行身份核对回执、回收产物并对账。

Benchmark 可将正常任务失败计为零分。容器设施故障通过 `AdapterError(..., fatal=True, facts=...)` 报告，并保留已知用量和已发布的产物引用。查阅评测记录的逐次结果，按 task ID 和 repetition 核对结果及用量。使用同一 `--evaluation-id` 重试时，框架复用已归档结果并保留设施错误。

通过本地模型替身验证真实 Docker 时，可分别运行自动本地 Broker 与通过 `CORSI_BROKER_URL`、`CORSI_BROKER_SECRET_FILE` 接入的外部 Broker 路径。真实模型验证需要 Broker 能访问供应商网关、部署配置已批准模型绑定和额度，并提供相应凭据及可核对的用量单据。

## 3 新增 Harness：以 JiuwenSwarm 为例

```text
src/corsi/
├── agents/
│   ├── registry.py                     # 名称、角色与运行入口
│   └── jiuwenswarm/
│       ├── __init__.py                  # 配置、初始资源和资源校验
│       ├── runner.py                    # 加载候选并执行后端
│       ├── environment.py               # 环境安装、读取与检查
│       ├── resources.yaml               # 可演进资源类别
│       ├── sources.json                # 上游来源
│       ├── seed/                       # 初始候选材料
│       └── runtime/                    # 后端运行代码
└── adapters/
    ├── targets/harness/
    │   ├── agent.py                    # 公共 AgentTarget
    │   └── dispatch.py                 # 宿主与容器派发
    └── workers/                        # 公共执行、工作区与会话管理
adapters/
├── targets/harness/jiuwenswarm.py       # JiuwenSwarm 容器任务入口
└── workers/
    ├── jiuwenswarm.py                   # Worker 调用与编辑回执
    └── continuous_session/drivers/jiuwenswarm.py
tests/
├── unit_tests/
│   ├── agents/jiuwenswarm/              # 资源加载、环境和后端运行
│   └── adapters/workers/jiuwenswarm/    # 编辑、Broker 和回执行为
└── system_tests/agents/jiuwenswarm/     # 正式装配、实际后端调用和恢复
```

### 3.1 确定 Target 与 Worker 角色

需要在本地执行或桥接团队自己的运行环境时，可继承
`corsi.adapters.targets.base.SnapshotTarget`，实现 `run_candidate`。
基类准备实际父本资源和剩余超时，子类接收公开题目并负责执行、停止及回传结果。
本地示例、桥接子类写法和 CANN 服务器测评示例见
[Target 接入模板](../../../examples/target_bridge/README.md)。已有 Target 无须改为继承此基类。
原生执行由 `corsi.adapters.targets.local.LocalTarget` 承接原有 `AgentTarget` 完整流程，
保留模型、工具、轨迹、计量、恢复及宿主或 Broker 环境管理；新生成的 Harness Recipe
默认绑定此子类。旧 `AgentTarget` 入口仍指向同一实现。
简单程序可另选 `corsi.adapters.targets.command.LocalCommandTarget`，通过标准输入传递题目 JSON。

Target 执行被评估的候选，Worker 接受诊断或修改任务并返回结果。一个 Harness 可以支持其中一个角色，也可以同时支持两个。JiuwenSwarm 的注册项同时提供任务 runner 和 Worker，因此做题者与修改者可以分别选择后端。

新增 Harness 时，先复用公共 `AgentTarget` 和现有 Worker 执行设施，再补充后端实际需要的入口。角色接口的绑定由适配器处理，后端资源与环境逻辑随 `agents/<后端>/` 维护。具体约定见 [Harness 模块规范](../../../src/corsi/agents/AGENTS.md)。

### 3.2 从初始资源到候选执行

JiuwenSwarm 的 `materialize_benchmark` 准备初始目录，`resources.yaml` 声明 `prompt`、`skill` 等资源类别。实验可以进一步缩小允许修改的路径。准备后的候选由框架管理版本，runner 每次读取实际被评估版本中的资源。

以系统提示词为例：初始 `prompts/system.md` 内容为 A；Optimize 将候选中的内容改为 B；评估该候选时，`JiuwenSwarmAdapter` 从传入的候选目录读取 B，将它交给上游作为指令，再传入当前题目。若 runner 仍读取种子 A，算法产生的修改就不会影响执行。[资源准备](../../../src/corsi/agents/jiuwenswarm/__init__.py) · [任务 runner](../../../src/corsi/agents/jiuwenswarm/runner.py)

新 runner 应遵循公共任务调用约定，接收候选目录、问题、工作目录及执行上下文，返回答案、轨迹、用量和错误。JiuwenSwarm 在 `arun_task` 中实现异步执行，公共 runner 基类提供同步调用。用量按实际调用返回，超时和取消时完成所启动资源的清理。

### 3.3 注册资源、环境和执行入口

在 [Harness 注册表](../../../src/corsi/agents/registry.py) 参照 `jiuwenswarm` 填写所支持能力。下表列出理解其接入所需的主要字段，其他字段按新后端的实际能力选择。

| 字段 | JiuwenSwarm 案例中的作用 |
| --- | --- |
| `resources` | 调用 `materialize_benchmark` 准备初始资源 |
| `resource_manifest` | 指向 `jiuwenswarm/resources.yaml` |
| `task` | 加载 `runner:JiuwenSwarmAdapter` |
| `candidate_check` | 检查完整候选能否被后端加载 |
| `scoped_resource_check` | 检查 Filter 可见资源中的后端特有约束 |
| `container_entry` | 指向 `adapters.targets.harness.jiuwenswarm:main` |
| `workspace_entry` | 可选。让 Target 在框架准备好的 Git 工作目录中执行候选并报告终态 |
| `workspace_validate` | 可选。派发 Git 工作区任务前检查候选资源 |
| `worker` | 选择 `JiuwenSwarmBrokerWorker` |
| `environment_setup` | 显式准备受管环境 |
| `environment_load` | 规划时读取元数据及路径 |
| `environment_check` | 核对环境依赖、源码和可执行条件 |

后端资源检查只表达资源格式和加载条件。通用修改权限、语法和去重规则由 [ResourceGuard](../../../library/common/operators/filter/resource_guard.py) 处理，底座 Scope 约束继续独立生效。环境安装与普通配置规划分别处理：安装通过显式 setup 执行，规划读取已准备的元数据。

工作区入口接收候选资源目录和框架准备好的 checkout，返回答案、轨迹、用量、错误与布尔值 `ready_for_result`。框架按 Benchmark 的声明收取文本或从题目 checkout 导出补丁，候选资源目录仍用于装配被评估版本。后端通过注册的回调解释自身的原生终态，Broker 核对回收和可信网关证据后记录通用工作区事件。 [Harness 执行规约](../../../.agents/agent-docs/specs/S-15-agent-components.md#harness-公共注册与资源交接)

### 3.4 接入编辑能力

JiuwenSwarm 的 [Worker 适配器](../../../adapters/workers/jiuwenswarm/worker.py) 提供编辑调用和回执处理；其 Broker Worker 通过容器任务执行。Worker 接收允许编辑的工作区和任务，返回实际修改及执行记录。算法 Optimize 决定修改目标和要求，Worker 负责后端调用与工作区交接。

在 `adapters/workers/<后端>/` 下，`worker.py` 提供普通调用，`session.py` 通过 `SESSION_DRIVER` 声明该后端的原生续接能力。已接入的后端提供 `SessionDriver` 实现，其余后端声明 `None`，开启连续会话时会在装配阶段报错。公共会话管理和派发维护在 `src/corsi/adapters/workers/continuous_session/`。目前 JiuwenSwarm 提供内置原生续接。

JiuwenSwarm 的 [Worker 适配器](../../../adapters/workers/jiuwenswarm/worker.py) 提供编辑调用和回执处理；其 Broker Worker 通过容器任务执行。Worker 接收允许编辑的工作区和任务，返回实际修改及执行记录。算法 Optimize 决定修改目标和要求，Worker 负责后端调用与工作区交接。

新增 Worker 时，复用现有暂存、受管执行和回执机制，按契约写回允许路径内的改动并返回执行状态。真实后端需要的依赖锁、镜像入口及来源说明随实现交付。Target 与 Worker 可以使用不同后端，角色选择示例见 [JiuwenSwarm Target 与 LiteAgent Worker](../../../examples/searchqa_harness/variants/jiuwenswarm-sampled/jiuwenswarm-searchqa-ahe.yaml)。

### 3.5 接口与行为要求

Harness 应加载实际选中的候选资源，按 Target 或 Worker 接口返回输出、用量和执行状态，并遵守编辑权限及进程清理约定。开发者负责所接后端的行为正确性。

本文的目录与源码链接以仓库实现为例；Recipe 摘录需合入完整配置，自定义模块和资源需在实际运行环境中可用。示例用于说明扩展接口，开发者应根据自己的实现、依赖和部署方式完成验证。
