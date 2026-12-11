---
title: Recipe、Experiment 配置与公共装配规约
author: zhangzhongteng
author_email: zhangzhongteng1@huawei.com
type: S
id: S-11-recipe-assembly
modules:
- recipe-assembly
files:
- src/corsi/kernel/recipe.py
- src/corsi/kernel/assembly.py
- src/corsi/kernel/runtime.py
- src/corsi/substrate/preparation.py
- src/corsi/substrate/input_resources.py
- tests/unit_tests/kernel/test_recipe.py
- tests/system_tests/kernel/recipe/test_recipe_assembly.py
- tests/unit_tests/kernel/test_rrsi_initialization.py
- tests/unit_tests/run/test_searchqa_binding.py
- src/corsi/run/experiment.py
- src/corsi/run/harness.py
- src/corsi/run/evolution.py
- src/corsi/run/jiuwenswarm_methods.py
- src/corsi/run/experiment_scope.py
- library/common/operators/rollout/epoch_batch.py
- tests/unit_tests/run/test_experiment_config.py
- tests/unit_tests/library/common/operators/rollout/test_epoch_training.py
- tests/system_tests/kernel/recovery/test_epoch_training.py
- src/corsi/run/experiment_composition.py
- src/corsi/orchestration/recipe.py
- src/corsi/orchestration/assembly.py
- src/corsi/kernel/component_identity.py
- tests/unit_tests/run/test_evolution_recipe_binding.py
- tests/unit_tests/run/test_instruction_binding.py
- src/corsi/substrate/configuration.py
- tests/unit_tests/kernel/test_recipe_registry.py
- tests/system_tests/kernel/recipe/test_custom_recipe_resume.py
- src/corsi/run/native_methods.py
- src/corsi/run/resource_transfer.py
---


# Recipe、Experiment 配置与公共装配规约

实施决策、验证及遗留见 [stage-timeouts-retries（当前设计）](../designs/D-20261105-managed-execution/design.md)、[usage-budgets（当前设计）](../designs/D-20261105-metering/design.md)；本规约不以测试记录代替契约，也不重复维护开发进度。

本规约定义声明式运行配置、公共装配、新建及恢复运行的行为。Recipe 决定采用哪些组件与参数，公共装配连接组件和底座，编排层通过 Kernel 能力推进演进。统一入口接收 YAML 或 Python 配置，初始化后交给现有 Kernel；原 Python 场景入口保留兼容。

## 1. 范围与职责

Recipe 支持单份 YAML、固定 Scope 和等价的 Python 配置入口。编排入口由方法注册表提供。默认编排串行调用六步，其他编排保留各自的流程与执行方式。公共装配位于 Kernel 的配置与启动层，调用快照、权限、记录、评估、计量和受管执行服务。Orchestrator 负责流程策略，算子实现具体方法，TargetAdapter 负责运行目标，Benchmark 负责任务及判分。

原 MVP 的多阶段 Scope 切换、多分支搜索仍属于后续开发范围。统一 CLI 由 [S-12](S-12-unified-cli.md) 定义；自动发现及尚未接入的阶段能力分别设计，配置不能据接口名称自行启用这些能力。当前模块边界见 [S-01](S-01-operator-contracts.md)、[S-05](S-05-evaluation-engine.md) 和 [S-07](S-07-kernel-runtime.md)。

## 2. 配置对象、事实归属与不变量

Recipe 保存用户选择与参数；生效配置是校验、补齐默认值和路径解析后的独立结果；运行信息由框架及适配器产生，包括运行身份、根快照、固定任务、资源引用和必要环境条件。配置与运行信息均可持久化，不能将“运行时产生”理解为无需保存。

同一份 Recipe 可以用于多个运行，各运行拥有独立身份、进度及记录。存储沿用 [S-04](S-04-version-records.md)，快照身份沿用 [S-02](S-02-snapshot-management.md)；Recipe 作为运行配置保存，不因装配需要而加入被演进快照的哈希。

- **I-1** 等价的 YAML 与 Python 配置经过同一套校验、默认值和装配规则。
- **I-2** 解析配置不创建正式运行，不生成任务，不执行模型请求或评测。
- **I-3** 同一 Recipe 内的资源路径不会因启动命令所在目录变化而改变含义。
- **I-4** 只有完整、已校验并持久保存的准备结果才能交给 Kernel。
- **I-5** 恢复沿用原运行的行为身份、执行配置和已提交准备结果，不静默改为新实验；观测配置按 S-14 独立调整。
- **I-6** 实际凭据值不进入生效配置和正式运行记录。

## 3. 配置输入与校验

`kernel.recipe` 提供 YAML 与 Python 两种输入入口，共同完成以下校验和归一化。公共组件校验由框架维护；Library 的编排入口声明算法参数校验和额外算子角色，`library.orchestrators.recipe` 组合两者。配置归属与加载契约见 [S-21](S-21-orchestration.md#11-框架与内置实现)。

### 3.1 配置组织

配方名称和配置格式版本作为顶层元信息，格式版本标识解释规则，与软件版本、运行身份和快照身份分别维护。主体按职责组织；组件参数放在所属实现的 `config` 中，避免公共字段与插件字段相互覆盖。

- `target`：初始资产位置、受管文件及排除规则、TargetAdapter 的实现引用和参数。文件范围与访问授权分别处理。
- `worker`：优化过程的模型后端、模型名称、服务地址、凭据引用、单次请求超时及输出上限。仅在所选算子需要模型时提供；数值计算 Target 不因此获得模型依赖。
- `scope`：Editable、Readonly、NoAccess 路径规则。匹配、优先级与提示遵循 [S-03](S-03-surface-permissions.md)。
- `orchestrator` 包含 `use`、`config` 和 `operators`。`use` 选择编排入口，`config` 提供该入口的参数，`operators` 绑定算子。入口名称由 [编排注册表](../../../library/common/orchestrators/__init__.py) 维护，绑定及校验条件见 [§3.9](#39-显式绑定准备与冻结)。
- `orchestrator.operators` 为所选编排器的可配置阶段指定算子，支持 `module/name/config` 和 `use/config` 两种引用形式。各方法的可配置阶段、固定实现及校验条件见 [§3.9](#39-显式绑定准备与冻结)。
- `loop`：尝试次数、运行种子、阶段超时、非评估阶段恢复配置、整次运行时限及累计 Token 和费用限制。预算和固定截止时间分别遵循 [S-06](S-06-call-metering.md) 与 S-07。
- `observability`：过程事件、日志等级与保留配置，当前契约见 [S-14](S-14-runtime-logging.md)。该配置与运行行为身份分开，恢复可显式选择新的观测参数。
- `evaluation`：Benchmark 引用、任务来源或生成参数、划分配置、主指标、重复测量、评估时限与恢复配置。任务和指标语义归 Benchmark；接纳策略归 `orchestrator.operators.gate.config`。

运行目录由调用入口显式提供。`run_id`、根快照身份、正式产物位置和实际环境身份由框架产生并注入，用户无需手工填写。需要目标模型的 TargetAdapter 使用自身接入参数，与 Worker 模型及用途分开。

#### 3.1.1 首版字段与默认值

外部旧入口 `surface`、`observable`、`protected`、`mutate`、`guardrail` 及 Benchmark 的 `gate`、`sealed` 在加载边界集中归一化为新名称。新旧同义键同时出现时明确报错，即使值相等也不覆盖。公共导入与旧方法保留必要别名，新配置和新记录只使用新名称；Gate 算子名称保留。

配置格式使用 `schema_version: 1`，`name` 为必填非空名称。`target`、`scope`、`orchestrator` 和 `evaluation` 必填；`worker` 缺省为 `null`，`loop` 缺省时补齐下述默认值。名称用于展示，不参与运行行为一致性比较。以下字段由统一入口校验并保存。

目标资产和访问权限分别表达。可选的 `target.context` 指向第二个资产根目录。文件以 `context/` 前缀参与相同的纳入与排除规则，所有被捕获的文件须为只读，主资产根目录也可提供该前缀下的只读案例资源。两处的受管文件不得同名或发生文件与目录冲突。两处资产组成同一个初始快照，恢复已捕获的初始快照时直接读取归档。`target.source` 是必填的资产根目录；`target.include` 是必填、非空的受管文件模式列表，`target.exclude` 默认空列表，并叠加 S-02 的固定排除规则；`target.adapter` 指定 TargetAdapter。文件模式采用 S-03 的路径模式语法，排除优先于纳入，纳入本身不授予读取或修改权限。`scope.editable`、`scope.readonly`、`scope.no_access` 均为模式列表，缺省为空，三者全空按 S-03 提示。

组件引用与算子简写遵循 [§3.2.2](#322-算子引用与冻结身份)。重试安全性与所需能力由实现声明，Recipe 不能覆盖。
Recipe 与 Experiment 共用阶段声明。准备阶段保存生效绑定与默认值，RSI Lab 展示生效阶段及固定 Gate。

运行控制使用以下字段，所有时间单位均为秒：

- `loop.max_attempts` 默认 `1`，为非负整数，供 default 统计尝试次数，供 multi_candidate 和 OPRO 统计轮数。`0` 时只执行对应初始评估。population、ACE 和 AHE 分别使用其算法配置中的额度、轮次或 max_steps 规则。RRSI 将 max_attempts 作为总候选数，要求为正且能被每轮候选数整除。
- `loop.run_seed` 默认 `0`，为整数；Benchmark 的数据种子放在其 `config`，不隐式跟随运行种子。
- `loop.stage_timeout` 默认 `60`，为有限正数，用于非评估阶段及 Benchmark 准备调用；阶段固定时限语义见 S-07。
- `loop.stage_overrides` 为可选映射，缺省或 `{}` 表示全部继承全局 stage_timeout。键允许 `select`、`rollout`、`diagnose`、`optimize`、`filter`、`gate`，推荐为 diagnose/optimize/filter 配置。每个值必须为只含 `timeout` 的映射；timeout 为有限正数，排除 bool。拒绝未知阶段、未知字段、空覆盖项、null、0、负数及非有限值，并定位完整字段路径。未覆盖阶段继承全局。不接受阶段 max_retries/retry/budget，不新增 preparation 配置；准备仍共用全局 stage_timeout/max_retries。此字段通过 Recipe 归一化后传入 Kernel；等于全局默认值的显式覆盖规范为继承，以保持行为身份一致。
- `loop.max_retries` 默认 `2`，为非负整数，表示首次执行之外的恢复次数；准备调用同样只对明确可安全重复的故障使用此额度。
- `loop.concurrency`：逻辑调用与执行额度的校验、默认值和运行身份规则见 [S-07](S-07-kernel-runtime.md)，等待子调用的计数见 [S-10](S-10-managed-execution.md)。
- `loop.total_timeout` 默认 `null`，设置时为有限正数。新运行保存初始身份时固定截止时间，覆盖后续准备与演进；恢复不重新计时。
- `loop.budget` 默认空映射，补齐 `token_limit: null`、`cost_limit: null`、`currency: USD`、`cost_basis: estimate`、`price_file: null`。Token 上限为非负整数；费用上限接受非负有限十进制数或数字字符串，生效值保存为十进制字符串；币种为三个大写字母，费用口径为 `estimate` 或 `provider`。`price_file` 是可选外部资源路径，缺省使用框架内置价格快照；配置入口不读取环境变量替换这一选择。预算只作用于 run，Token 为主、费用可选，settled 可见用量语义沿用 S-06；阶段只提供结算检查点，不拥有阶段预算。零上限表示已达到限额，不表示关闭。

评估配置将准备参数与调度参数分开。`evaluation.benchmark` 为必填组件引用，正式项使用 `use` 及可选 `variant`，自定义项使用 `module/name`。任务数、大小、数据种子和划分等放在其 `config`。`evaluation.primary_metric` 可覆盖 Benchmark 默认主指标，准备完成后核对其是否已声明。`evaluation.repetitions` 默认 `1`，为正整数。`execution_timeout`、`grading_timeout` 缺省时采用适配器声明的有限正数，显式值也须为有限正数。`evaluation.total_timeout` 默认为 `null`，设置时为有限正数。`evaluation.recovery` 补齐 `max_retries: 2`、`initial_delay: 1`、`max_delay: 30`，次数为非负整数，退避上限为有限非负数且 `max_delay >= initial_delay`。调度、失败计分及恢复共享额度沿用 S-05。

`worker` 非空时包含 `client` 组件引用及必填 `provider`、`model_name`，后二者用于计量的提供方与请求模型标识；客户端参数定义实际调用，框架提供的客户端要求两处模型名称一致。`worker.normalization` 默认使用 S-06 的输入包含缓存、输出包含推理 Token、缺省缓存分类不推断为零的口径，对应 `input_includes_cache: true`、`output_includes_reasoning: true`、`absent_cache_is_zero: false`。内置 `AgentCoreClient` 的 `config` 要求 `model`、`client_provider`、`api_base`、`api_key_env`；`timeout` 默认 `30`，`max_tokens` 默认 `4096`，设为 `null` 时请求不带输出上限、按模型自身上限生成，`temperature` 默认 `null`；可选 `reasoning`（agent-core 的推理意图：`mode` 取 auto、enabled、disabled，`effort`，`budget_tokens`）与 `endpoint_profile`（OpenAI 兼容端点的方言，例如 `vllm`），由 agent-core 按端点写入请求，单次调用传入的 `reasoning` 优先；未设置时不进入配置，已有 Recipe 的身份不变。单次输出上限与累计 Token 预算分别生效。`worker.models` 可选，为非空映射，键为小写字母、数字、`-` 与 `_` 组成的模型名，值与 `worker` 同构（`client`、`provider`、`model_name`、`normalization`，不可再嵌套 `models`），各自做组件检查、模型名一致性检查并计入报价检查。未声明时规范化结果不含该键，原 Recipe 的身份不变。命名模型须为已计量模型客户端；Worker 或命名模型为外部 Agent 客户端时，执行在构造模型能力时拒绝；`experience.model` 不接受 `models`。热修复按算子角色替换的 Worker 绑定经同一规范化，也可声明 `models`。

当前入口不再接受顶层 operators、batch、population、ace、ahe。编排 use 缺省为 default，config 缺省为空；multi_candidate 的 config.candidate_count 为正整数，默认 1。OPRO 的 candidate_count 默认 8，绑定 diagnose、optimize 和 filter 三个阶段。Train 由 Runtime 执行，Filter 可以使用受管 TrainProbe。

#### 3.1.2 Python 输入与运行入口

`load_recipe(path, *, registry=None, validation_timeout=20)` 读取 YAML；`normalize_recipe(mapping, *, base_dir, registry=None, validation_timeout=20)` 接收 Python 映射。`registry` 缺省使用独立内置注册表，传入时仅使用指定实例；生效配置保存展开后的引用，装配及恢复无需原注册表。二者返回 `ResolvedRecipe`，保存独立的生效配置与已核对实现信息。两种入口均支持关键字参数 `validation_timeout`，默认 `20` 秒，约束每个所选组件的检查调用；此值属于配置检查操作，不进入演进预算或实验身份。它们解析资源位置并收集组件输入声明，不读取输入内容；声明资源的存在性、类型和权限由后续环境检查验证，内容完整性仍由资源消费者验证。

`create_run(recipe, *, run_dir)` 新建运行，`resume_run(run_dir, *, recipe=None)` 恢复运行，均作为上下文管理器使用。进入上下文时取得运行所有权并完成或恢复准备，返回 `PreparedRun`；其 `run()` 进入现有 Kernel，`audit(snapshot_id, *, evaluation_id)` 显式进行 Test 审计。退出上下文释放所有权，此后不能继续调度。未取得所有权时报告运行忙，不执行准备或推进事实。

准备结果在非零演进时必须含真实 Train 和 Validation 任务。零演进保留 Validation 条件，并额外允许仅含真实 Test 任务的结果；不接受空任务或无 Validation 的 Train＋Test 组合。Test-only 使用 `PreparedRun.evaluate_frozen()`，调用 `run()` 或显式评估缺失的 Validation 时明确拒绝，不构造空 Validation 成绩。该例外不改变评分、权限、用量或候选采用逻辑。

`PreparedRun` 提供只读的 `run_id`、`root_id` 和 `directory`，不将私有准备结果暴露为优化反馈。接口返回、停止原因和恢复终态继续遵循 S-07；实际 Python 定义及内部交接见技术方案。

`load_recipe` 与 `normalize_recipe` 还接受 `components=True` 和取消回调。`components=False` 仅完成数据检查，返回的 ResolvedRecipe 不含已验证实现信息，不能代表组件或环境就绪。数据模式同时保留 Recipe 的基准目录，后续组件配置中的相对路径仍以该目录解析。公共装配仍强制校验；CLI 的 Recipe 准备与启动使用此数据入口，由装配在目录创建前执行自检和组件检查，避免同一次初始化重复自检。

缺价格时按 S-06 降级为 Token + WARN，保留配置意图并报告 `cost_limit_ignored` / `cost_unavailable`；只有 cost_limit、没有 token_limit 时也不阻断，不声称费用上限生效。S-20 的 `model.prices` 必须对此返回 warn，不得仅因配置费用限额要求完整价格而 fail；检查逻辑由 S-20 唯一维护。

`metering` 由组件配置/适配器声明，经 Recipe 校验和透传进入装配结果，归一化标记参与组件行为身份。取值、默认及 Target `requires_usage` 的独立语义归 S-06；不得从 Worker 是否存在或缺 usage 推断，不新增顶层预算模式开关。

### 3.2 加载与参数检查

YAML 文档须为字符串键的映射。重复键、未知公共字段、不支持的格式版本及不符合字段类型的值报配置错误；不能将布尔值解释为次数，数值时限须符合所属模块的有限值与范围约束。规范化配置只包含可持久化的 JSON 数据类型。

框架校验公共结构和运行参数；所选算子与适配器校验其 `config`，补齐并返回自身默认值。本次接入的内置组件须具备参数校验能力，自定义组件遵循相同边界。校验不得用删除未知字段或更换默认组件的方式掩盖错误。

错误携带配置字段路径及原因，例如 `orchestrator.operators.optimize.config.objective`。独立错误可合并报告；依赖前置结构的校验在前置错误修复后进行。配置检查通过不表示模型认证、网络服务或实际评测已经验证成功。

#### 3.2.1 可选输入资源声明

组件可提供类方法 `input_resources(config)`，接收配置检查结果的独立副本。Benchmark 使用 `resolve_config(config, *, base_dir)`，其他组件沿用 `normalize_config`。`input_resources` 返回 JSON 列表。每项仅含 `field`、`path`、`kind`：field 为组件 config 内的非空字段定位，path 为组件已解析的绝对本地路径，kind 为 file 或 directory。声明仅描述运行前需要读取的输入，不表示输出位置，不下载、创建资源或调用模型。文件内容的格式、哈希及评分协议仍由原准备流程核对。

框架在同一个受监督组件检查中收集并校验声明；非法结构、相对路径或不支持的资源类型构成组件配置错误。框架将组件引用位置与 field 拼接为完整诊断位置，不从字段名推断资源含义。组件未实现该方法表示未提供预检能力；返回空列表表示明确声明没有此类输入。旧组件保持兼容，缺少声明不构成配置错误。

`ResolvedRecipe.input_resources` 按组件引用位置保存列表或 null；整项为 null 表示尚未完成组件检查。该信息为本次校验的独立副本，不进入生效 Recipe、实现指纹或持久化运行身份。默认 doctor 不加载插件以获取声明；`--components` 和正式启动按统一顺序收集，资源检查规则见 S-20。

#### 3.2.2 算子引用与冻结身份

本节承接原 S-13 §3–4，目录 API 见 [S-01](S-01-operator-contracts.md#8-算子注册与查询)。 `load_recipe` 与 `normalize_recipe` 接受可选 `registry=None`。缺省使用内置目录；显式传入时仅查询该实例，调用方若需保留内置项可从 `builtin_registry()` 的返回值开始登记。领域入口可显式传专用目录。

算子引用使用互斥的 `use/config` 或 `module/name/config`，`config` 缺省为空映射，两种形式均可带受支持的 `metering`。显式引用无需注册，只有 `name` 或空 `module` 不具备简写语义。Target、Benchmark、Worker 使用完整引用。默认编排在 `orchestrator.operators` 要求六阶段齐全；各编排要求见 [S-21](S-21-orchestration.md)。

例如为 `orchestrator.operators.select` 填 `{use: my_selector, config: {}}`，装配只在 Select 阶段解析名称，并展开为登记的 `module/name`。未知名称和引用形态冲突在诊断中定位到 `operators.<stage>.use`，非法配置或额外字段定位到相应字段；这些错误先于所选组件校验和运行创建。展开后，短名与等价完整引用共用组件校验及行为身份；组件负责规范化其参数。

`ResolvedRecipe` 保存展开的完整引用和生效参数。恢复读取冻结绑定，额外提交 Recipe 时核对其生效配置与绑定。已有记录中的源码摘要按 [S-22](S-22-run-record-migration.md) 读取。

### 3.3 默认值与输入所有权

默认值由相应组件及公共配置契约维护，加载后形成独立的生效配置。YAML 和 Python 入口使用同一归一化过程，不修改调用方提供的对象。六步默认策略的行为沿用 [S-08](S-08-basic-operators.md)。

RRSI 使用 orchestrator.use=rrsi；参数位于 orchestrator.config，阶段绑定位于 orchestrator.operators。配置、轮次和证据规则由 library.orchestrators.rrsi 及 library._rrsi 维护，不在 Kernel 内保留旧算法分支。每轮候选数必须整除正的 max_attempts，缺失提案或筛查协议在派发前拒绝。

准备和恢复核对冻结编排、算子绑定与参数。运行记录格式与单运行锁见 [S-22](S-22-run-record-migration.md)。

生效值在运行准备时保存。阶段覆盖归一化后把已绑定阶段的实际 timeout 传给 Kernel 并纳入 run identity；等价的显式默认和继承视为同一行为值，不因写法不同产生冲突。恢复以保存值为准，不因后来修改默认值而改变旧运行。配置中声明尚未支持的拓扑或阶段能力时明确报告不支持。

### 3.4 路径基准

调用入口传入的 Recipe 文件路径先按调用方的当前目录定位，绝对路径直接使用；文件加载后，Recipe 内声明的外部资源相对路径以该文件所在目录为基准。受管文件和 Scope 模式相对于目标资产根目录解释。

例如 `/project/recipes/convolution.yaml` 中的资源路径 `../seeds` 指向 `/project/seeds`。无论从 `/project` 还是 `/tmp` 加载该文件，资源位置保持一致。Python 直接构造配置时显式提供资源基准目录。

仅解析声明为路径的字段。提示词、URL 和普通字符串保持原含义；插件内部路径由插件按同一资源基准解析。相对运行目录由调用入口解释，不混入 Recipe 的资源基准。

### 3.5 模型与凭据

Recipe 保存模型行为配置及凭据环境变量名称，例如 `api_key_env`。实际密钥在需要构建客户端时取得，不进入归一化配置、错误回显或正式记录。配置检查不发送认证探测请求。

调用入口可以加载本地 `.env` 提供凭据，但不能静默覆盖 Recipe 中的模型、服务地址或预算参数。恢复时允许同一凭据引用取得更新后的密钥；模型及服务配置仍受运行身份核对约束。

### 3.6 统一校验与准备顺序

本节按 [Recipe 设计（当前设计）](../designs/D-20261105-recipe-assembly/design.md) 扩展现有加载与装配。Recipe 与 Experiment 使用同一数据检查及组件校验核心，两类输入共享以下顺序。

| 阶段 | 输入与检查 | 通过后的动作 |
| --- | --- | --- |
| 数据 | 校验结构、字段类型、有效算子引用、互斥模式、Scope 与路径规则；不 import 所选组件 | 形成独立的内存配置及资源计划 |
| 最小范围自检 | 使用 S-10 启动短命进程，确认可观察、可终止、可回收及探测资源清理完成 | 允许开始组件检查 |
| 组件 | 仅在有界受管子进程中导入所选组件，检查参数、必要方法、retry_safe、所需能力及 [Diagnose 与 Optimize 的交接声明](S-01-operator-contracts.md#32-diagnose-与-optimize) | 形成归一化配置、输入资源声明及实现身份 |
| 完整环境 | 按 S-20 检查本次操作实际需要的环境、凭据引用、输入资源及目标目录条件 | 允许进入资源准备 |
| 资源准备 | 创建业务目录、准备数据、捕获快照及固定正式身份 | 按 §4 保存准备交接 |

最小范围自检是组件阶段前置条件，四阶段分类仍为数据、组件、完整环境、资源准备。公共装配控制阶段顺序；每次启动重新自检，不复用先前 doctor 的结论。同一次 Experiment 命令在内部传递已校验计划，不在准备、初始化和运行阶段重复检查；准备生成的 Recipe 必须与计划一致。数据错误阻断依赖检查，独立字段和不依赖配置的环境问题仍应汇总。

数据、最小范围自检、组件、完整环境四项全部通过前，框架不创建业务目录、不下载、不捕获快照、不调用模型。自检与组件检查可以使用受管临时资源；组件导入和配置检查执行可信第三方代码，同账户子进程不提供文件或网络安全隔离。S-11 §4.1 的不加载题库、不联网、不发起模型调用要求是组件应遵守的契约，不是框架可强制隔离任意插件的保证。

Experiment 先生成内存 Recipe 与资源计划，再调用同一校验核心。尚未生成的资源校验其来源和计划约束，不要求提前创建将来路径；既有输入按本次操作校验可读性。校验结果携带字段路径、原因及依赖阻断信息，公共输出按 S-20 脱敏。组件检查使用 validation_timeout 默认 5 秒；检查失败、超时或取消后先按 S-10 确认终止，再返回失败。

资源准备仅使用校验后的计划。恢复使用已保存的配置和身份，不重新准备已有正式资源；只读报告不进入本流程。校验结果不改变 E/C/S 身份、迁移或 Fork 的边界，后续 Fork 设计单独维护这些能力。

Experiment 先生成内存 Recipe 与资源计划，再调用同一校验核心。尚未生成的资源校验其来源和计划约束，不要求提前创建将来路径；既有输入按本次操作校验可读性。校验结果携带字段路径、原因及依赖阻断信息，公共输出按 S-20 脱敏。组件检查使用 validation_timeout 默认 20 秒；检查失败、超时或取消后先按 S-10 确认终止，再返回失败。

### 3.7 Experiment 配置与编译

CLI 与 RSI Lab 接受的正式 Experiment YAML 文件最大为 256 KiB（262,144 字节，含注释）。正式 Experiment 使用 `schema_version: 3` 的单 YAML，声明本次 Harness、Benchmark、Worker、编排、可配置阶段、资源、评测和停止条件。准备从该文档生成内存 Recipe，再做共享组件校验。直接 Recipe 的 `schema_version: 1` 继续有效。

#### 3.7.1 Schema、文件内复用与来源

Experiment 与直接 Recipe 支持本文件内的锚点、别名和 `<<` 映射合并。本层显式值覆盖合并值。同一映射的重复显式键、非字符串键、循环别名、非 JSON 值及非有限数均拒绝。合并后执行普通组件和阶段校验。

以完整正式文档为入口。案例目录与 wheel 中的官方 YAML 由 `config/official_cases.json` 通过 `builtin:<case>/<config>.yaml` 定位。使用 Harness 的注册能力和资源默认值时，按注册契约装配。自定义组件路径内联在 `agent.components`。数据、Benchmark bundle、Harness 环境、预算价格表和运行源归档等资源相对路径以本文件为基准；凭据只保存环境变量名。

Experiment 要求 `schema_version: 3`，并校验每个配置对象的允许字段。运行限制写入 `loop`，编排参数写入 `orchestrator.config`，算子参数写入具体绑定的 `config`。

### 3.7.2 Benchmark 与资源选择

单 YAML 对应单实验，Benchmark 与规模由 YAML 字段选择。Experiment 的 `benchmark` 和 Recipe 的 `evaluation.benchmark` 共享选择形状。SearchQA 的两种评分协议用命名 `variant` 区分，各 Benchmark 的采样选项、切分校验与数据准备由对应实现或数据模块负责。注册表根据名称和 variant 绑定实现及配置。正式准备直接生成目标数据和 Recipe。非零轮 ACE 在生成的 Recipe 中以内部 `module/name` 装配评分包装，保留选中的 Benchmark 在 `evaluation.benchmark.config.benchmark` 中。Experiment 将生成资源登记到内层 Benchmark 的 `config` 字段。

SearchQA、HotpotQA、MRQA NQ、MRQA TriviaQA 和 MuSiQue 接受 `benchmark.config.source: local` 与 `benchmark.config.splits`。切分路径相对声明文件，Test 为必填。Train 与演进的切分要求见 [S-15 §8](S-15-agent-components.md#8-自备问答数据)。counts 缺省时从文件导出，显式 counts 作为断言。seed 可用于训练采样，缺省为 0。计划验证数据并冻结原始文件摘要。准备时重新核对摘要，写入有序任务文件和 manifest。输入发布后，恢复使用运行目录中的准备产物。输入发布前的恢复会核对已记录的原始摘要。

资源 profile 默认值、Target 的 `reasoning_effort`/`llm_max_retries` 透传及任务选项限制归 [S-15 §1](S-15-agent-components.md#1-快照-target)。隔离执行遵循 [S-10](S-10-managed-execution.md)，任务镜像缺失不自动拉取或降级到宿主 shell。

JiuwenSwarm 旧 text 基线只接受精确的 `prompt: [prompts/system.md]`，Readonly 为空，`agent.yaml` 为 NoAccess。公开研究配方及 HotpotQA 自检使用 S-15 §13 的 resources 范围。自检配方随正式示例分发。

#### 3.7.3 组件授权与策略装配

可选 `evolution` 声明 `strategy`、`editable_components`、`readonly_components`；liteagent省略时保留旧 Prompt 演进。能力准入来自可信Harness及对应实际加载能力，不能由候选或`model_api`开关声明。liteagent组件演进使用隔离的`benchmark-evolution` profile；Jiuwen旧text只允许精确prompt:[prompts/system.md]，当前公开resources按S_15 §13从YAML编译prompt/skill/资源选择范围，不固定两个文件。两类组件列表必须互斥，Editable 非空。

Jiuwen非零演进必须显式声明policy。旧text的Readonly为空且agent.yaml固定；resources以YAML声明的组件/Editable/Readonly/modules编译原Scope，config/config.yaml、components.yaml和未匹配路径不因资源选择扩大可见面。GEPA/ACE/OPRO及component_rca使用无工具AgentClient；前三者保留单指令对象，component/AHE可使用已有多资源加载能力。AHE 诊断和编辑选择 LiteAgent Worker。该 Worker 独立于 JiuwenSwarm Target 的运行环境。Target read_file许可不传给Worker；所有方法复用既有编排和选择，不创建执行循环。

资源类别默认来自所选 Harness 的 `resources.yaml`。显式声明须采用后端已注册的类别名，各路径必须落在同名类别的范围内。路径可为具体文件、`目录/**` 或一级 Skill 正文模式 `skills/*/SKILL.md`。跨组件路径不得重叠。冻结的 `components.yaml` 始终 NoAccess，供报告和资源迁移读取。后端注册、执行和验证契约见 [S-15](S-15-agent-components.md#接入不变量)。

可选 `modules` 将模块名映射到具体文件列表，文件必须属于 `editable_components`。实际可编辑范围是这些文件的并集，不是模块轮流迭代；省略或 `{}` 时使用组件路径。各策略对现有文件与新建文件的处理见 [S-08 §3.8–3.9](S-08-basic-operators.md#38-benchmark-文本资源策略)。

`skillopt` 使用独立编排且仅观察和修改 Skill；`bounded_patch` 支持单类或联合组件；`component_rca` 复用相同资源权限与 `modules`，参数 `edit_budget`、`max_evidence_chars`、`objective` 及算子行为归 S-08。在正式文档中显式选择 Diagnose、Optimize，并把相应策略和组件参数写入绑定。模板生成可物化这些绑定。未知字段或类别、跨策略参数、非单轮 Worker 或缺少 Task 隔离均在模型调用前拒绝。

工具、代码、配置按实际路径识别，要求 `target.trusted_model_gateway=true`，组件改名不能绕过检查。网关的隔离、`model_only_network`、`chat_completions` 及 Worker 禁用条件归 S-15。需要结构检查时在正式文档中选择相应 Filter。

**编辑范围查询。** `query_experiment_scope` 接收已解析的单文件 Experiment 和创建模板时选用的策略，复用 Recipe 的组件校验与策略编译。查询以 Target Harness 的声明和 `instruction_file` 为准。自定义组件声明从 `agent.components` 读取。目录查询返回路径规则与方法可用性；选中模板后可通过 Harness 的 `resource_inventory` 只读枚举所用 profile 的初始文件，包括通配规则的实际匹配项。AHE 要求已注册文件清单，目录阶段只判断注册与规则，选中后还须有符合规则和权限的初始文件。指令方法允许 Harness 仅注册指令路径。已注册清单时，选择指令方法后还会核对初始文件。

沿用模板时保留原策略和路径规则。指令方法的编辑范围固定为 Target 的实际指令文件；该文件须在模板的可编辑范围内。AHE 接收选择的具体文件，保留文件的组件和模块归属，并在服务端再次验证所选文件属于模板的有效范围及初始资源。当指令文件对本次 AHE Filter 不可见时，由 Target 的候选校验检查完整资源。RSI Lab 的表单预览和保存校验同一份展开后的 YAML，并核对 YAML 编译出的范围。

**冻结评估。** 资源迁移、`benchmark-initial` 和 [Hello World 自检](../../../examples/hello_world/README.md) 在范围查询中显示为冻结评估。冻结模板限制为零次演进。RSI Lab 从普通模板生成零次尝试配置时，按生效的评测编排校验 Scope。独立评测的恢复沿用记录的操作。


**原生方法装配。** `evolution.strategy` 可选择 GEPA、ACE、OPRO 或 AHE；算法参数放 `orchestrator.config`，由方法校验，不能与 `training` 同用。零尝试不装配搜索；使用全量题池时要求显式尝试上限，其余情况可按方法派生。GEPA、ACE、OPRO 使用登记的单一指令文件，准备核对合法路径、组件归属、非空 UTF-8 及方法声明的一致性。AHE 由资源声明和 Scope 编译编辑对象，省略方法 Recipe 的 AHE Experiment 使用 `AHELiteAgentMutator`，从 `agent.worker` 取操作能力、模型和各操作预算。命令编辑使用 `AHEAgenticMutator` 的 `optimize.config.agent` 与 `timeout`，切换命令后端时替换整块 `agent`。已冻结实验按归档中的算子绑定和 Worker 选项恢复，裁决与交付见 [S-08](S-08-basic-operators.md) 和 [S-21](S-21-orchestration.md)。外部编辑器可执行性由 [S-20](S-20-doctor.md) 交接。

原 S-12 的 Train epoch 配置集中于 [§3.8](#38-train-epoch-训练装配)，实际采样见 [S-08](S-08-basic-operators.md#321-train-epoch-采样)。使用共享基线时须核对零候选、无迁移来源、相同初始资源、Task 模型及设置、运行种子、评估协议、题目成员与顺序。优化配置、Worker 和搜索预算可随方法变化；同条件已有结果可复用，冻结输入继续按原身份读取。

#### 3.7.4 正式配置与兼容范围

公开研究按问题在 `experiments/<研究目录>/*.yaml` 平铺。每份 YAML 是一个完整的 V3 Experiment，直接声明 Benchmark、Harness、策略、Scope 与预算。正式示例由 `config/official_cases.json` 登记。Lab 的模板发现、方法默认值和旧标识解析归 [S-30](S-30-harness-base.md)。

[SearchQA 正式配置](../../../examples/searchqa_harness/README.md)通过 `builtin:searchqa/searchqa.yaml` 选择。用 `evaluate` 评测初始 Harness，用 `run` 执行演进。新运行记录所选操作，恢复读取冻结的配置及运行环境。

profile复用native初始资源字节；旧benchmark-initial仍强制零候选。compare-flashrsi及baseline-32k公开入口已删除，必要旧协议与V1父本保存在tests/fixtures/liteagent-isolated-baseline，不增加公开路径转发。公共Runner的评估阶段与计量分别遵循[S-07](S-07-kernel-runtime.md)和[S-06](S-06-call-metering.md)：根Validation、Train、父本重评Validation、候选Validation和选中版本Test的请求还受轮数与重试影响，预算为已观察软预算。

#### 3.7.5 冻结资源迁移配置

`transfer_from` 指向已完成的来源运行，相对于配置文件解析，要求 `loop.max_attempts: 0`。输入准备读取归档的完成状态和 `selected_version`，从快照存储取得选中的资源。省略 `transfer_resources` 时，历史入口仅允许迁移 `prompts/system.md`。若来源修改了其他资源，准备阶段要求显式声明所选组件。

`transfer_resources` 选择冻结资源声明中非空且不重复的组件。目标输入按选中快照覆盖这些组件，包括增删文件、文件字节和可执行位。漏选有变化的组件会失败。固定文件在目标和来源初始快照中的字节和可执行位必须一致。

装配先解析受管环境，再比较来源与目标的完整 Target 配置，包括模型引用、预算、镜像及受管路径。准备阶段还核对 Target 适配器身份。目标 Benchmark 仍按目标配置准备和评分，来源任务及评分留在原归档。

`transfer-provenance.json` 记录来源运行、初始和选中快照、文件摘要与可执行位、删除路径和 Target 绑定。新运行以准备后的资源创建自己的初始快照，并以评估编排执行 Test。恢复依据该运行的提交记录。 [执行与恢复](S-12-unified-cli.md#310-experiment-执行模式与最终留出)

当前配置入口与 SearchQA 到 NQ、SearchQA 到 TriviaQA、HotpotQA 到 MuSiQue 的历史配方位置见 [冻结迁移操作指南](../../../docs/zh/how-to/manage-runs.md#评估冻结-harness-的迁移)。单文件入口可通过 `transfer_method` 指定源方法，必须同时声明 `transfer_resources`。框架核验源 Recipe 的方法，并记录 `source_method`。省略该字段时沿用历史 V1 接受规则。

`transfer_from` 采用各配方中声明的源运行路径。Compose 路径 `/work` 指向宿主 `local_runs/`。源任务完成后，目标通过 `corsi evaluate` 执行 Test。

历史批次恢复使用自己的冻结配置与原镜像，不因默认 YAML 更新而改写 input/run。

### 3.8 Train epoch 训练装配

AIME、SearchQA 及四种官方上下文 QA 的 Experiment 中，三个 `benchmark.counts` 可同时填 `all`，使用固定发布中符合角色和排除规则的完整题池。正式准备清单保存具体题数。全量配置用显式 `loop.max_attempts`，不使用 epoch 调度时声明 `training: null`。SearchQA 全量方法配方默认三轮，且不设累计 Token 上限。固定包保留既有成员。[SearchQA 方法变体](../../../examples/searchqa_harness/README.md#方法变体与配对基线)

正式 benchmark 演进用正整数 `training.num_epochs` 和 `training.batch_size` 声明完整 Train 遍历。具体顺序、尾批与重建见 [S-08 §3.2.1](S-08-basic-operators.md#321-train-epoch-采样)。

尝试上限派生为 `num_epochs * ceil(train_count / batch_size)`。基线和冻结迁移以 `loop.max_attempts=0` 禁用训练；显式非零上限与派生次数不一致时报错，不静默截断。epoch 配置拒绝旧 `sample_size`，正式入口不提供独立随机抽样开关。

启用 epoch 时必须显式绑定 `library.common.operators.rollout.epoch_batch:EpochBatchSampler`。装配使用原 `RolloutOperator/RolloutPlan` 接口，按 Runner 的 `attempt-N` 身份计算 epoch 与批次，不增加持久游标或内核循环。每批重新执行当前所选父本，不返回 `reuse_result_id`。恢复复用已归档阶段，未提交阶段重算得到相同批次。原 A 公共随机算子仍供历史 Recipe 和其他消费者使用。

这里的 epoch 是 Train 分批遍历，不是 SkillOpt 的慢更新或 meta-skill 算法；后者限制见 [S-08](S-08-basic-operators.md#38-benchmark-文本资源策略)。训练完成统计属于[阅读层设计（当前设计）](../designs/D-20261109-run-views/design.md)，不以尝试上限推断完整覆盖或演进收益。

### 3.9 显式绑定、准备与冻结

作者在 `orchestrator.use` 选择方法，在 `orchestrator.config` 填方法参数，在 `orchestrator.operators` 选定各可配置阶段的具体实现。固定阶段由编排器契约展开。GEPA 的算法阈值仅用 `orchestrator.config.max_metric_calls` 声明。组件按自身契约补齐可选默认参数。Lab 创建模板时将算子和方法参数物化到文件，预览、保存和启动使用正式加载入口。

| 编排入口 | 必填的可配置阶段 | 固定实现 |
| --- | --- | --- |
| GEPA（`population`） | Select、Rollout、Diagnose、Optimize、Filter、Gate | 无 |
| ACE（`ace`） | Rollout、Diagnose、Optimize、Filter | 无，编排器直接使用 current 并保留通过 Filter 的更新 |
| AHE（`ahe`） | Rollout、Diagnose、Optimize、Filter | Gate 由该编排入口绑定为 `ahe_attribution_gate` |

新配方提供固定阶段时，在准备阶段按 `orchestrator.operators.<阶段>` 报错，例如 `orchestrator.operators.gate`。配置未调用的阶段或漏填可配置阶段也按该字段报错。阶段时限可配置到固定实现所在阶段，未调用的阶段时限按 `loop.stage_overrides.<阶段>` 报错。冻结 Recipe 记录展开后的实现。恢复先核对冻结的固定绑定与当前声明。身份不一致时在调度前拒绝。

群体使用 `orchestrator.use: artifact_group`。当前装配仍要求六个阶段绑定。Select、Rollout、Diagnose 为装配占位，群体编排直接读取任务与父阵容并构造诊断，不派发这三个算子调用。群体 Optimize 可绑定 `artifact_single_agent` 或 `artifact_single_patch`。`artifact_single_agent` 通过绑定的 `config.session.enabled` 开启按角色续接。装配时并发上限须容纳声明的候选并发，已声明人数时按 `min(num_agents, optimization_workers)` 校验两项额度，省略人数时按 `optimization_workers` 校验。Tetris 的轮数与时限见 [案例 Recipe](../../../examples/tetris_group/recipe.yaml)，轮内行为见 [S-21 群体产物编排](S-21-orchestration.md#14-群体产物编排)。

GEPA 与 ACE 的绑定声明 Target 指令路径。OPRO Recipe 只在 Scope 声明可编辑文本，算法从初始快照解析并冻结完整集合。Harness Experiment 把 Target 登记的指令文件编译到 Scope。本地 QA OPRO 可只提供 Train 和 Test，并用同一配置通过 `evaluate` 运行 Test 基线。AHE 直接绑定 AHEDebugger 和选定的 AHEAgenticMutator 或 AHELiteAgentMutator，Worker 按实际编辑器能力装配。Optimize 绑定可带 `workspace` 文件操作上限和注册资源校验器。绑定的实现、配置、计量声明及工作区政策进入冻结身份。

内核按归一化的 Worker 操作和后端解析 `worker_edit`。内置 AHE 编辑要求 LiteAgent Worker。冻结 Experiment 包含所选 Worker 的后端、镜像、启用的操作和编辑预算。操作契约见 [S-15](S-15-agent-components.md)。

零轮配置声明 `orchestrator.use: evaluation` 和空算子表，只准备 Target、Benchmark 与评测资源。声明 `mode` 时，`evolution` 使用 `run`，`baseline` 和 `transfer` 使用 `evaluate`。自动时限读取实际任务数、单题和 Worker 时限以及已校验的算法参数，显式时限优先。

`reports/experiment.yaml` 和 `reports/experiment.json` 保存完整的生效配置及其摘要，来源列表记录原 YAML 摘要。预处理后的 `input/recipe.yaml` 记录正式执行配方。恢复核对冻结记录及运行身份；无需重新读取源 YAML 或模板。历史 V1 和 V2 归档核验原摘要，V2 另保留原选择及来源身份。迁移评测交叉核验冻结源方法和归档实施身份。

## 4. 公共装配与准备交接

`kernel.assembly` 创建底座并连接现有 Kernel。SearchQA 的 Experiment YAML 由运行装配生成 Recipe，Benchmark 负责任务准备与评分。

### 4.1 所选组件与运行资源

公共装配解析本次选中的算子、TargetAdapter、Benchmark 和模型实现，检查必要方法、参数契约及可用能力，不要求扫描全部插件。组件校验与实例化须区分：参数检查不加载题库、不联网，也不发起模型调用。

用户配置与运行信息分别提供，组件参数不能覆盖框架注入的运行身份或产物归属。框架保存所选绑定与生效参数，恢复继续按 S-07 核对。涉及插件代码执行的检查具有有限时限；实际执行边界遵循 [S-10](S-10-managed-execution.md)。

内置六种高阶策略通过与基础策略相同的 `use` 或 `module/name/config` 入口加载。能力与参数检查遵循以下条件：

- Diagnose/Optimize 声明 `model` 时，需要 Worker。
- Filter 可声明 `probe`；`ask` 能力仍不支持。
- `orchestrator.operators.probe_gate` 已退出，按普通未知字段校验拒绝；仅解析配置或执行完整组件校验均报该路径的 Unknown field，在数据准备与运行目录创建前退出。不静默转换，也不因 Filter 类型不同而接受旧角色。
- 策略阈值由各算子的 `normalize_config` 校验，装配器不推断业务阈值。

### 4.2 准备结果与所有权

框架建立记录、快照和权限对象，捕获初始资产，调用 Benchmark 准备入口并校验其结果，再建立评估与计量服务、连接 Kernel。Benchmark 准备结果的公共任务、私有资料及评估条件边界见 [S-05 的准备交接](S-05-evaluation-engine.md#34-benchmark-准备交接)。

算子组合、权限和预算由公共装配掌握。Benchmark 不创建 Kernel、不选择算子、不扩大 Scope；Target 按指定快照执行。任务准备结果须保存实际成员、内容身份和资源引用；仅保存生成种子不能替代这些事实。

公共装配句柄提供 `run()`、`evaluate(snapshot_id, split, evaluation_id=...)` 和 `audit()`。显式评估的身份、用途隔离和 Test 前置条件由 S-12 定义。新建和恢复可接受取消回调，准备阶段与 Kernel 使用同一取消状态。

### 4.3 准备提交与失败

同一运行所有权覆盖初始化及向 Kernel 的交接。依次固定运行身份与生效配置、保存根快照、保存任务及资源准备结果，最后提交准备完成事实。每个完成点沿用正式记录的幂等保存保证。

准备中断后核对原身份与已提交结果。完整步骤可复用，未完成步骤只在旧执行已结束且可以安全重复时继续；部分文件存在不表示准备完成。保存失败处理原提交，不为补写事实重复外部调用。时限、停止确认和固定截止时间遵循 S-07、S-10，不因准备重试或恢复重新计时。

## 5. 新建与恢复

Experiment 保存展开且无 `extends` 的源配置 `reports/experiment.yaml`，并在 `reports/experiment.json` 记录源身份与实际操作。新运行用 `operation_sha256` 绑定源配置摘要与操作。准备成功后发布生效的 `input/recipe.yaml` 和资源，由 `reports/input.json` 保存 Recipe 摘要。恢复核对冻结源配置、操作摘要（如有）和已发布 Recipe。尚未发布 `input/` 时，从冻结配置按原操作继续准备。已有目录缺少受管 Recipe 时保留现场并报错。操作语义见 [S-12 §3.10](S-12-unified-cli.md#310-experiment-执行模式与最终留出)。

公共入口显式区分新建和恢复。新建依据配置分配新身份；已有运行目录或包含无关内容的目录报冲突，不覆盖已有内容。恢复打开指定运行，从正式记录取得原身份、生效配置及完成位置。

已完成初始化的运行优先使用保存的根快照与任务资源，不要求原始 Recipe 文件或种子目录仍然存在。组件实现和必要环境仍须可用。资源存在性按本次操作实际消费的输入检查，恢复不要求已捕获的源文件仍存在。初始化尚未完成且缺少必要输入时报告缺失，不将当前源文件静默当作原运行输入。

恢复时额外提供 Recipe，则按生效语义比较影响行为的内容。YAML 注释、键顺序和等价路径写法不造成配置冲突；更换模型、算子、任务或预算时报告差异，另建运行。阶段覆盖、metering 及预算均核对归一化后的行为值；实际变化拒绝，不能通过恢复换用新值。已有终态及固定截止时间沿用 S-07，不能通过恢复重开已结束运行。

## 6. 限制与兼容

统一恢复入口读取 Recipe 初始化记录。只有旧 `scenario.json` 的运行继续使用旧场景入口；统一入口报告缺少 Recipe 运行身份，保留已有内容。自定义组件须实现参数校验及其角色要求的准备、运行绑定方法。

首版不要求复制全部插件源码、构建自包含运行环境或支持运行目录搬迁。运行身份核对支持已声明的实现及环境条件，不构成任意机器上的完全复现保证。统一 CLI 接入见 [S-12](S-12-unified-cli.md)；自动发现、多阶段与可选阶段能力仍属于后续范围。

stage_overrides、组件引用 metering 及费用降级已进入装配。费用策略与价格快照保存后固定；恢复不因补齐外部价格静默启用费用上限。旧 identity 缺少 metering 或组件默认 sandbox 字段时仍报告 RunConflict，不自动迁移；继续旧运行应使用匹配的旧实现，新语义需新建运行。缺阶段 deadline 的恢复边界见 S-07。

## 7. 关联与验证索引

技术方案见 [Recipe 解析与公共装配方案（当前设计）](../designs/D-20261105-recipe-assembly/design.md)。下列行为作为开发验收依据，实际执行记录见 [Recipe 实施记录（当前设计）](../designs/D-20261105-recipe-assembly/design.md)。

- **R-01** 等价 YAML 与 Python 配置得到相同生效内容；调用方原对象不被修改。
- **R-02** 重复键、未知公共字段、非法数值和组件参数错误可定位，配置检查不创建正式运行或调用模型。
- **R-03** 从不同工作目录读取同一 Recipe 定位到相同资源，Scope 仍以目标根目录为基准。
- **R-04** SearchQA 的算子、权限、模型与预算由公共装配绑定。Benchmark 维护任务准备与判分。
- **R-05** 准备各提交窗口中断后，只复用完整结果，不把部分任务当作完整计划，不产生第二个运行身份。
- **R-06** 同配置新运行具有独立记录；恢复原运行沿用固定任务、阶段结果、预算和截止时间。
- **R-07** 初始化完成后删除原配方或改变原始种子，不影响从已保存输入恢复；行为配置或必要运行条件变化能定位冲突。
- **R-08** 持久化产物不含凭据值；同一凭据引用可更新密钥，环境文件不覆盖模型及预算配置。

- **RC-01** YAML/Python 省略、空映射、六阶段覆盖和显式默认形成相同生效值；未覆盖继承，原对象不变，准备及全局重试不变。
- **RC-02** 未知阶段/字段、空项、null、bool、0、负值、非有限 timeout 及阶段 retry/budget 在数据检查拒绝，错误定位字段，不创建资源或启动模型；合法值完整传给 Kernel。
- **RC-03** 恢复接受等价覆盖/继承，拒绝实际 timeout、metering 或预算变化；已保存 deadline 不重算。
- **RC-04** 缺价格的 cost_limit 经 doctor/启动预检为 warn，分别覆盖有/无 token_limit；报告有效限额和降级原因，不承诺费用控制。
- **RC-05** metering 声明透传并参与身份；未声明及 requires_usage 的处理遵循 S-06，不从缺 usage 推断或自动改变 Target 契约。

### 7.1 并发名称与运行事件生命周期

loop.concurrency.max_operator_calls 限制算子调用，max_active_workers 限制正在工作的 Worker，默认均为 1。等待子评测的外层 Worker 会让出工作名额，恢复工作前重新取得。历史 calls/executions 可等价读取，归一化输出使用新名称；同时提供不同值时拒绝。保存的 Recipe 与运行身份保持原字节和原字段，通过语义对照允许等价新名称恢复，修改上限仍拒绝。

Experiment YAML 同样接受 `loop.concurrency`，通过同一 concurrency_options 校验并传入编译后的 Recipe，不在 Lab 的启动入口丢弃该配置。未配置时保持既有串行默认。Lab 的两个可选输入只覆盖填写的字段，其他字段继承模板；运行详情以正式保存的 Recipe 身份显示实际值，身份建立前不虚构默认值。上限只限制已有并发算法，不把串行算法自动改为并行。

装配入口在 run 身份和 Archive 确定后创建事件服务，准备执行和 Kernel 共用该服务，退出运行上下文后统一刷新关闭。日志作用域不创建事件服务；只读报告不打开可写运行入口。

## 模型 Worker

公开 Experiment 可用 `agent.worker.kind: llm` 选择模型 Worker：算子的 `ctx.model` 即 Worker 的模型本身（`EnvironmentModelClient`），供以自己的消息调用模型或自行运行带工具 Agent 的算子使用。它接受 `api_key_env`、`base_url_env`、`model_env` 三个环境变量名、`client_provider`（默认 `OpenAI`）及 `AgentCoreClient` 的调用设置，`timeout` 默认 `600`；其余字段（包括 Harness Worker 的选项）被拒绝。模型、端点与密钥在算子进程内按这些环境变量解析，端点与密钥不进入 Recipe 和运行身份。模型 Worker 可用 `agent.worker.models` 声明命名模型：非空映射，每项按 Worker 的模型同样配置和检查，编译为 Recipe 的 `worker.models`，算子从 `ctx.models` 按名称取用；Harness Worker 不接受 `models`。模型 Worker 没有轮次，不适用资源演进的单轮文本 Worker 要求，方法自身的检查照常执行。未设置 `kind` 时仍为 Harness Worker，编译出的 Recipe 与此前相同。

## JiuwenSwarm Worker 执行方式冻结

公开 Experiment 可用 `agent.worker.execution: process` 显式选择进程 Worker，此时不继承 Target 镜像。实际 Worker 为 JiuwenSwarm 时，默认使用 Broker，已配置本地 Worker 环境的情况除外。新 Recipe 将该选择存为 AgentClient 的 `worker_execution`，实际工厂、流式网关与选项检查消费同一值。历史 Recipe 缺少该内部字段时按 process 解释，不能用当前 Harness 注册表的能力改变已有运行。公开 Experiment 不接受内部 worker_execution 字段。Broker 模式必须提供 Task 镜像，不自动降级为 process；其后端环境由 Task 镜像持有。

源码 Target 的来源与构建身份在准备时冻结。JiuwenSwarm 基线文件清单独立保存并以摘要绑定，避免把完整源码清单嵌入单文件配置。准备与执行的身份、候选和恢复约束见 [Agent 组件规约](S-15-agent-components.md#jiuwenswarm-统一-broker-worker-与源码-target)。

#### 3.1.2 Python 输入与运行入口

`load_recipe(path, *, registry=None, validation_timeout=20)` 读取 YAML；`normalize_recipe(mapping, *, base_dir, registry=None, validation_timeout=20)` 接收 Python 映射。`registry` 缺省使用独立内置注册表，传入时仅使用指定实例；生效配置保存展开后的引用，装配及恢复无需原注册表。二者返回 `ResolvedRecipe`，保存独立的生效配置与已核对实现信息。两种入口均支持关键字参数 `validation_timeout`，默认 `20` 秒，约束每个所选组件的检查调用；此值属于配置检查操作，不进入演进预算或实验身份。它们解析资源位置并收集组件输入声明，不读取输入内容；声明资源的存在性、类型和权限由后续环境检查验证，内容完整性仍由资源消费者验证。

## 可选 tree_exploration 配方

orchestrator.use=tree_exploration；配置 parents_per_round=4、optimization_workers=4、evaluation_workers=1，均为正整数。Select 必须声明 multiple_parents 并与父本数量一致，loop.concurrency 两项容量至少覆盖实际并行分支与 evaluation_workers。max_attempts 在此模式表示轮数。旧 default 及已冻结配方不改写。CANN 的 prepare_seed/build_recipe 与 CLI 显式选择同名模式，前端模板暂不切换。并行任务文件随已有 task 目录进入 wheel，开发指南作为 wheel 资源声明。

## 模型 Trainer 装配

Recipe 可通过 `trainer` 绑定训练后端。装配时冻结其实现身份，并从 Val 和 Test 任务生成内容哈希索引。Diagnose 可读取模型目录，Optimize 可用 Trainer 提交数据和训练配方。框架在派发训练前过滤数据，并持久化训练回执。恢复时，同一逻辑训练调用复用已保存的回执并校验对应的权重内容。 [模型参数演进规约](S-37-model-rsi.md)
