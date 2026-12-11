---
title: 调用用量与预算规约
author: zhangzhongteng
author_email: zhangzhongteng1@huawei.com
type: S
id: S-06-call-metering
modules:
- metering
files:
- src/corsi/substrate/metering/llm_meter.py
- src/corsi/substrate/metering/agent_core_meter.py
- src/corsi/substrate/metering/model_client.py
- src/corsi/substrate/metering/pricing.py
- src/corsi/substrate/metering/external_agent_meter.py
- src/corsi/kernel/execution/worker_model.py
- config/model_prices.example.yaml
- src/corsi/substrate/storage/run_events.py
- src/corsi/reports/usage.py
---


# 调用用量与预算规约

实施决策、验证及遗留见 [usage-budgets（当前设计）](../designs/D-20261105-metering/design.md)；本规约不以测试记录代替契约，也不重复维护开发进度。

本规约定义框架可观察调用的用途关联、Token 归一化、费用计算、持久化去重与预算停止。只累计提供方或本地模型网关返回的可见 usage；缺失记录 `usage_unknown` 并 WARN，不因缺失本身停止。Recipe 固定显式计量标记；正式保存的可见事实用于 settled 预算，未知调用保留未覆盖范围。

显式要求用量的原生 Agent 场景例外见 S-15：Target 的 token_usage.complete 保留外部整体未知语义；Worker 客户端声明 corsi.external-agent.v1 后，经绑定的 ModelCalls 包装器采集聚合账单与实际可观察调用次数。开始凭据先于后端启动持久化，执行器确认终止后将没有完成事实的调用转为未知用量。重复收集幂等，已完成调用不因恢复重新执行。普通适配器及 agent-core 模型路径同样遵循本规约的可见用量与缺失处理。

## 1. 范围与职责

开销按用途归属，执行阶段独立记录。调用上下文由底座建立，携带 `run_id`、适用的 `attempt_id`、`evaluation_id`、快照及任务关联、阶段和用途。并发调用分别保存上下文，避免将其他运行或阶段的消耗计入当前调用。

- `worker_usage`：为生成或判断改进方案而发生的研发开销，包括 Diagnose 分析、Optimize 生成修改等模型调用。
- `target_usage`：被评估对象完成任务的执行开销。Rollout 或 Filter 发起的 Target 执行也归此类。
- `grading_usage`：Benchmark 为判分产生的模型调用开销。

run 总开销汇总实际登记的三类消耗。版本推理成本只使用对应 Target 执行数据。代码 Target 可以没有模型调用，但仍有执行耗时。模型调用次数、Token 用量和耗时分别表达，不通过一个指标推断另一个指标。

阶段调用与成本比较按以下规则处理：

- **诊断与修改：**Diagnose 和 Optimize 的模型调用归入 `worker_usage`，分别记录 stage、attempt、父本与执行身份；失败不回退实际用量。
- **Train 探测：**TrainProbe 通过现有 Target/Benchmark 评估链路登记实际调用；复用持久化结果不重复登记。
- **成本比较：**目标推理成本采用 Benchmark 明确声明的指标及单位；优化器模型费用来自计量模块和外部价格文件。两者不得混用，缺失目标成本不能按零比较。

## 2. 核心对象与不变量

CallContext 绑定运行、尝试、评估及用途。UsageMeter 保存归一化计量和共享预算状态，UsageRecorder 将事实关联到 Archive；PriceCatalog 提供运行期间固定的价格依据。原始用量、归一化用量和费用估算分别保存。

### 2.1 不变量

- **I-1** 累计 Token 使用完整输入加输出；缓存分类和已包含的推理 Token 不重复叠加。
- **I-2** 同一可观察请求只计量一次；真实重请求产生新的调用事实。
- **I-3** 输出无效或业务失败不抹去已经发生的消耗；未知字段不转为已知零。
- **I-4** 预算只比较已持久化的 settled 可见事实，不比较或预留 in-flight；写入重试和历史引用不触发新调用或重复计量。

## 3. 接口与行为

`normalize_usage(...)` 统一提供方字段，`estimate_cost(...)` 按固定价格分类计算；`UsageMeter.check_budget()` 在请求前检查，`record(...)` 登记，`restore(facts)` 恢复，`summary(...)` 汇总。`UsageRecorder` 保存并读取已登记事实。模型接入层向本模块提供带调用身份和用途的响应、错误及用量事实。

定义入口：[llm_meter.py](../../../src/corsi/substrate/metering/llm_meter.py)、[agent_core_meter.py](../../../src/corsi/substrate/metering/agent_core_meter.py)、[model_client.py](../../../src/corsi/substrate/metering/model_client.py)、[pricing.py](../../../src/corsi/substrate/metering/pricing.py)、[model_prices.yaml](../../../config/model_prices.example.yaml)。

### 3.1 调用来源与计量接入

接入层须将输出、错误和可观察用量关联到同一调用身份，并声明用量的观测粒度。默认模型后端的适配机制见对应技术方案；计量契约适用于框架调用与外部上报两种来源。

组件通过适配器声明及组件配置明确 `metering`，经 Recipe 透传、校验并固定到运行身份；不得从一次响应是否含 usage 自动推断或切换。

| metering | 计量来源 | 缺失处理与预算边界 |
| --- | --- | --- |
| `gateway` | 本地模型网关逐次提供调用事实及原始 usage | 缺失或部分缺失记 `usage_unknown`、已知小计和 WARN，不因缺失本身停止 |
| `external` | 适配器可提供最终汇总，声明明细或汇总粒度 | 完整时记实测；缺失或不完整记 unknown/WARN；不可见内部调用次数保持未知 |
| `none` | 纯黑盒，不将任意输出解释为计量事实 | WARN 并标 `unmetered`，不贡献预算停止依据，报告未覆盖范围 |

未标记第三方适配器默认 `none` 并 WARN；内置适配器必须逐个核实和标注，未确认前采用 `none`，不能批量假定为 gateway。非法标记按配置错误拒绝。网关明细与同作用域外部汇总只选一个计账来源，不重复累加；不要求追索不可见内部明细。`none` 不绕过 run 已因其他已计量调用耗尽预算而停止的状态。

`requires_usage` 是 Target 独立输出契约，不是预算开关，不由 metering 推断或自动设置。`true` 时缺用量可按 Target 契约判定结果失败，预算层仍按 WARN/unknown 处理；纯黑盒 Target 应声明 false。完整的零用量必须有可见协议事实支持，不能与缺 usage 混同。

### 3.2 Token 口径与数据完整程度

统一输入 Token 表示完整输入量，包含缓存读取和缓存写入对应的输入部分；缓存分类是输入的组成信息。输出 Token 包含提供方报告的推理 Token，若原始输出总量已包含推理部分则不再次相加。累计 Token 预算采用完整输入加输出。

例如，普通输入 600、缓存读取 300、缓存写入 100、输出 200 时，完整输入为 1,000，本次预算消耗为 1,200。适配器按提供方协议处理原始字段已经包含缓存或需要合并的差异，保留原始用量作为证据。

提供的计数须为非负整数。缺省字段、负数和类型错误不能被转换为已知零；异常字段保留诊断，业务调用结果仍然保存。客户端响应结构中的默认零须结合字段是否实际提供及协议语义判断，不能直接当成提供方报告值。

gateway/external 未提供用量时记录 `usage_unknown` 并 WARN；部分字段缺失时保存已知部分，标明 `incomplete`，汇总给出已知小计和缺失信息。不使用 tokenizer 或字符估算兜底，不把未知当零。例如，两次调用已知共 400 Token、另一次调用用量未知时，报告“已知 400 Token，另有一次用量未知”，而非“总计 400 Token”。

模型服务端缓存命中仍产生本次输入用量。复用框架已保存的评估结果没有发生对应模型调用，新增 Token 为零；原结果产生时的消耗保留在原记录中，不转记为本次新增消耗。

### 3.3 费用估算

价格配置使用 YAML，开发者可以使用框架提供的配置或指定自定义路径。配置需通过校验，并在单次运行期间固定。调用按实际模型及提供方匹配价格，费用估算与原始 Token 分开保存。运行固定保存所用配置字节，不在执行期间自动抓取网页更新单价。

价格配置按 `providers → 渠道 → models → 模型 → pricing` 嵌套组织，模型声明 `currency`，文件声明单位 `per_million_tokens`。不设档位选择。默认配置没有模型价格，独立 example 仅提供虚构示例。每组单价完整声明 `input`、`cache_read`、`cache_write`、`output`，使用非负十进制字符串或 `null`；前者的 `input` 表示普通输入。

`fixed` 模式使用一组单价；`request_tier` 按包含缓存的完整输入 Token 数选择区间，整次请求使用该区间的四类单价。`tiers` 按 `up_to_input_tokens` 严格递增排列，上界包含端点，最后一个上界允许为 `null`。输入量未知或超过有限末档时，费用未知，不按已知输出单独套价。区间不做分段累进。价格与用量单位保持一致。以每百万 Token 单价为例：

```text
估算费用 = (
    普通输入 Token × 普通输入单价
  + 缓存读取 Token × 缓存读取单价
  + 缓存写入 Token × 缓存写入单价
  + 输出 Token × 输出单价
) / 1,000,000
```

输入分类互不重叠。提供方协议明确不存在的分类可按零处理；只有价格、币种及对应可见用量完整的部分才能计算；部分字段缺失时保留可计算的已知小计并标 `incomplete`，不把小计冒充完整金额。匹配不到价格时保留 Token，费用保持未知，不默认为零或套用其他模型价格。

估算结果保存币种、模型及提供方、使用的分类用量、各项单价及选中的价格区间。配置不要求版本号、来源、日期和说明字段；保存的配置字节与实际估算依据用于追溯。内部保留计算精度，展示时舍入。当前估算覆盖四类 Token 收费；缓存存储时长费、工具按次费用和分段累进不在范围内，估算费用不等同于服务商结算账单。

服务方直接返回的费用与本地估算分别记录，不相加。汇总按同一币种及选定费用口径进行，缺失时展示已知小计和缺失信息。价格变化不改写原始用量及原估算依据。

### 3.4 价格配置与运行快照

源码和 wheel 共用报价入口。优先使用显式 `price_file`，其次使用 `CORSI_PRICES_FILE`。两者均缺省时，首次读取将在 `${XDG_CONFIG_HOME:-~/.config}/corsi/model_prices.yaml` 原子创建含 `unit: per_million_tokens` 和 `providers: {}` 的空表，保留已有报价。显式文件缺失或配置无效时报告具体路径。

价格配置使用 YAML，单价使用带引号的十进制字符串，未知价格写 `null`。运行保存 `preparation/prices.yaml`，恢复复用该嵌套配置快照。YAML 使用安全解析并拒绝重复键。

## 4. 生命周期与跨模块交接

以下条款定义操作顺序、持久化完成点和失败后的责任归属。

### 4.1 调用身份、失败与重试计量

框架可观察的每次实际请求具有稳定调用标识，关联响应、用量和错误事实。同一请求被输出、轨迹或评估记录多次引用，只计量一次；实际重新发起请求使用新的调用标识。外部汇总通过稳定的运行关联去重，已按明细计入的消耗不再叠加整次运行汇总。

调用接收响应后先提取用量，再判定输出是否合格。输出为空、格式校验失败或业务判定不通过时，已发生的消耗仍须登记。异常中可获得的用量和耗时也保留；调用失败本身不能作为零消耗依据。

**执行中断后仍须登记已发生的可见用量。** 容器取消、超时或 Worker 中断后，执行器将 Broker 已保存的可信审计交付计量层。Target 的失败记录保留可见用量，Agentic Worker 按原执行身份收集网关明细。重复收集和恢复使用同一调用身份，避免重复入账。

Broker 明确报告审计缺失时，用量保持 unknown。审计读取或持久化失败时，须完成恢复再继续调度。资源清理确认与正式计量分别完成；预算只使用已正式保存的计量事实。

流式接口由适配器按协议合并累计值或增量值。重复的累计用量事件不会重复加账。流中断或未取得最终用量时，保留已知部分并标明不完整；同一次流调用不因多个数据块被算作多次调用。

恢复中的每次可观察请求分别登记，全部实际开销进入运行汇总。当前 SDK 内部重试关闭（`max_retries=0`）；若启用，必须让每次实际请求产生独立调用事实或走可观测网关，不允许仅凭最终响应反推隐藏请求。写入重试沿用原记录标识，不触发模型重试。

### 4.2 预算检查与停止行为

`token_limit` 是主预算，`cost_limit` 是可选费用预算；未配置限额时仅计量。费用预算明确币种及口径。预算只比较 settled：已由 UsageRecorder 正式持久化、可从归档恢复的事实。调用开始凭据、网关审计、在途请求和未提交临时结果都不是 run settled，不用于限额比较或额度预留。

Kernel 在阶段/评测项边界先收集 Worker/外部事实，去重并正式保存，再检查已知 Token 及有效费用限额；恰好达到上限也停止新增工作。框架内模型调用继续由本地 meter 在派发前检查其已登记事实。边界收集或保存失败时保留待提交结果，不推进后续阶段/评测项；这是事实保存失败，不是缺 usage 导致预算停止。本批不要求 Worker 每个请求向调度者申请许可，逐请求跨进程结算与派发协议留后续。

`cost_limit` 只对价格、币种及用量完整的 settled 费用生效，不能用 incomplete 小计冒充完整费用参与比较。缺少所需价格时降级为 Token + WARN，费用上限不生效，报告 `cost_limit_ignored`、`cost_unavailable` 及原因；即使没有 `token_limit`，也不因该配置阻断。不得声称费用上限仍有效。保存配置限额、有效限额及降级原因；恢复不因外部价格补齐而静默启用费用限制，变化需新建运行。不提供 `strict` / `observed` 预算模式。

**价格完整性只检查本次运行可能调用的模型。** `max_attempts=0` 时，配置中保留的 Worker 和 experience 模型不参与检查，其缺价不会使费用上限失效。启用演进后，检查重新包含这两类模型。已冻结运行继续使用原费用策略，改变有效限额须新建运行。

external 只在结束提供汇总时，仅在任务边界控制后续工作，不承诺截停内部调用。未知消耗不视为零，也不因未知本身触发预算停止。

预算耗尽后停止新增工作，已放行的调用允许完成，仍受原有超时约束，实际消耗继续登记。因此最终累计值可能超过上限，并发时超额可能来自多个在途调用。不预留调用额度，不保证严格零超额。单次模型响应的输出上限由调用配置控制，与 run 累计预算分别生效。

计量模块提供累计值和预算状态，内核落实后续调度停止，执行器负责取消及终止。预算耗尽作为明确停止原因，不触发设施故障重试。若评估因此未完成，保留已有结果并按评估规格报告未完成范围。

时间限制直接沿用执行、判分、整次评估及 run 的已有时限，计量模块记录耗时，不另设独立计时机制。算法执行耗时、模型调用耗时与整次运行经过时间分别表达，重试等待不混入算法性能指标；并发调用耗时之和不作为运行经过时间。

Task 网关的共享 `max_calls` 涵盖主请求和具名角色请求，已派发请求按物理次数计。角色归因沿原审计和计量路径保存。聚合用量事实的 `role_usage` 是同一事实的明细，汇总总量只消费主计量字段。已收到但缺失用量的请求保留调用计数和未知 token。已确认终止的 Worker 使用对应 Broker 审计结算可证实的角色用量。

### 4.3 持久化与汇总

在线预算与最终报告使用同一份归一化计量事实。计量模块产生事实，内核协调保存，沿用版本记录规格的幂等、持久化与错误处理机制。原始用量和调用证据按记录规则保存并关联，凭据不进入计量记录。

登记或保存失败时保留已获得的调用结果并停止继续推进，按原记录身份处理保存，不重新执行模型请求。最终汇总仅从已登记事件引用的计量产物重建，不扫描孤立文件；历史结果引用和恢复记录不增加重复消耗。Token、费用及调用次数各自保留完整程度，某一字段未知不抹去其他已知事实。`incomplete_cost` 是费用不完整的记录条数，不是金额，不得与金额相加或与 cost_limit 比较。报告区分已知 Token、同币种费用小计、unknown/unmetered 范围及配置/有效限额，不跨币种求和。

## 5. 适用限制与兼容性

预算仅覆盖 settled 可见用量；Worker/外部事实在边界收集前不参与 run 判断，在途请求可造成超额。Recipe 引用的 `metering` 与 `module/name/config` 同级；显式配置优先于类声明，未声明默认 none。AgentCoreClient、AgentClient 与 SnapshotHarness 声明 external；AgentCoreClient 的 `invoke` 与 `stream` 接受系统与用户的 `{role, content}` 字典，也原样转发 agent-core 消息对象，使算子内运行的工具调用 Agent 能把完整对话（含工具调用回复与工具结果）经同一计量器发送；纯数值、CannBench/Cannforge Target 和确定性判分 Benchmark 声明 none。容器网关审计在外部编辑结束后作为 gateway 明细入账，LiteAgent Target 从可信审计汇总后通过 SnapshotHarness 上报，忽略任务自报账单。

装配保存 `recipe:cost-policy` 的费用降级原因，与捕获的价格文件一起恢复；summary 给出 configured_cost_limit、effective_cost_limit、cost_limit_ignored、cost_unavailable。费用比较使用 complete_cost；known_cost 保留不完整小计。doctor 对缺模型价格返回 WARN；公共报告从已保存的费用策略恢复配置限额、有效限额及降级原因。旧运行缺少新增身份字段时不自动补写或重解释历史用量，按 S-11 的兼容边界处理。自定义渠道或价格不匹配时费用未知；SDK 内部未暴露的请求无法据最终响应还原。价格文件由使用方配置，不保证代表服务商当前结算单价。旧平铺格式、档位字段及旧价格文件回退不再支持。

## 6. 关联与验收

[对应设计（当前设计）](../designs/D-20261105-metering/design.md)说明方案与工程依据；[模块地图](../README.md)提供相邻模块契约。下列场景是验收要求，测试执行结果单独记录。

实现需覆盖普通调用、流式响应、异常和并发路径。自动化验证应核对调用结果与计量事实的一致性；真实提供方用量映射、SDK 内部重试可见性及 agent-core 事件顺序需通过对应接入验证。

- Diagnose、Target 执行和模型判分分别归入 worker、target、grading；并发运行之间不会串账。
- 两种原始缓存口径归一化后得到相同总输入；缓存和推理 Token 不重复累加。
- gateway/external 缺 usage（含 `token_usage=None`）记录 unknown/WARN；none 及未标记插件为 unmetered/WARN；标记不自动切换，不估算、不补零。
- 同一调用的多次事件、明细与汇总、历史结果引用均不重复计量；实际重试产生独立消耗。
- 输出校验失败仍保留已经返回的用量；流式累计事件不重复加账，中断后的部分用量明确标注。
- 已知模型按固定价格计算并保存依据；未知价格、必要分类缺失保持未知或不完整；服务方费用不与估算叠加。
- 阶段/评测项收集后 settled 恰好达限即停止新增工作；未收集事实不冒充 settled；本地 meter 保留派发前检查，在途完成可超额。
- 边界保存失败不推进，恢复幂等且不为补账重发；不要求逐请求跨进程许可。
- 缺价格且配置 cost_limit 时，doctor/启动返回 warn；分别覆盖有/无 token_limit，均报告费用限额不生效；仅有效 Token 限额可停止。
- 部分价格、币种或分类缺失保留已知费用小计及 incomplete；incomplete_cost 为条数。
- requires_usage 为 true/false 时预算层均 WARN，只有 Target 独立契约可以使题目结果失败；SDK 重试启用前具备逐次可见事实。
- 并发用量汇总正确，最终报告可从正式事实重建；写入重试不会导致模型请求重跑。

验证入口：[test_llm_meter.py](../../../tests/unit_tests/substrate/test_llm_meter.py)、[test_model_client.py](../../../tests/unit_tests/substrate/test_model_client.py)、[test_pricing.py](../../../tests/unit_tests/substrate/test_pricing.py)。

## 7. 并发结束边界与观测消费

协调者在处理执行完成时结算对应的可见用量，再检查后续派发。collect_usage 排除仍在协调者在途集合中的执行目录；某个并发任务完成时，不能把其他仍在运行的 usage-starts 收据结算成最终 unknown，也不能提前发布其可能仍在生成的汇总。完成或恢复核对后继续按原稳定身份收集，失败及重试开销保留。

用量记录器复用所属 run 的事件服务可靠保存 usage_recorded。既有报告仍通过 UsageMeter.restore 与 summary 读取正式产物，保持明细/汇总覆盖、未知、币种和费用口径。事件基础链路不产生费用统计投影或消费进度；模型请求、响应或片段过程事件仅用于关联，不作为新增账单。

## 外部 Agent 派发与阅读层解释

外部 Agent 在派发前保存用量回执。Agentic 的 `agentic-usage` 由底座按稳定执行身份登记，恢复重复收集不重复计量。没有可靠计数时保留已知部分和 unknown；实际已派发的外部消耗可能超过可观测预算。 `ctx.record` 的诊断产物与正式账本分别维护，Worker 回执见 [S-15](S-15-agent-components.md#外部-agent-请求与暂存交接)。

原 S-12 的 `usage_context` 是账本解释视图。它与成本分组只消费主报告 sequence 内的已提交用量，旧报告保留当时的原始用量。只有冻结的评分计量声明为 `mode=none, no_model=true` 且账目来自相应的 grading 调用时，才解释为无模型评分。原始用量、Target 未知事实、第三方未计量评分和缺价格仍单独保留。 `budget_exhausted` 且存在 `incomplete_usage` 时，阅读页使用已提交的停止原因。 [阅读层用量解释](../../../src/corsi/views/usage.py)

当 Rollout 算子退出而评估仍在进行，已发生的 Target 或 grade 用量按各自执行和模型调用身份保存。重读已存结果不增加用量，实际重派另计。流中的累计计数不能认证为终止用量；若已取得合法的提供方终止用量，结果因缺 DONE 或其他协议错误仍失败，但已知用量可保留。其余未结算部分标为未知。 [流传输边界](S-10-managed-execution.md#可信模型流传输)
