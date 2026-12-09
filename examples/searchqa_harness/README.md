# SearchQA Harness 示例

本案例在同一组 SearchQA Test 题上比较同一个 Harness 的初始版本与演进选中的版本。首次运行可使用 [LiteAgent 抽样配方](searchqa.yaml)。选择 JiuwenSwarm、完整题池或其他演进方法时，见[变体与配对基线](#方法变体与配对基线)。[CLI 用户指南](../../docs/zh/tutorial/01-first-evolution.md) · [WorkSwarm 用户指南](../../docs/zh/how-to/run-in-workswarm.md)

## 固定数据和配置

`evaluate` 与 `run --audit-final` 共用 [SearchQA 配方](searchqa.yaml)。配方使用固定版本的 SkillOpt 2000，按 seed 42 选择 32 道 Train、16 道 Validation 和 32 道 Test，并选择 `variant: skillopt-hard-f1`。 [数据源描述](../../adapters/benchmarks/searchqa/assets/source.json) · [评分许可](../../Third_Party_Open_Source_Software_Notice.txt)

wheel 使用 `builtin:searchqa/searchqa.yaml`。基线执行 `corsi evaluate --config builtin:searchqa/searchqa.yaml --output <目录>`，演进使用同一配置执行 `corsi run`。依赖旧 SearchQA 路径的自定义配方应迁移到该配置。需要独立基线 YAML 时，明确设置 `loop.max_attempts: 0`、`training: null` 和 `orchestrator: {use: evaluation, config: {}, operators: {}}`。

官方演进按一个 Train epoch 训练，批量上限为 8，尾批保留。若要按固定次数做小规模对照，复制演进配方并调整题量，将 `training` 设为 `null`、`loop.max_attempts` 设为 `1`，再将 `orchestrator.operators.rollout` 整段替换为 `{use: full_or_random_sampler}`。两条命令共用此文件。

在 WorkSwarm 中使用官方演进模板的 epoch 训练时，在高级 YAML 中保留模板的 `training` 和 `EpochBatchSampler` 配置，将 `loop.max_attempts` 留为 `null`。若两份报告的比较条件需要进一步确认，可在各自的 `input/dataset/manifest.json` 核对 Test 成员和评分协议，并在报告中核对初始快照与答题模型。

## 模型与运行环境

启动本机 Docker，并在执行命令的目录创建 `.env`，填写下表中的模型配置。已有配置文件时，将 `CORSI_MODEL_ENV_FILE` 指向该文件的绝对路径。

| 环境变量 | 使用方 |
| --- | --- |
| `OPENAI_BASE_URL` | 答题模型和 Worker 的服务地址 |
| `OPENAI_API_KEY` | 模型服务凭据 |
| `MODEL_NAME` | 基线与演进共用的答题模型 |
| `WORKER_MODEL_NAME` | 演进中分析反馈和生成候选的模型 |

WorkSwarm 从「API 与模型」保存答题配置，单独指定 Worker 时可更新本机的 `local_runs/.rsi_lab/model.env`。首次运行需要获取并校验题库。已有缓存时 CLI 可使用 `--offline`。

输出目录中的 `input/dataset/manifest.json` 保存固定题目成员和协议，`README.md` 是运行报告，`changes.md` 记录演进产生的资源差异。恢复和报告用法见 [CLI 用户指南](../../docs/zh/tutorial/01-first-evolution.md#恢复或另开一次运行)。

可选的 [RRSI 演进示例](variants/liteagent-rrsi.yaml) 使用自己的任务条件。 [RRSI 运行说明](../../docs/zh/explanation/rrsi-search.md)

要验证官方 Codex、DSH、Pi 或 Claude Code 的安装与运行链路，使用[单题自检](../hello_world/README.md)。

## 方法变体与配对基线

在同一行选择基线和方法配方。三组都使用固定版本的 SkillOpt 2000、`skillopt-hard-f1` 评分和 seed 42。运行同组配置时保持答题模型一致。

| Target 和题池 | Train/Validation/Test | 基线与方法配方 |
| --- | --- | --- |
| LiteAgent 抽样 | 32/16/32 | [基线与组件演进](searchqa.yaml)、[ACE](variants/liteagent-sampled/liteagent-searchqa-ace.yaml)、[GEPA](variants/liteagent-sampled/liteagent-searchqa-gepa.yaml)、[OPRO](variants/liteagent-sampled/liteagent-searchqa-opro.yaml)、[AHE](variants/liteagent-sampled/liteagent-searchqa-ahe.yaml)、[SkillOpt](variants/liteagent-sampled/liteagent-searchqa-skillopt.yaml)、[Wallace](variants/liteagent-sampled/liteagent-searchqa-wallace.yaml) |
| LiteAgent 全量 | 400/200/1400 | [基线](variants/liteagent-full/liteagent-searchqa-baseline-full.yaml)、[ACE](variants/liteagent-full/liteagent-searchqa-ace-full.yaml)、[GEPA](variants/liteagent-full/liteagent-searchqa-gepa-full.yaml)、[OPRO](variants/liteagent-full/liteagent-searchqa-opro-full.yaml)、[AHE](variants/liteagent-full/liteagent-searchqa-ahe-full.yaml)、[Wallace](variants/liteagent-full/liteagent-searchqa-wallace-full.yaml) |
| JiuwenSwarm 抽样 | 32/16/32 | [基线](variants/jiuwenswarm-sampled/jiuwenswarm-searchqa-baseline.yaml)、[组件演进](variants/jiuwenswarm-sampled/jiuwenswarm-searchqa-component.yaml)、[ACE](variants/jiuwenswarm-sampled/jiuwenswarm-searchqa-ace.yaml)、[GEPA](variants/jiuwenswarm-sampled/jiuwenswarm-searchqa-gepa.yaml)、[OPRO](variants/jiuwenswarm-sampled/jiuwenswarm-searchqa-opro.yaml)、[AHE](variants/jiuwenswarm-sampled/jiuwenswarm-searchqa-ahe.yaml) |

JiuwenSwarm 的[仅编辑提示词](variants/jiuwenswarm-sampled/jiuwenswarm-searchqa-component-prompt.yaml)使用同组基线。该配置将提示词设为可编辑，Skill 和配置设为只读，可以对照同组组件演进观察编辑范围收窄后的结果。使用进程 Worker 的配方在控制端需要 `/opt/corsi-backends/jiuwenswarm`。同组 AHE 使用 LiteAgent Worker。 [JiuwenSwarm 安装说明](../../docs/zh/how-to/install.md#jiuwenswarm-源码与-worker)

源码可直接传表中的 YAML 路径。wheel 和官方运行镜像可使用 `builtin:searchqa/variants/<分组>/<文件名>`。例如，全量组基线与 ACE 的命令如下。

```sh
corsi evaluate --config builtin:searchqa/variants/liteagent-full/liteagent-searchqa-baseline-full.yaml --output runs/searchqa-full-baseline
corsi run --config builtin:searchqa/variants/liteagent-full/liteagent-searchqa-ace-full.yaml --output runs/searchqa-full-ace --audit-final
```

原 `experiments/harness-method-comparison/` 下的 SearchQA 配方已迁到表中的路径。旧全量基线的初始 `components.yaml` 采用默认组件范围，其中包含 `middleware/**`。新全量基线的组件声明与四个方法相同。当前 JiuwenSwarm 方法把本地进程路径明确绑定到 Worker，生成的容器 Target 与基线使用同一绑定。

为当前配对使用表中的基线和方法准备新运行。继续已准备的运行时，使用原输出目录执行相应的 `--resume` 命令。完成后在两份 `input/dataset/manifest.json` 中核对 Test 成员、顺序和评分协议，并在报告中核对初始快照和答题模型，再比较 Test 结果。
