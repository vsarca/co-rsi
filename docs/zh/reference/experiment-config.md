# 实验配置

[SearchQA Recipe](../../../examples/searchqa_harness/searchqa.yaml)

`agent.target` — 执行候选的角色。

`agent.worker` — 负责诊断或编辑调用的后端。以自己的消息调用模型或自行运行带工具 Agent 的算子可设 `kind: llm`，直接取得 Worker 的模型，端点、密钥与模型名从 `base_url_env`、`api_key_env`、`model_env` 指定的环境变量读取；`models` 可按名称另声明同样配置的模型，算子从 `ctx.models` 取用。 [模型 Worker](../../../.agents/agent-docs/specs/S-11-recipe-assembly.md#模型-worker)

Benchmark 使用 `benchmark.use` 选择正式名称。SearchQA 在 `benchmark.variant` 选择 `skillopt-hard-f1` 或 `text-em-f1`。数据源、题量、随机种子及切分文件位于 `benchmark.config`。

```yaml
benchmark:
  use: searchqa
  variant: skillopt-hard-f1
  config:
    source: skillopt2000
    counts: {train: 2, val: 1, test: 1}
    seed: 42
```

本地问答输入使用 `config.source: local` 和 `config.splits`。自定义实现用 `module` 和 `name` 替代 `use` 与 `variant`。Recipe 的 `evaluation.benchmark` 使用同样的引用形状。

## SWE-bench

使用 `benchmark.use: swebench` 和固定的官方补丁评分。选择 SWE-bench Lite 时，在 `benchmark.config.instances` 声明各切分的实例 ID，`counts` 须与名单相符。使用自备清单时，选择 `source: local_manifest`，将 `manifest` 与其 `sha256` 放在 `benchmark.config`，并声明 `counts` 和 `seed`。清单相对路径从实验配置所在目录解析。 [配方与环境](../../../experiments/swebench/README.md)

## 本机 Broker

`broker.max_calls` 可声明本机模型网关的每题调用上限。运行前会将 Target 和 Worker 的请求额度与该上限核对。

`artifact_stores` 将受信产物目录交给本机 Broker 只读访问。键采用 `CORSI_*_ARTIFACTS` 环境变量名。值可使用 `{dataset_cache: 子目录}` 指定数据缓存下的子目录，或使用 `{target_source: artifacts}` 引用 `agent.target.source_environment` 下的产物目录。运行记录保存解析后的绝对路径供恢复使用。
