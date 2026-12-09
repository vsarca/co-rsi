# Experiment configuration

[SearchQA Recipe](../../../examples/searchqa_harness/searchqa.yaml)

`agent.target` — Role that executes the candidate.

`agent.worker` — Backend used for diagnosis or editing. An operator that calls the model with its own messages, or runs its own tool-using agent, can set `kind: llm` to get the Worker's model itself; its endpoint, key and model name are read from the environment variables that `base_url_env`, `api_key_env` and `model_env` name. `models` can declare more models by name, each configured the same way, which operators get from `ctx.models`. [Model Worker](../../../.agents/agent-docs/specs/S-11-recipe-assembly.md#模型-worker)


## Benchmark selection

Use `benchmark.use` to select a registered Benchmark. SearchQA requires a `benchmark.variant` of `skillopt-hard-f1` or `text-em-f1`. Set the source, counts, random seed and split files under `benchmark.config`.

```yaml
benchmark:
  use: searchqa
  variant: skillopt-hard-f1
  config:
    source: skillopt2000
    counts: {train: 2, val: 1, test: 1}
    seed: 42
```

For local QA inputs, use `config.source: local` and `config.splits`. A custom Benchmark uses `module` and `name` in place of `use` and `variant`. Recipe bindings use the same reference shape under `evaluation.benchmark`.

## SWE-bench

Use `benchmark.use: swebench` for official patch scoring. For SWE-bench Lite, put the instance IDs for each split in `benchmark.config.instances` and make the counts match the selected lists. To supply a manifest, use `source: local_manifest` and set `manifest`, `sha256`, `counts` and `seed` under `benchmark.config`. Relative manifest paths resolve from the experiment configuration directory. [Recipes and runtime setup](../../../experiments/swebench/README.md)

## Local Broker

Set `broker.max_calls` to limit the number of model requests per task through the local gateway. The run checks Target and Worker requests against this limit before dispatch.

Use `artifact_stores` to mount trusted artifact directories read-only in the local Broker. Keys use the `CORSI_*_ARTIFACTS` environment variable names. A value of `{dataset_cache: SUBDIRECTORY}` selects a directory under the dataset cache. Use `{target_source: artifacts}` to select the artifact directory under `agent.target.source_environment`. The run records the resolved absolute paths for resume.
