# Supported components

Choose an evolution strategy, task benchmark, and execution backend as needed, then start from the matching recipe or example. The sections below list the supported components, their purpose, runtime requirements, and entry points.

RSI Lab supports both a [standalone browser interface](../../../apps/rsi_lab/README.md) and a [WorkSwarm plugin](../../../plugins/rsi-lab/README.md). Both share the UI pages and business APIs and use the same experiment record format; only one Lab service manages a workspace at a time. The standalone assistant uses a persistent session with the local Codex CLI, while the experiment execution backend is still selected by the recipe.

## Available harnesses

A Target executes the evaluated candidate, while a Worker analyzes feedback or edits the candidate. Fixed-kernel Targets support evolving peripheral resources such as prompts and skills; source Targets evolve kernel source code.

| Harness | Target | Worker | Source Target | Runtime requirements and entry point |
| --- | --- | --- | --- | --- |
| LiteAgent | `liteagent` | `liteagent` | — | Python 3.11–3.13, OpenAI-compatible model endpoint; isolated execution requires Docker and Broker. [SearchQA example](../../../examples/searchqa_harness/README.md) |
| AppWorld Agent | `appworld` | — | — | LiteAgent interactive loop, Linux/WSL, dedicated AppWorld environment; supports outer Docker, using an isolated host process per task. [Setup and validation scope](../../../examples/appworld/README.md) |
| JiuwenSwarm | `jiuwenswarm` | `jiuwenswarm` | `jiuwenswarm-source` | Backend requires Linux x86_64 and Python 3.12; prepare an isolated environment or container per execution mode. [Environment and source setup](../how-to/install.md#run-a-jiuwenswarm-source-experiment) |
| Codex | `codex` | `codex` | `codex-source` | Broker, Linux Task image, and streaming Responses endpoint; source mode also requires a Rust build environment. [Source setup](../../zh/how-to/install.md#codex-内核源码实验) |
| DeepSeek Harness RC | `dsh` | `dsh` | `dsh-source` | Broker, Messages endpoint, and matching runtime image; source mode also requires a Node build environment. [Configuration entry](../../zh/how-to/install.md#dsh-内核源码实验) |
| Pi Coding Agent | `pi` | `pi` | `pi-source` | Broker, Chat Completions endpoint, and matching runtime image; source mode also requires a Node build environment. [Configuration entry](../../zh/how-to/install.md#pi-内核源码实验) |
| Claude Code | `claude` | `claude` | — | Broker, Anthropic Messages endpoint, and matching runtime image. [Runtime selection](../../../examples/hello_world/README.md#选择运行时) |

## Available benchmarks

A Benchmark prepares tasks and scores outputs. Confirm the data format, scoring protocol, and domain runtime requirements when choosing one.

| Benchmark | Tasks and scoring | Data or runtime requirements | Entry point |
| --- | --- | --- | --- |
| Hello World (`hello_world`) | Exact match after trimming leading and trailing whitespace | Built-in single Test task | [Backend self-check](../../../examples/hello_world/README.md) |
| AppWorld (`appworld`) | Multi-turn code interaction with apps; official task completion and assertion pass rates | `appworld==0.1.3.post1`, official data, and dedicated `appworld` Target; supports Linux and outer Docker, with execution state scored by a separate official scoring process | [AppWorld example](../../../examples/appworld/README.md) |
| SearchQA (`searchqa`) | `skillopt-hard-f1` or `text-em-f1` | `skillopt2000` or compatible JSONL | [SearchQA example](../../../examples/searchqa_harness/README.md) |
| `jev` (HarnessJevBench and DataJevBench) | Choice accuracy, probability distance, API validity rate, and latency | JEV choice manifest and matching model | [JEV recipe](../../../examples/jev_model_rsi/README.md) |
| AIME (`aime`) | Integer-answer scoring for math problems | Pinned AIME problem pool or matching cache | [AIME example](../../../examples/aime_harness/README.md) |
| HotpotQA (`hotpotqa`) | Multi-hop QA, answer EM/F1 | HotpotQA JSONL | [Experiment configuration](experiment-config.md) |
| SWE-bench (`swebench`) | Repository repair, official patch scoring | Pinned SWE-bench Lite instances or local manifest with digests, Linux and Docker | [SWE-bench dual-trace evolution](../../../experiments/swebench/README.md) |
| MuSiQue (`musique`) | MuSiQue-Ans, max EM/F1 across answer aliases | MuSiQue-Ans JSONL | [Experiment configuration](experiment-config.md) |
| Natural Questions (`nq`), TriviaQA (`triviaqa`) | Context QA, text EM/F1 | MRQA v2 format JSONL | [Experiment configuration](experiment-config.md) |
| CANNBench (`cannbench`, mode `operator-split` or `fixed-operator`) | Official compilation, correctness, and performance measurement | Official CANNBench measurement environment. Stage-named tools support Codex and Pi under isolated UIDs | [CANNBench example](../../../examples/cannbench/README.md) |
| Paper (`paper`) | Section-level and full-paper Judge | Frozen manuscript, evidence, and Judge configuration | [Paper refinement example](../../../examples/paper_refinement/README.md) |
| Cooperative Kitchen (`kitchen`) | Four-seat team score, completion rate, and fault count; choose `team` or `self-play` | Cooperative Kitchen strategy workspace | [Kitchen example](../../../examples/kitchen_coop/README.md) |
| Tank Arena (`tank`) | Match rank, score, and strategy fault count | Tank battle workspace | [Tank example](../../../examples/tank_arena/README.md) |
| Multi-agent Tetris (`tetris`) | Match rank and survival duration | Tetris battle workspace | [Tetris example](../../../examples/tetris_group/README.md) |
| Werewolf (`werewolf`) | Balanced win rate across both factions | Werewolf game and role environment | [Werewolf example](../../../examples/werewolf_arena/README.md) |

## Algorithms and common orchestrators

`meta_prompt_repair` is an optional Optimize strategy: it consumes local prompt proposals submitted by an outer Meta Agent via hotfix, generates candidates protected by file digests and unique-match checks, and passes them to existing Filter/Gate stages. When no proposal is received, the candidate remains unchanged. [Configuration and limits](../../zh/how-to/meta-agent.md#局部-prompt-修复)

Algorithm recipes define strategy combinations, while experiment configurations select the corresponding Target, Scope, Benchmark, and Worker. Common orchestrators can compose the required stage strategies.

| Algorithm | Purpose | Recipe |
| --- | --- | --- |
| GEPA | Evolve instructions with training reflection and Validation Pareto selection | [GEPA](../../../library/algorithms/gepa/recipe.yaml) |
| ACE | Update a reusable Playbook from task feedback | [ACE](../../../library/algorithms/ace/recipe.yaml) |
| SkillOpt | Upstream patch path, cosine edit budgets, and cross-epoch slow guidance; strict admission for fast updates, slow guidance injected into the current version by default, delivering the Validation-best snapshot | [SkillOpt configuration and protocol](../../../library/algorithms/skillopt/README.md) |
| AHE | Modify the Harness from failure diagnosis with attribution-based admission | [AHE](../../../library/algorithms/ahe/recipe.yaml) |
| OPRO | Generate new candidates from candidate text and training score history | [OPRO](../../../library/algorithms/opro/recipe.yaml) |
| RRSI | Coordinate candidate proposal, critic filtering, and scoring feedback | [RRSI](../../../library/algorithms/rrsi/recipe.yaml) |
| DGM | Open-ended archive evolution, score-and-children-weighted sampling, and staged Train evaluation | [DGM](../../../library/algorithms/dgm/recipe.yaml) |
| HyperAgents | Metacognitive self-modification (Task + Meta co-evolution), dynamic top-k midpoint parent sampling, and two-stage Train evaluation | [HyperAgents](../../../library/algorithms/hyperagents/recipe.yaml) |
| Meta-Harness | Full-history experience filesystem (source code, scores, execution traces), multi-candidate Pareto frontier search, and optional smoke screening | [Meta-Harness](../../../library/algorithms/meta_harness/recipe.yaml) |
| HGM (simplified) | Sample expansion parents using clade evidence and schedule asynchronous single-task binary Train evaluations | [HGM Recipe and limits](../../../library/algorithms/hgm/README.md) |
| Wallace | Draw a node and focus tasks from a tree of Harness versions, let a tool-using proposer agent edit the Harness from digested Train episodes, place each candidate by its Train results, and select the result with a held-out Validation check | [Wallace Recipe and limits](../../../library/algorithms/wallace/README.md) |

| Common orchestrator | Purpose |
| --- | --- |
| `default` | Generate and process one candidate per round |
| `multi_candidate` | Generate multiple candidates from the same parent, then filter and admit them separately |
| `evaluation` | Execute evaluation |
| `artifact_group` | Coordinate collaborative optimization of group artifacts |
| `tree_exploration` | Organize multi-parent tree exploration |
| `composite` | Compose multiple stages as a sequence, DAG, or agent router, applying each stage's Scope |

See [Operator catalog](operator-catalog.md) for available stage strategies and [Orchestrator catalog](orchestrator-catalog.md) for orchestrator options.

## Official examples and integrations

Examples provide task materials and run configurations; specific setup steps are maintained in their respective guides.

| Example or integration | Purpose | Runtime requirements | Entry point |
| --- | --- | --- | --- |
| JEV model evolution | Verify model training, weight lineage, and admission on CPU | Python, loopback network | [JEV example](../../../examples/jev_model_rsi/README.md) |
| LiteAgent and JEV joint evolution | Verify three-stage Harness, model, and Harness handoff and admission | Docker, LiteAgent Task image, CPU, host loopback network | [Joint example](../../../examples/jev_model_rsi/README.md#liteagent-与-jev-联合演进) |
| SearchQA Harness | Evaluate and evolve a Harness | LiteAgent or JiuwenSwarm, model endpoint, dataset, and Docker | [SearchQA](../../../examples/searchqa_harness/README.md) |
| AIME Harness | Evaluate and evolve a math-solving Harness | LiteAgent or JiuwenSwarm, model endpoint, pinned AIME problem pool, and Docker | [AIME](../../../examples/aime_harness/README.md) |
| Paper refinement | Revise and review a paper based on evidence | LaTeX draft, evidence directory, TeX container, editing model, and judge model | [Paper refinement](../../../examples/paper_refinement/README.md) |
| CANNBench operators | Evaluate or evolve Ascend C projects | Operator project, verification data, Ascend verification host, and supported build environment; SSH submission requires matching dependencies | [CANNBench](../../../examples/cannbench/README.md) |
| Multi-agent Tetris optimization | Six-direction strategies, fixed holdout seeds, and best-version replay | Node, game runtime image, and optimizer model | [Unified game tasks](../../zh/how-to/games.md) |
| Tank Arena | Four-direction strategies, private practice, and competitive ranking | Node, Linux UID/Landlock, game image, and optimizer model | [Tank Arena](../../../examples/tank_arena/README.md) |
| Cooperative Kitchen | Four-role independent strategies or four-seat shared strategies, native private practice, and cooperative score | Node, Linux UID/Landlock, game image, and optimizer model | [Cooperative Kitchen](../../../examples/kitchen_coop/README.md) |
| Werewolf group optimization | Optimize Harnesses for multiple players | Matching backend, model endpoint, and example runtime environment | [Werewolf](../../../examples/werewolf_arena/README.md) |
| Standalone RSI Lab web interface | Configure, launch, compare, and resume experiments in a browser | Python environment; Docker and example resources for execution; local Codex CLI for the assistant | [Browser guide](../how-to/run-in-browser.md) |
| WorkSwarm RSI Lab (optional) | Configure, launch, and resume runs inside WorkSwarm | WorkSwarm, RSI Lab, platform source checkout, Docker, and selected example environment | [Plugin guide](../how-to/run-in-workswarm.md) |

See [Research experiments](../../research/README.md) for standalone research configurations and comparison conditions. Refer to the selected configuration and its guide for exact backend versions, platform support, and resource requirements.

## Inter-round configuration hotfix

`corsi hotfix` officially supports adjusting operators, shared or per-role Workers, round limits, and resource budgets during an active run. The current round keeps its fixed configuration and revisions take effect in the next round; terminal runs require starting a new run. Supported for `default`, `multi_candidate`, `tree_exploration`, `artifact_group`, GEPA, ACE, AHE, RRSI, and OPRO, while each algorithm's own stopping conditions remain active. See [Hotfix guide](../../zh/how-to/hotfix-run.md).

Model recipes can use `JevBatchServingTarget`, `HybridJevAgentTarget`, or `LocalCausalChatTarget`. Trainers are selected by module and class name. The portable JEV path runs on CPU. Runtime requirements for LLaMA-Factory, verl, and real models depend on the trainer environment, base weights, and GPU. [Model evolution entry](../../../examples/jev_model_rsi/README.md)
