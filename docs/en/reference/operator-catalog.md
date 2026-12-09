# Built-in operators

Look up the name bound by a recipe under each stage.

| Stage | Registered name | Implementation |
|---|---|---|
| diagnose | `skillopt_reflection` | [SkillOptDiagnose](../../../library/algorithms/skillopt/operators/diagnose/skillopt_reflection.py) |
| optimize | `skillopt_update` | [SkillOptOptimize](../../../library/algorithms/skillopt/operators/optimize/skillopt_update.py) |
| diagnose | `ace_playbook_reflector` | [ACEPlaybookReflector](../../../library/algorithms/ace/operators/diagnose/ace_playbook_reflector.py) |
| diagnose | `ace_reflection` | [ACEReflectionDiagnoser](../../../library/algorithms/ace/operators/diagnose/ace_reflection_diagnoser.py) |
| diagnose | `ahe_debugger` | [AHEDebugger](../../../library/algorithms/ahe/operators/diagnose/ahe_debugger.py) |
| diagnose | `artifact_agent_diagnoser` | [ArtifactAgentDiagnoser](../../../library/common/operators/diagnose/artifact.py) |
| diagnose | `artifact_diagnoser` | [ArtifactDiagnoser](../../../library/common/operators/diagnose/artifact.py) |
| diagnose | `dgm_reflection` | [DGMDiagnose](../../../library/algorithms/dgm/operators/diagnose/dgm_reflection.py) |
| diagnose | `gepa_reflection` | [GEPAReflectionDiagnoser](../../../library/algorithms/gepa/operators/diagnose/gepa_reflection_diagnoser.py) |
| diagnose | `hyperagents_meta_reflect` | [HyperAgentsMetaDiagnose](../../../library/algorithms/hyperagents/operators/diagnose/hyperagents_meta_reflect.py) |
| diagnose | `meta_harness_diagnose` | [MetaHarnessDiagnose](../../../library/algorithms/meta_harness/operators/diagnose/meta_harness_diagnose.py) |
| diagnose | `opro_history` | [OPROHistoryDiagnoser](../../../library/algorithms/opro/operators/diagnose/opro_history_diagnoser.py) |
| diagnose | `raw_passthrough` | [RawPassthrough](../../../library/common/operators/diagnose/raw_passthrough.py) |
| diagnose | `structured_rca_diagnoser` | [StructuredRCADiagnoser](../../../library/common/operators/diagnose/structured_rca_diagnoser.py) |
| diagnose | `wallace_digest` | [WallaceDigest](../../../library/algorithms/wallace/operators/diagnose/wallace_digest.py) |
| experience | `facts_only` | [FactsOnlyExperience](../../../library/common/experience/summary.py) |
| experience | `model_summary` | [ModelExperience](../../../library/common/experience/summary.py) |
| filter | `ace_playbook_guard` | [ACEPlaybookGuard](../../../library/algorithms/ace/operators/filter/ace_playbook_guard.py) |
| filter | `ahe_manifest_filter` | [AHEManifestFilter](../../../library/algorithms/ahe/operators/filter/ahe_manifest_filter.py) |
| filter | `gepa_minibatch_guard` | [GEPAMinibatchGuard](../../../library/algorithms/gepa/operators/filter/gepa_minibatch_guard.py) |
| filter | `novelty_and_minibatch_guard` | [NoveltyAndMinibatchGuard](../../../library/common/operators/filter/novelty_and_minibatch_guard.py) |
| filter | `rrsi_critic` | [RRSICritic](../../../library/algorithms/rrsi/operators/filter/rrsi_critic.py) |
| filter | `resource_guard` | [ResourceGuard](../../../library/common/operators/filter/resource_guard.py) |
| filter | `task_function_filter` | [TaskFunctionFilter](../../../library/common/operators/filter/task_function.py) |
| filter | `wallace_placement` | [WallacePlacement](../../../library/algorithms/wallace/operators/filter/wallace_placement.py) |
| gate | `ahe_attribution_gate` | [AHEAttributionGate](../../../library/algorithms/ahe/operators/gate/ahe_attribution_gate.py) |
| gate | `group_lexicographic` | [GroupLexicographic](../../../library/common/operators/gate/group_lexicographic.py) |
| gate | `population_admission_gate` | [PopulationAdmissionGate](../../../library/algorithms/gepa/operators/gate/population_admission_gate.py) |
| gate | `retention_cost_gate` | [RetentionCostGate](../../../library/common/operators/gate/retention_cost_gate.py) |
| gate | `model_rsi_retention_cost_gate` | [RetentionCostGate](../../../library/algorithms/model_harness_rsi/operators/gate/retention_cost_gate.py) |
| gate | `rrsi_gate` | [RRSIGate](../../../library/algorithms/rrsi/operators/gate/rrsi_gate.py) |
| gate | `simple_hillclimb_gate` | [SimpleHillclimbGate](../../../library/common/operators/gate/simple_hillclimb_gate.py) |
| gate | `task_function_gate` | [TaskFunctionGate](../../../library/common/operators/gate/task_function.py) |
| optimize | `ace_playbook` | [ACEPlaybookMutator](../../../library/algorithms/ace/operators/optimize/ace_playbook_mutator.py) |
| optimize | `ace_playbook_updater` | [ACEPlaybookUpdater](../../../library/algorithms/ace/operators/optimize/ace_playbook_updater.py) |
| optimize | `agentic_mutator` | [AgenticMutator](../../../library/common/operators/optimize/agentic_mutator.py) |
| optimize | `ahe_agentic_mutator` | [AHEAgenticMutator](../../../library/algorithms/ahe/operators/optimize/ahe_agentic_mutator.py) |
| optimize | `ahe_liteagent_mutator` | [AHELiteAgentMutator](../../../library/algorithms/ahe/operators/optimize/ahe_liteagent_mutator.py) |
| optimize | `artifact_agent` | [ArtifactAgent](../../../library/common/operators/optimize/artifact.py) |
| optimize | `artifact_patch` | [ArtifactPatch](../../../library/common/operators/optimize/artifact.py) |
| optimize | `artifact_single_agent` | [ArtifactSingleAgent](../../../library/common/operators/optimize/artifact_single.py) |
| optimize | `artifact_single_patch` | [ArtifactSinglePatch](../../../library/common/operators/optimize/artifact_single.py) |
| optimize | `direct_llm_patch` | [DirectLLMPatch](../../../library/common/operators/optimize/direct_llm_patch.py) |
| optimize | `gepa_instruction` | [GEPAInstructionMutator](../../../library/algorithms/gepa/operators/optimize/gepa_instruction_mutator.py) |
| optimize | `meta_harness_agentic_proposer` | [MetaHarnessAgenticProposer](../../../library/algorithms/meta_harness/operators/optimize/meta_harness_agentic_proposer.py) |
| optimize | `native_agent` | [NativeOptimize](../../../library/common/operators/optimize/native_agent.py) |
| optimize | `opro_text` | [OPROTextOptimizer](../../../library/algorithms/opro/operators/optimize/opro_text.py) |
| optimize | `rrsi_patch` | [RRSIPatch](../../../library/algorithms/rrsi/operators/optimize/rrsi_patch.py) |
| optimize | `targeted_component_mutator` | [TargetedComponentMutator](../../../library/common/operators/optimize/targeted_component_mutator.py) |
| optimize | `wallace_agent_proposer` | [WallaceAgentProposer](../../../library/algorithms/wallace/operators/optimize/wallace_agent_proposer.py) |
| rollout | `ace_task_stream_sampler` | [ACETaskStreamSampler](../../../library/algorithms/ace/operators/rollout/ace_task_stream_sampler.py) |
| rollout | `cached_failure_sampler` | [CachedFailureSampler](../../../library/common/operators/rollout/cached_failure_sampler.py) |
| rollout | `full_or_random_sampler` | [FullOrRandomSampler](../../../library/common/operators/rollout/full_or_random_sampler.py) |
| rollout | `gepa_minibatch_sampler` | [GEPAMinibatchSampler](../../../library/algorithms/gepa/operators/rollout/gepa_minibatch_sampler.py) |
| select | `ace_current_selector` | [ACECurrentSelector](../../../library/algorithms/ace/operators/select/ace_current_selector.py) |
| select | `ahe_current_selector` | [AHECurrentSelector](../../../library/algorithms/ahe/operators/select/ahe_current_selector.py) |
| select | `dgm_archive_selector` | [DGMArchiveSelector](../../../library/algorithms/dgm/operators/select/dgm_archive_selector.py) |
| select | `gepa_pareto_selector` | [GEPAParetoSelector](../../../library/algorithms/gepa/operators/select/gepa_pareto_selector.py) |
| select | `greedy_best` | [GreedyBest](../../../library/common/operators/select/greedy_best.py) |
| select | `hyperagents_parent_selector` | [HyperAgentsParentSelector](../../../library/algorithms/hyperagents/operators/select/hyperagents_parent_selector.py) |
| select | `latest_accepted` | [LatestAccepted](../../../library/common/operators/select/latest_accepted.py) |
| select | `pareto_selector` | [ParetoSelector](../../../library/common/operators/select/pareto_selector.py) |
