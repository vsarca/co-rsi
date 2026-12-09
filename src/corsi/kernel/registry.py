# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Explicit operator names, resolved without importing implementations."""

import re
from dataclasses import dataclass

_STAGES = frozenset({"select", "rollout", "diagnose", "optimize", "filter", "gate", "experience"})


class RegistryError(ValueError):
    """An operator registration or lookup is invalid."""


@dataclass(frozen=True)
class OperatorEntry:
    stage: str
    name: str
    module: str
    implementation: str
    scope: str = "generic"


def _check_stage(stage: str) -> None:
    if not isinstance(stage, str) or stage not in _STAGES:
        raise RegistryError(f"Unknown operator stage: {stage!r}")


def _check_name(stage: str, name: str) -> None:
    if not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_]*", name) is None:
        raise RegistryError(f"Invalid operator name for stage {stage!r}: {name!r}")


class OperatorRegistry:
    """Instance-owned names; populate before loading a Recipe."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], OperatorEntry] = {}

    def register(self, stage: str, name: str, *, module: str, implementation: str, scope: str = "generic") -> None:
        """Register a reference without importing or validating its implementation."""
        _check_stage(stage)
        _check_name(stage, name)
        if scope not in ("generic", "specialized"):
            raise RegistryError("scope must be generic or specialized")
        for field, value in (("module", module), ("implementation", implementation)):
            if not isinstance(value, str) or not all(p.isidentifier() for p in value.split(".")):
                raise RegistryError(f"Invalid {field} for operator {stage}/{name}")
        key = (stage, name)
        if key in self._entries:
            raise RegistryError(f"Operator already registered: {stage}/{name}")
        self._entries[key] = OperatorEntry(stage, name, module, implementation, scope)

    def resolve(self, stage: str, name: str) -> OperatorEntry:
        """Resolve within one stage; unknown names never fall back to another stage."""
        _check_stage(stage)
        _check_name(stage, name)
        try:
            return self._entries[stage, name]
        except KeyError:
            raise RegistryError(f"Unknown operator: {stage}/{name}") from None

    def list(self, stage: str | None = None, *, scope: str | None = None) -> tuple[OperatorEntry, ...]:
        """Return immutable entries sorted by stage and name, without importing code."""
        if stage is not None:
            _check_stage(stage)
        if scope not in (None, "generic", "specialized"):
            raise RegistryError("scope must be generic or specialized")
        entries = []
        for key in sorted(self._entries):
            if stage is not None and key[0] != stage:
                continue
            entry = self._entries[key]
            if scope is None or entry.scope == scope:
                entries.append(entry)
        return tuple(entries)


def builtin_registry() -> OperatorRegistry:
    """Create an independent directory of the bundled operator strategies."""
    registry = OperatorRegistry()
    for stage, name, implementation in (
        ("select", "pareto_selector", "ParetoSelector"),
        ("rollout", "cached_failure_sampler", "CachedFailureSampler"),
        ("diagnose", "structured_rca_diagnoser", "StructuredRCADiagnoser"),
        ("optimize", "targeted_component_mutator", "TargetedComponentMutator"),
        ("filter", "novelty_and_minibatch_guard", "NoveltyAndMinibatchGuard"),
        ("gate", "retention_cost_gate", "RetentionCostGate"),
        ("select", "greedy_best", "GreedyBest"),
        ("select", "agent_tree_selector", "AgentTreeSelector"),
        ("rollout", "full_or_random_sampler", "FullOrRandomSampler"),
        ("diagnose", "raw_passthrough", "RawPassthrough"),
        ("optimize", "direct_llm_patch", "DirectLLMPatch"),
        ("optimize", "meta_prompt_repair", "MetaPromptRepair"),
        ("optimize", "agentic_mutator", "AgenticMutator"),
        ("optimize", "native_agent", "NativeOptimize"),
        ("filter", "resource_guard", "ResourceGuard"),
        ("gate", "simple_hillclimb_gate", "SimpleHillclimbGate"),
        ("select", "latest_accepted", "LatestAccepted"),
    ):
        registry.register(
            stage,
            name,
            module=f"library.common.operators.{stage}.{name}",
            implementation=implementation,
        )
    for stage, name, module, implementation in (
        (
            "select",
            "dgm_archive_selector",
            "library.algorithms.dgm.operators.select.dgm_archive_selector",
            "DGMArchiveSelector",
        ),
        (
            "diagnose",
            "dgm_reflection",
            "library.algorithms.dgm.operators.diagnose.dgm_reflection",
            "DGMDiagnose",
        ),
        (
            "select",
            "hyperagents_parent_selector",
            "library.algorithms.hyperagents.operators.select.hyperagents_parent_selector",
            "HyperAgentsParentSelector",
        ),
        (
            "diagnose",
            "hyperagents_meta_reflect",
            "library.algorithms.hyperagents.operators.diagnose.hyperagents_meta_reflect",
            "HyperAgentsMetaDiagnose",
        ),
        (
            "diagnose",
            "meta_harness_diagnose",
            "library.algorithms.meta_harness.operators.diagnose.meta_harness_diagnose",
            "MetaHarnessDiagnose",
        ),
        (
            "optimize",
            "meta_harness_agentic_proposer",
            "library.algorithms.meta_harness.operators.optimize.meta_harness_agentic_proposer",
            "MetaHarnessAgenticProposer",
        ),
        (
            "diagnose",
            "skillopt_reflection",
            "library.algorithms.skillopt.operators.diagnose.skillopt_reflection",
            "SkillOptDiagnose",
        ),
        (
            "optimize",
            "skillopt_update",
            "library.algorithms.skillopt.operators.optimize.skillopt_update",
            "SkillOptOptimize",
        ),
        (
            "select",
            "batch_function_selector",
            "library.common.operators.select.batch_function",
            "BatchFunctionSelector",
        ),
        (
            "optimize",
            "artifact_single_patch",
            "library.common.operators.optimize.artifact_single",
            "ArtifactSinglePatch",
        ),
        (
            "optimize",
            "artifact_single_agent",
            "library.common.operators.optimize.artifact_single",
            "ArtifactSingleAgent",
        ),
        (
            "filter",
            "task_function_filter",
            "library.common.operators.filter.task_function",
            "TaskFunctionFilter",
        ),
        (
            "gate",
            "task_function_gate",
            "library.common.operators.gate.task_function",
            "TaskFunctionGate",
        ),
        (
            "gate",
            "group_lexicographic",
            "library.common.operators.gate.group_lexicographic",
            "GroupLexicographic",
        ),
        (
            "diagnose",
            "artifact_diagnoser",
            "library.common.operators.diagnose.artifact",
            "ArtifactDiagnoser",
        ),
        (
            "diagnose",
            "artifact_agent_diagnoser",
            "library.common.operators.diagnose.artifact",
            "ArtifactAgentDiagnoser",
        ),
        (
            "diagnose",
            "artifact_joint_agent_diagnoser",
            "library.common.operators.diagnose.joint_artifact",
            "JointArtifactAgentDiagnoser",
        ),
        (
            "optimize",
            "artifact_patch",
            "library.common.operators.optimize.artifact",
            "ArtifactPatch",
        ),
        (
            "optimize",
            "artifact_agent",
            "library.common.operators.optimize.artifact",
            "ArtifactAgent",
        ),
        (
            "diagnose",
            "gepa_reflection",
            "library.algorithms.gepa.operators.diagnose.gepa_reflection_diagnoser",
            "GEPAReflectionDiagnoser",
        ),
        (
            "diagnose",
            "ace_reflection",
            "library.algorithms.ace.operators.diagnose.ace_reflection_diagnoser",
            "ACEReflectionDiagnoser",
        ),
        (
            "diagnose",
            "opro_history",
            "library.algorithms.opro.operators.diagnose.opro_history_diagnoser",
            "OPROHistoryDiagnoser",
        ),
        (
            "optimize",
            "gepa_instruction",
            "library.algorithms.gepa.operators.optimize.gepa_instruction_mutator",
            "GEPAInstructionMutator",
        ),
        (
            "optimize",
            "ace_playbook",
            "library.algorithms.ace.operators.optimize.ace_playbook_mutator",
            "ACEPlaybookMutator",
        ),
        (
            "optimize",
            "opro_text",
            "library.algorithms.opro.operators.optimize.opro_text",
            "OPROTextOptimizer",
        ),
        (
            "diagnose",
            "wallace_digest",
            "library.algorithms.wallace.operators.diagnose.wallace_digest",
            "WallaceDigest",
        ),
        (
            "optimize",
            "wallace_agent_proposer",
            "library.algorithms.wallace.operators.optimize.wallace_agent_proposer",
            "WallaceAgentProposer",
        ),
        (
            "filter",
            "wallace_placement",
            "library.algorithms.wallace.operators.filter.wallace_placement",
            "WallacePlacement",
        ),
    ):
        registry.register(stage, name, module=module, implementation=implementation)
    for name, cls in (("model_summary", "ModelExperience"), ("facts_only", "FactsOnlyExperience")):
        registry.register("experience", name, module="library.common.experience.summary", implementation=cls)
    for stage, name, module, implementation in (
        (
            "optimize",
            "rrsi_patch",
            "library.algorithms.rrsi.operators.optimize.rrsi_patch",
            "RRSIPatch",
        ),
        (
            "filter",
            "rrsi_critic",
            "library.algorithms.rrsi.operators.filter.rrsi_critic",
            "RRSICritic",
        ),
        ("gate", "rrsi_gate", "library.algorithms.rrsi.operators.gate.rrsi_gate", "RRSIGate"),
        (
            "select",
            "gepa_pareto_selector",
            "library.algorithms.gepa.operators.select.gepa_pareto_selector",
            "GEPAParetoSelector",
        ),
        (
            "rollout",
            "gepa_minibatch_sampler",
            "library.algorithms.gepa.operators.rollout.gepa_minibatch_sampler",
            "GEPAMinibatchSampler",
        ),
        (
            "filter",
            "gepa_minibatch_guard",
            "library.algorithms.gepa.operators.filter.gepa_minibatch_guard",
            "GEPAMinibatchGuard",
        ),
        (
            "gate",
            "population_admission_gate",
            "library.algorithms.gepa.operators.gate.population_admission_gate",
            "PopulationAdmissionGate",
        ),
        (
            "select",
            "ace_current_selector",
            "library.algorithms.ace.operators.select.ace_current_selector",
            "ACECurrentSelector",
        ),
        (
            "rollout",
            "ace_task_stream_sampler",
            "library.algorithms.ace.operators.rollout.ace_task_stream_sampler",
            "ACETaskStreamSampler",
        ),
        (
            "diagnose",
            "ace_playbook_reflector",
            "library.algorithms.ace.operators.diagnose.ace_playbook_reflector",
            "ACEPlaybookReflector",
        ),
        (
            "optimize",
            "ace_playbook_updater",
            "library.algorithms.ace.operators.optimize.ace_playbook_updater",
            "ACEPlaybookUpdater",
        ),
        (
            "filter",
            "ace_playbook_guard",
            "library.algorithms.ace.operators.filter.ace_playbook_guard",
            "ACEPlaybookGuard",
        ),
        (
            "select",
            "ahe_current_selector",
            "library.algorithms.ahe.operators.select.ahe_current_selector",
            "AHECurrentSelector",
        ),
        (
            "diagnose",
            "ahe_debugger",
            "library.algorithms.ahe.operators.diagnose.ahe_debugger",
            "AHEDebugger",
        ),
        (
            "optimize",
            "ahe_agentic_mutator",
            "library.algorithms.ahe.operators.optimize.ahe_agentic_mutator",
            "AHEAgenticMutator",
        ),
        (
            "optimize",
            "ahe_liteagent_mutator",
            "library.algorithms.ahe.operators.optimize.ahe_liteagent_mutator",
            "AHELiteAgentMutator",
        ),
        (
            "filter",
            "ahe_manifest_filter",
            "library.algorithms.ahe.operators.filter.ahe_manifest_filter",
            "AHEManifestFilter",
        ),
        (
            "gate",
            "ahe_attribution_gate",
            "library.algorithms.ahe.operators.gate.ahe_attribution_gate",
            "AHEAttributionGate",
        ),
        (
            "gate",
            "model_rsi_retention_cost_gate",
            "library.algorithms.model_harness_rsi.operators.gate.retention_cost_gate",
            "RetentionCostGate",
        ),
        (
            "diagnose",
            "jev_slice_diagnoser",
            "library.algorithms.model_harness_rsi.operators.diagnose.jev_slice_diagnoser",
            "JevSliceDiagnoser",
        ),
        (
            "optimize",
            "model_recipe_optimizer",
            "library.algorithms.model_harness_rsi.operators.optimize.model_recipe_optimizer",
            "ModelRecipeOptimizer",
        ),
        (
            "filter",
            "jev_prob_guard",
            "library.algorithms.model_harness_rsi.operators.filter.jev_prob_guard",
            "JevProbAndLatencyGuard",
        ),
        (
            "filter",
            "jev_hook_live_guard",
            "library.algorithms.model_harness_rsi.operators.filter.jev_hook_live_guard",
            "JevHookLiveGuard",
        ),
    ):
        registry.register(stage, name, module=module, implementation=implementation)
    return registry
