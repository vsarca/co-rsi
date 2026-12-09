# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compatibility for the supported terminology transition.

Normalize only contract fields. User text, file bytes, external identifiers and
record IDs are never rewritten. Remove aliases in a future breaking release.
"""

from copy import deepcopy
from functools import wraps

from corsi._legacy_bindings import (
    _LAYOUT_MODULES,
)
from corsi._legacy_bindings import (
    normalize_legacy_jiuwen_bindings as normalize_legacy_jiuwen_bindings,
)

SPLITS = {"gate": "val", "sealed": "test"}

# The old namespace remains readable as configuration data after its modules
# are removed. Split modules are resolved by the persisted implementation name.
_ADAPTER_OPERATOR_PREFIX = "corsi.adapters.operators."
_OPERATOR_MOVES = {
    "epoch_batch": ("rollout", "epoch_batch"),
    "agent_gate": ("gate", "agent_gate"),
    "experience": ("experience", "summary"),
    "resource_guard": ("filter", "resource_guard"),
}
_SPLIT_OPERATORS = {
    "agentic": {
        "AgenticMutator": ("optimize", "agentic_mutator"),
        "AgenticDiagnoser": ("diagnose", "agentic_diagnoser"),
    },
    "native_agent": {
        "NativeDiagnose": ("diagnose", "native_agent"),
        "NativeOptimize": ("optimize", "native_agent"),
    },
    "resource_evolution": {
        "BoundedPatchOptimize": ("optimize", "resource_evolution"),
    },
    "component_evolution": {
        "ComponentDiagnose": ("diagnose", "component_rca"),
        "ComponentOptimize": ("optimize", "component_rca"),
    },
    "native_methods": {
        "MethodDiagnose": ("diagnose", "native_methods"),
        "MethodOptimize": ("optimize", "native_methods"),
        "HarnessOptimize": ("optimize", "native_methods"),
        "LiteAgentHarnessOptimize": ("optimize", "native_methods"),
    },
}


def operator_module(module, name):
    if not isinstance(module, str):
        return module
    if module.startswith(_ADAPTER_OPERATOR_PREFIX):
        old = module.removeprefix(_ADAPTER_OPERATOR_PREFIX)
        destination = _OPERATOR_MOVES.get(old) or _SPLIT_OPERATORS.get(old, {}).get(name)
        if destination:
            module = "library.operators." + ".".join(destination)
    if not module.startswith("library.operators."):
        return module
    tail = module.removeprefix("library.operators.")
    basename = tail.rsplit(".", 1)[-1]
    if basename.startswith("opro_") or tail.startswith("score."):
        return module
    if tail == "_shared.ace.playbook":
        return "library.algorithms.ace.operators._shared.ace.playbook"
    if basename == "paper":
        stage = tail.split(".", 1)[0]
        return f"library.domains.paper.paper_{stage}"
    if tail == "experience.summary":
        return "library.common.experience.summary"
    if basename in ("paired_component_rca", "trace_comparison", "swebench_ahe", "jiuwenswarm_source_prompt_guard"):
        return f"library.domains.swebench.operators.{tail}"
    if basename == "population_admission_gate":
        return f"library.algorithms.gepa.operators.{tail}"
    for algorithm in ("ace", "ahe", "gepa", "rrsi"):
        if basename.startswith(algorithm + "_"):
            return f"library.algorithms.{algorithm}.operators.{tail}"
    return f"library.common.operators.{tail}"


def aliases(value, names):
    from corsi.substrate.configuration import ConfigurationError

    result = deepcopy(value)
    if not isinstance(result, dict):
        return result
    for old, new in names.items():
        if old in result:
            if new in result:
                raise ConfigurationError(new, f"Conflicting old and new names: {old}, {new}")
            result[new] = result.pop(old)
    return result


def keyword_aliases(**names):
    """Keep dataclass storage/serialization canonical, with old keyword entry points."""

    def decorate(cls):
        original = cls.__init__

        @wraps(original)
        def initialize(self, *args, **kwargs):
            for old, new in names.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(f"Conflicting old and new names: {old}, {new}")
                    kwargs[new] = kwargs.pop(old)
            return original(self, *args, **kwargs)

        cls.__init__ = initialize
        for old, new in names.items():
            setattr(cls, old, property(lambda self, field=new: getattr(self, field)))
        return cls

    return decorate


_PAPER_BINDINGS = {
    ("library.domains.paper.paper_diagnose", "PaperReviewDiagnoser"): (
        "diagnose.artifact",
        "ArtifactDiagnoser",
        "task",
        "diagnosis_input",
        "normalize_diagnosis",
    ),
    ("library.domains.paper.paper_optimize", "PaperSectionMutator"): (
        "optimize.artifact",
        "ArtifactPatch",
        "task",
        "patch_input",
        "normalize_patch",
    ),
    ("library.domains.paper.paper_filter", "PaperIntegrityGuard"): (
        "filter.task_function",
        "TaskFunctionFilter",
        "checks",
        "check_artifact",
        "normalize_parameters",
    ),
    ("library.domains.paper.paper_gate", "PaperPairedGate"): (
        "gate.task_function",
        "TaskFunctionGate",
        "gate",
        "admit",
        "normalize_parameters",
    ),
}


def paper_operator_binding(binding_reference, *, frozen):
    """Migrate explicit Paper references for new executions, leaving archives readable."""
    if not isinstance(binding_reference, dict):
        return binding_reference
    module, name = binding_reference.get("module"), binding_reference.get("name")
    if not isinstance(module, str) or not isinstance(name, str):
        return binding_reference
    binding = _PAPER_BINDINGS.get((module, name))
    if binding is None or not isinstance(binding_reference.get("config", {}), dict):
        return binding_reference
    if frozen:
        from corsi.substrate.configuration import ConfigurationError

        raise ConfigurationError("", "Frozen Paper binding requires the original CO-RSI version")
    module, name, task, function, normalizer = binding
    parameters = binding_reference.get("config", {})
    config = dict(
        function=dict(
            module=f"examples.paper_refinement.src.{task}",
            name=function,
            normalize_parameters=normalizer,
        ),
        parameters=parameters,
    )
    if name == "ArtifactDiagnoser":
        config["output_retries"] = parameters.pop("output_retries", 1)
        for key in ("history_enabled", "history_max_queries", "history_max_chars"):
            if key in parameters:
                config[key] = parameters.pop(key)
    if name == "ArtifactPatch":
        if "objective" not in parameters:
            from corsi.substrate.configuration import ConfigurationError

            raise ConfigurationError("objective", "Legacy Paper Optimize requires an objective")
        config["objective"] = parameters.pop("objective")
        if "evidence_chars" in parameters:
            config["evidence_chars"] = parameters["evidence_chars"]
    return dict(binding_reference, module=f"library.common.operators.{module}", name=name, config=config)


def reference(value):
    result = deepcopy(value)
    if isinstance(result, dict) and "module" in result:
        module = _LAYOUT_MODULES.get(result["module"], result["module"])
        result["module"] = module
        if isinstance(result.get("name"), str):
            result["module"] = operator_module(module, result["name"])
    module = result.get("module", "") if isinstance(result, dict) else ""
    config = result.get("config") if isinstance(result, dict) else None
    if isinstance(config, dict):
        if module.startswith("library.common.operators.") and module.rsplit(".", 1)[-1] in (
            "component_rca",
            "resource_evolution",
        ):
            config = aliases(config, {"observable_components": "readonly_components"})
            if isinstance(config.get("policy"), dict):
                config["policy"] = aliases(config["policy"], {"observable_components": "readonly_components"})
            result["config"] = config
    return result


def worker_reference(value):
    """Convert retired Worker references before component loading."""
    module, name = value.get("module"), value.get("name")
    ahe = (module, name) in (
        ("corsi.adapters.workers.liteagent.ahe_client", "AHELiteAgentClient"),
        ("corsi.adapters.workers.native.container", "ContainerAHEWorkerClient"),
    )
    if ahe or (module, name) in (
        ("corsi.adapters.workers.native.client", "AgentClient"),
        ("corsi.adapters.workers.native.client", "NativeAgentClient"),
        ("corsi.adapters.native_agent_client", "AgentClient"),
        ("corsi.adapters.native_agent_client", "NativeAgentClient"),
        ("corsi.adapters.workers.native.container", "ContainerWorkerClient"),
    ):
        value = dict(value, module="corsi.adapters.workers.client", name="AgentClient")
        if ahe:
            from corsi.adapters.shared.worker_options import ahe_edit_budgets

            options = value.get("config", {})
            if isinstance(options, dict):
                value["config"] = dict(options, **ahe_edit_budgets(options))
    return value


def recipe(value):
    result = aliases(value, {"surface": "scope"})
    if not isinstance(result, dict):
        return result
    if "scope" in result:
        result["scope"] = aliases(result["scope"], {"observable": "readonly", "protected": "no_access"})
    flow = result.get("orchestrator", result)
    if isinstance(flow, dict) and isinstance(flow.get("operators"), dict):
        flow["operators"] = {k: reference(v) for k, v in flow["operators"].items()}
    if isinstance(flow, dict) and flow.get("use") == "rrsi":
        config = flow.get("config", {})
        if config.get("feedback_scope") == "gate_aggregates":
            config["feedback_scope"] = "val_aggregates"
    for section, field in (
        ("target", "adapter"),
        ("worker", "client"),
        ("evaluation", "pairwise"),
    ):
        owner = result.get(section)
        if isinstance(owner, dict) and isinstance(owner.get(field), dict):
            binding = reference(owner[field])
            owner[field] = worker_reference(binding) if section == "worker" else binding
    worker = result.get("worker")
    if isinstance(worker, dict) and isinstance(worker.get("models"), dict):
        for model in worker["models"].values():
            if isinstance(model, dict) and isinstance(model.get("client"), dict):
                model["client"] = worker_reference(reference(model["client"]))
    if isinstance(result.get("experience"), dict) and "operator" in result["experience"]:
        result["experience"]["operator"] = reference(result["experience"]["operator"])
        model = result["experience"].get("model")
        if isinstance(model, dict) and isinstance(model.get("client"), dict):
            model["client"] = worker_reference(reference(model["client"]))
    return result


def record(value):
    """Interpret legacy structured facts without editing bytes, IDs or digests."""
    if isinstance(value, list):
        return [record(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "$map" in value:
        pairs = record(dict(value["$map"]))
        return {"$map": [[k, v] for k, v in pairs.items()]}
    opaque = {
        "public_input",
        "output",
        "scoring_input",
        "raw_usage",
        "raw",
        "scores",
        "metrics",
        "metric_definitions",
        "files",
        "source",
        "grading",
        "execution",
    }

    def child(key, item):
        own_config = isinstance(item, dict) and (
            ("schema_version" in item and "target" in item and ("scope" in item or "surface" in item))
            or ("implementation_id" in item and "operators" in item)
        )
        if key in opaque or (key == "config" and not own_config):
            return deepcopy(item)
        return record(item)

    result = {k: child(k, v) for k, v in value.items()}
    if "$type" in result:
        result["$type"] = {
            "SurfaceSpec": "ScopeSpec",
            "SurfaceView": "ScopeView",
        }.get(result["$type"], result["$type"])
        if result["$type"] == "ScopeSpec":
            result["fields"] = aliases(
                result["fields"],
                {"observable_globs": "readonly_globs", "protected_globs": "no_access_globs"},
            )
        if result["$type"] == "VersionSummary":
            result["fields"] = aliases(result["fields"], {"gate_score": "val_score"})
    if "schema_version" in result and ("surface" in result or "scope" in result):
        result = recipe(result)
    if "operators" in result and "implementation_id" in result:
        result = aliases(result, {"surface": "scope"})
        result["operators"] = {k: reference(v) for k, v in result["operators"].items()}
    if "path" in result and "parent_id" in result and "surface" in result:
        result = aliases(result, {"surface": "scope"})
    if "editable_components" in result:
        result = aliases(result, {"observable_components": "readonly_components"})
    if "editable_globs" in result:
        result = aliases(result, {"observable_globs": "readonly_globs", "protected_globs": "no_access_globs"})
    if "split" in result:
        result["split"] = SPLITS.get(result["split"], result["split"])
    if "purpose" in result:
        result["purpose"] = SPLITS.get(result["purpose"], result["purpose"])
    if isinstance(result.get("module"), str):
        result = reference(result)
    return result


def experiment(value):
    result = recipe(value)
    if isinstance(result.get("benchmark"), dict) and "counts" in result["benchmark"]:
        result["benchmark"]["counts"] = aliases(result["benchmark"]["counts"], SPLITS)
    if isinstance(result.get("evolution"), dict):
        result["evolution"] = aliases(result["evolution"], {"observable_components": "readonly_components"})
    return result


def renamed_keywords(**names):
    """Compatibility for existing public function keyword parameters."""

    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            for old, new in names.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(f"Conflicting old and new names: {old}, {new}")
                    kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

        return call

    return decorate


def dataset_manifest(value):
    """Normalize framework role keys, retaining the external source and file IDs."""
    result = deepcopy(value)
    if not isinstance(result, dict):
        return result
    for field in (
        "counts",
        "members",
        "native_roles",
        "eligible_counts",
        "excluded_family_ids",
        "excluded_duplicate_ids",
    ):
        if isinstance(result.get(field), dict):
            result[field] = aliases(result[field], SPLITS)
    return result


DATASET_FILES = {"gate.jsonl": "val.jsonl", "sealed.jsonl": "test.jsonl"}


def verify_dataset_contents(root, original, expected, files, label):
    """Compare the same membership/bytes under either declared role vocabulary."""
    from corsi.substrate.storage._archive_storage import read_regular

    interpreted = dataset_manifest(original)
    interpreted["sha256"] = aliases(interpreted["sha256"], DATASET_FILES)
    previous = {new: old for old, new in DATASET_FILES.items()}

    def filename(name):
        return name if name in original["sha256"] else previous[name]

    if interpreted != expected or any(read_regular(root, filename(name)) != payload for name, payload in files.items()):
        raise ValueError(label + " dataset or manifest changed")
    return original
