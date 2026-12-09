# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Strict YAML experiment composition, compiled into the existing Recipe."""

import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import yaml

from corsi.adapters.benchmarks.binding import (
    dataset_provider,
    experiment_binding,
    experiment_entry,
    experiment_name,
    resolve_input_paths,
    resolve_reference,
    resolve_type,
    verify_dataset_inputs,
)
from corsi.adapters.shared.harness_options import normalize_native
from corsi.agents.registry import harness, load_managed_environment
from corsi.run.profiles import profile_path
from corsi.substrate.configuration import integer, number
from corsi.substrate.yaml_config import load_configuration


class ExperimentError(ValueError):
    pass


class MissingManagedEnvironment(ExperimentError):
    pass


def _merge(base, override, path=()):
    if path in (("evolution", "modules"), ("agent", "components")):
        return deepcopy(override)
    both_mappings = isinstance(base, dict) and isinstance(override, dict)
    if both_mappings and path == ("benchmark",):
        identity_keys = {"use", "module", "name", "variant"}
        if any(override[key] != base.get(key) for key in identity_keys & override.keys()):
            identity = {}
            if set(override) & identity_keys == {"variant"}:
                identity["use"] = base.get("use")
            return dict(identity, **deepcopy(override))
    if both_mappings and path == ("evolution",):
        if "strategy" in override and override["strategy"] != base.get("strategy"):
            return deepcopy(override)
    if both_mappings and path == ("orchestrator", "operators", "optimize", "config", "agent"):
        if "backend" in override and override["backend"] != base.get("backend"):
            return deepcopy(override)
    operator_binding = len(path) == 3 and path[:2] == ("orchestrator", "operators")
    if operator_binding and isinstance(override, dict) and set(override) & {"use", "module", "name"}:
        return deepcopy(override)
    if not isinstance(base, dict) or not isinstance(override, dict):
        return deepcopy(override)
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = _merge(result[key], value, path + (key,)) if key in result else deepcopy(value)
    return result


def _config_path(value):
    value = os.fspath(value)
    if not value.startswith("builtin:"):
        return Path(value)
    try:
        return profile_path(value.removeprefix("builtin:"))
    except (ValueError, OSError) as exc:
        raise ExperimentError(str(exc)) from exc


def _bind_evolution(result, explicit):
    """Bind one complete policy; legacy extends still calls this at each layer."""
    if "evolution" not in result or (result.get("loop") or {}).get("max_attempts") == 0:
        return
    from corsi.run.evolution import bindings
    from corsi.run.evolution_policy import normalize
    from corsi.run.harness import effective_resource_profile, resource_declaration

    try:
        agent = result.get("agent", {})
        declarations = resource_declaration(
            harness(agent.get("backend")),
            agent.get("components"),
            profile=effective_resource_profile(agent, result.get("evolution")),
            target=agent.get("target"),
        )
        result["evolution"] = normalize(result["evolution"], declarations)
        from corsi.run.native_methods import METHODS

        if result["evolution"]["strategy"] in METHODS:
            return
        expected = bindings(result["evolution"], declarations)
        for stage, binding in expected.items():
            if stage in explicit and explicit[stage] != binding:
                raise ValueError("evolution conflicts with explicit " + stage + " binding")
        result.setdefault("orchestrator", {}).setdefault("operators", {}).update(expected)
    except ValueError as exc:
        raise ExperimentError(str(exc)) from exc


def _read(path, active, sources, *, content=None):
    try:
        path = _config_path(path).resolve(strict=content is None)
    except OSError as exc:
        raise ExperimentError("Experiment configuration file is missing or unreadable") from exc
    if path in active or len(active) >= 16:
        raise ExperimentError("Experiment extends cycle or depth limit")
    raw = path.read_bytes() if content is None else content
    if len(raw) > 1024 * 1024:
        raise ExperimentError("Experiment YAML exceeds size limit")
    try:
        value = load_configuration(raw)
        json.dumps(value, allow_nan=False)
    except (yaml.YAMLError, TypeError, ValueError, RecursionError) as exc:
        raise ExperimentError(f"Invalid experiment YAML: {path.name}") from exc
    if not isinstance(value, dict):
        raise ExperimentError("Experiment must be a mapping")
    from corsi.compatibility import experiment as canonical_experiment

    value = canonical_experiment(value)
    parent = value.pop("extends", None)
    inherited = {}
    if parent is not None:
        if not isinstance(parent, str) or not parent.strip():
            raise ExperimentError("extends must name one YAML file")
        reference = parent if parent.startswith("builtin:") else path.parent / parent
        inherited = _read(reference, active + (path,), sources)
    sources.append(dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest()))
    from corsi.run.native_methods import METHODS

    previous = (inherited.get("evolution") or {}).get("strategy")
    selected = (value.get("evolution") or {}).get("strategy", previous)
    if selected in METHODS and selected != previous:
        inherited.pop("orchestrator", None)
        inherited.pop("recipe", None)
    if "recipe" in value:
        reference = value["recipe"]
        if not isinstance(reference, str) or not reference.strip():
            raise ExperimentError("recipe must name a method Recipe YAML")
        value["recipe"] = str((path.parent / reference).resolve())
    result = _merge(inherited, value)
    agent_value = value.get("agent", {})
    if isinstance(agent_value, dict) and "components_file" in agent_value:
        from corsi.agents.components import read_component_file

        if "components" in agent_value or not isinstance(agent_value["components_file"], str):
            raise ExperimentError("Use components_file OR frozen components mapping")
        declaration = path.parent / agent_value["components_file"]
        if content is not None and not path.parent.exists():
            declaration = Path(os.path.normpath(declaration))
        declaration = declaration.resolve(strict=True)
        try:
            declarations, raw_components = read_component_file(declaration)
        except (ValueError, yaml.YAMLError) as exc:
            raise ExperimentError(str(exc)) from exc
        result["agent"].pop("components_file", None)
        result["agent"]["components"] = declarations
        sources.append(dict(path=str(declaration), sha256=hashlib.sha256(raw_components).hexdigest()))
    if value.get("schema_version") != 3:
        _bind_evolution(result, value.get("orchestrator", {}).get("operators", {}))
    # Each file's own paths are resolved where declared, before inheritance.
    if value.get("transfer_from") is not None:
        if not isinstance(value["transfer_from"], str) or not value["transfer_from"].strip():
            raise ExperimentError("transfer_from must name a completed source run")
        result["transfer_from"] = str((path.parent / value["transfer_from"]).resolve())
    agent = value.get("agent", {})
    if isinstance(agent, dict) and agent.get("environment") is not None:
        if not isinstance(agent["environment"], str) or not agent["environment"].strip():
            raise ExperimentError("agent.environment must be a path")
        result["agent"]["environment"] = str((path.parent / agent["environment"]).resolve())
    worker = agent.get("worker", {}) if isinstance(agent, dict) else {}
    if isinstance(worker, dict) and worker.get("environment") is not None:
        if not isinstance(worker["environment"], str) or not worker["environment"].strip():
            raise ExperimentError("agent.worker.environment must be a path")
        result["agent"]["worker"]["environment"] = str((path.parent / worker["environment"]).resolve())
    budget = value.get("loop", {}).get("budget", {}) if isinstance(value.get("loop", {}), dict) else {}
    if isinstance(budget, dict) and budget.get("price_file") is not None:
        if not isinstance(budget["price_file"], str):
            raise ExperimentError("budget.price_file must be a path")
        result["loop"]["budget"]["price_file"] = str((path.parent / budget["price_file"]).resolve())
    benchmark = result.get("benchmark")
    if isinstance(benchmark, dict):
        resolve_input_paths(benchmark, path.parent)
    return result


def _keys(value, allowed, label):
    if not isinstance(value, dict):
        raise ExperimentError(f"{label}: expected a mapping, got {value!r}")
    unknown = sorted(set(value) - set(allowed), key=str)
    if unknown:
        paths = ", ".join(f"{label}.{key}={value[key]!r}" for key in unknown)
        raise ExperimentError(f"{paths}: expected fields from {', '.join(allowed)}")


def _validate_operator_binding(stage, binding, *, partial=False):
    from corsi.kernel.recipe import validate_operator_binding
    from corsi.substrate.configuration import ConfigurationError

    try:
        validate_operator_binding(binding, partial=partial, stage=stage)
    except ConfigurationError as exc:
        path = ".".join(filter(None, ("orchestrator", "operators", stage, exc.path)))
        raise ExperimentError(f"{path}: {exc.reason}") from None


def _no_secrets(value):
    if isinstance(value, dict):
        if {key.lower() for key in value} & {
            "api_key",
            "base_url",
            "password",
            "authorization",
            "access_token",
            "secret",
        }:
            raise ExperimentError("Use credential environment references, not literal credentials")
        for item in value.values():
            _no_secrets(item)
    elif isinstance(value, list):
        for item in value:
            _no_secrets(item)


def load_legacy_experiment(path, *, content=None):
    """Read a legacy configuration graph for explicit migration."""
    from corsi.run.experiment_composition import compose_experiment, read_document

    owner = _config_path(path)
    document = read_document(owner, check_secrets=False, content=content)
    authored = document[1]
    if authored.get("schema_version") == 3:
        return load_experiment(path, content=content)
    if authored.get("schema_version") == 2:
        return compose_experiment(owner, document=document)
    sources = []
    value = _read(path, (), sources, content=content)
    if "extends" in authored and "schema_version" not in authored and value.get("schema_version") == 3:
        value["schema_version"] = 1
    return _validate_config(value, owner, sources)


def load_experiment(path, *, content=None):
    """Load an author-owned, complete Experiment from one YAML document."""
    from corsi.run.experiment_composition import _paths, read_document

    owner, value, source = read_document(_config_path(path), content=content, limit_kib=256)
    if type(value.get("schema_version")) is not int or value["schema_version"] != 3:
        raise ExperimentError(f"schema_version: expected 3, got {value.get('schema_version')!r}")
    _keys(
        value,
        (
            "schema_version",
            "name",
            "mode",
            "agent",
            "benchmark",
            "loop",
            "evaluation",
            "orchestrator",
            "system_prompt",
            "transfer_from",
            "transfer_resources",
            "transfer_method",
            "evolution",
            "training",
            "trace_reference",
            "artifact_stores",
            "broker",
        ),
        "experiment",
    )
    if isinstance(value.get("agent"), dict):
        _keys(value["agent"], ("backend", "environment", "resources", "target", "worker", "components"), "agent")
    policy = value.get("evolution")
    if policy is not None:
        if not isinstance(policy, dict):
            raise ExperimentError(f"evolution: expected a mapping or null, got {policy!r}")
        from corsi.run.evolution_policy import allowed_fields

        try:
            allowed = allowed_fields(policy.get("strategy"))
        except ValueError as exc:
            raise ExperimentError(f"evolution.strategy: {exc}, got {policy.get('strategy')!r}") from exc
        _keys(policy, allowed, "evolution")
    from corsi.run.experiment_composition import _reference

    try:
        sources = [source]
        value = _paths(value, owner, sources)
        if value.get("transfer_from") is not None:
            value["transfer_from"] = str(_reference(value["transfer_from"], owner))
        return _validate_config(value, owner, sources)
    except ExperimentError:
        raise
    except ValueError as exc:
        raise ExperimentError(str(exc)) from exc
    except (KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ExperimentError(f"Invalid or missing Experiment fields ({type(exc).__name__})") from exc


def _normalize_run_options(value):
    """Validate timing, recovery, concurrency and budget for the loaded Experiment."""
    loop, evaluation = value["loop"], value["evaluation"]
    if "concurrency" in loop:
        from corsi.substrate.configuration import concurrency_options

        loop["concurrency"] = concurrency_options(loop["concurrency"])
    from corsi.run.experiment_composition import _limits

    _limits(value)
    _keys(
        loop.get("budget", {}),
        ("token_limit", "cost_limit", "currency", "cost_basis", "price_file"),
        "budget",
    )
    _keys(evaluation.get("recovery", {}), ("max_retries", "initial_delay", "max_delay"), "recovery")
    for key in ("max_attempts", "max_retries"):
        integer(loop.get(key), "loop." + key, 0)
    integer(loop.get("run_seed"), "loop.run_seed")
    number(loop.get("stage_timeout"), "loop.stage_timeout")
    if loop.get("total_timeout") is not None:
        number(loop["total_timeout"], "loop.total_timeout")
    if loop.get("budget", {}).get("token_limit") is not None:
        integer(loop["budget"]["token_limit"], "budget.token_limit", 0)
    integer(evaluation.get("repetitions"), "evaluation.repetitions", 1)
    for key in ("execution_timeout", "grading_timeout", "total_timeout"):
        if evaluation.get(key) is not None:
            number(evaluation[key], "evaluation." + key)


def _require_active_data_source(benchmark):
    if benchmark.get("source") in ("flashrsi_fixed_v1", "flashrsi_prepared_v1"):
        raise ExperimentError(
            "Historical QA data source retired. Use the original CO-RSI version for the "
            "old experiment, or prepare your own files with benchmark.config.source: local."
        )


def _benchmark_config(reference, base_dir):
    entry = experiment_entry(reference)
    config = reference.setdefault("config", {})
    _require_active_data_source(config)
    provider = entry.dataset_provider() if entry is not None else None
    validate_sampling = getattr(provider, "validate_sampling", None)
    if validate_sampling is None or not validate_sampling(config):
        binding = resolve_reference(reference)
        definition = resolve_type(binding)
        normalized = definition.resolve_config(binding["config"], base_dir=base_dir)
        if entry is not None and "source" in config:
            normalized["source"] = config["source"]
        reference["config"] = config = normalized
    return entry, config


def _validate_config(value, path, sources):
    from corsi.compatibility import experiment as canonical_experiment

    value = canonical_experiment(value)
    _no_secrets(value)
    _keys(
        value,
        (
            "schema_version",
            "name",
            "mode",
            "agent",
            "benchmark",
            "loop",
            "evaluation",
            "orchestrator",
            "system_prompt",
            "transfer_from",
            "transfer_resources",
            "transfer_method",
            "evolution",
            "training",
            "recipe",
            "trace_reference",
            "artifact_stores",
            "broker",
        ),
        "experiment",
    )
    version = value.get("schema_version")
    if type(version) is not int or version not in (1, 3):
        raise ExperimentError("Unsupported experiment schema_version")
    single_file = version == 3
    if not isinstance(value.get("name"), str) or not value["name"].strip():
        raise ExperimentError("Experiment name is required")
    if "artifact_stores" in value:
        from corsi.run.broker_environment import validate_artifact_stores

        validate_artifact_stores(value["artifact_stores"])
    if "broker" in value:
        _keys(value["broker"], ("max_calls",), "broker")
        if "max_calls" in value["broker"]:
            integer(value["broker"]["max_calls"], "broker.max_calls", 1)
    agent, benchmark_ref = value.get("agent"), value.get("benchmark")
    _keys(agent, ("backend", "environment", "resources", "target", "worker", "components"), "agent")
    orchestrator = value.get("orchestrator")
    selected = harness(agent.get("backend"))
    if agent["backend"] == "codex":
        from corsi.agents.codex import LEGACY_ERROR

        components = agent.get("components")
        if isinstance(components, dict) and any(
            isinstance(paths, list)
            and any(isinstance(resource, str) and resource.startswith("python_core/") for resource in paths)
            for paths in components.values()
        ):
            raise ExperimentError(LEGACY_ERROR)
    entry, benchmark = _benchmark_config(benchmark_ref, Path(path).resolve().parent)
    provider = entry.dataset_provider() if entry is not None else None
    task_kind = entry.task_kind if entry is not None else None
    if task_kind is None:
        task_kind = getattr(resolve_type(experiment_binding(benchmark_ref)), "task_kind", None)
    from corsi.run.harness import effective_resource_profile, resource_declaration

    try:
        resource_profile = effective_resource_profile(agent, value.get("evolution"))
    except ValueError as error:
        raise ExperimentError(str(error)) from error

    if resource_profile not in selected.resource_profiles:
        raise ExperimentError("Unknown harness resource profile")
    if agent["backend"] == "jiuwenswarm-source":
        from corsi.agents.jiuwenswarm.source import validate_experiment_profile

        validate_experiment_profile(resource_profile, task_kind, value.get("evolution"))
    try:
        declarations = resource_declaration(
            selected, agent.get("components"), profile=resource_profile, target=agent.get("target")
        )
    except ValueError as error:
        raise ExperimentError(str(error)) from error
    if agent["backend"] == "jiuwenswarm":
        from corsi.agents.jiuwenswarm import validate_experiment_profile

        agent["components"] = declarations
        validate_experiment_profile(resource_profile, task_kind, agent.get("target", {}))
    elif "components" in agent:
        if resource_profile not in selected.evolution_profiles:
            raise ExperimentError("Custom components require the isolated liteagent evolution profile")
        agent["components"] = declarations
    evaluation_only = (value.get("loop") or {}).get("max_attempts") == 0
    from corsi.adapters.benchmarks.pinned_data import full_pool

    counts = benchmark.get("counts", dict(train=0, val=0, test=0))
    policy = value.get("evolution")
    strategy = policy.get("strategy") if isinstance(policy, dict) else None
    validate_splits = getattr(provider, "validate_run_splits", None)
    train_only_search = (
        validate_splits(
            benchmark,
            evaluation_only=evaluation_only,
            strategy=strategy,
        )
        if validate_splits is not None
        else False
    )
    if not full_pool(counts):
        valid_counts = isinstance(counts, dict) and set(counts) == {"train", "val", "test"}
        if not valid_counts or any(type(count) is not int or count < 0 for count in counts.values()):
            raise ExperimentError("Benchmark counts must be three nonnegative integers or all for every split")
    method_operators = None
    if single_file:
        from corsi.orchestration.assembly import configurable_bindings, load
        from corsi.run.native_methods import METHOD_FLOWS, uses_method_flow
        from corsi.substrate.configuration import ConfigurationError

        _keys(orchestrator, ("use", "config", "operators"), "orchestrator")
        use = orchestrator.get("use")
        strategy = (value.get("evolution") or {}).get("strategy")
        if evaluation_only != (use == "evaluation"):
            raise ExperimentError("orchestrator.use: evaluation requires loop.max_attempts=0")
        if not evaluation_only and strategy in METHOD_FLOWS and not uses_method_flow(strategy, orchestrator):
            raise ExperimentError("orchestrator.use: conflicts with evolution.strategy")
        if (evaluation_only or strategy in METHOD_FLOWS) and value.get("training") is not None:
            raise ExperimentError("training: expected null for this orchestrator")
        configurable_bindings(use, orchestrator.get("operators"))
        options = orchestrator.get("config", {})
        try:
            orchestrator["config"] = load(use).normalize_config(options)
        except ConfigurationError as exc:
            suffix = "." + exc.path if exc.path else ""
            raise ExperimentError(f"orchestrator.config{suffix}: {exc.reason}") from exc
    else:
        from corsi.run.native_methods import configure

        if evaluation_only:
            value.pop("recipe", None)
            value["orchestrator"] = dict(use="evaluation", config={}, operators={})
            value["training"] = None
            for field in ("candidate_train", "stage_overrides"):
                value["loop"].pop(field, None)
        else:
            method_operators = configure(value, sources=sources)
    if not counts["train"] or (not train_only_search and not counts["val"]):
        if value.get("loop", {}).get("max_attempts") != 0 or value.get("training") is not None:
            raise ExperimentError("Evaluation-only datasets require zero evolution and training: null")
    if value.get("training") is not None:
        if full_pool(counts):
            raise ExperimentError("Epoch scheduling requires explicit sample counts")
        training = value["training"]
        _keys(training, ("num_epochs", "batch_size"), "training")
        for key in ("num_epochs", "batch_size"):
            integer(training.get(key), "training." + key, 1)
        attempts = training["num_epochs"] * ((counts["train"] + training["batch_size"] - 1) // training["batch_size"])
        loop = value.get("loop")
        if not isinstance(loop, dict):
            raise ExperimentError("Training requires loop configuration")
        if loop.get("max_attempts") is not None and (
            type(loop["max_attempts"]) is not int or loop["max_attempts"] not in (0, attempts)
        ):
            raise ExperimentError(
                "loop.max_attempts must match complete training epochs, or be 0 for baseline/transfer"
            )
        if loop.get("max_attempts") is None:
            loop["max_attempts"] = attempts
        flow = value.get("orchestrator", {})
        from corsi.orchestration.assembly import operator_slots

        stages, _ = operator_slots(flow.get("use", "default"))
        _keys(flow.get("operators"), stages, "operators")
        rollout = value["orchestrator"]["operators"].get("rollout", {})
        _validate_operator_binding("rollout", rollout, partial=not single_file)
        if single_file and (rollout.get("module"), rollout.get("name")) != (
            "library.common.operators.rollout.epoch_batch",
            "EpochBatchSampler",
        ):
            raise ExperimentError("orchestrator.operators.rollout: training requires EpochBatchSampler")
        if "config" in rollout:
            _keys(
                rollout["config"],
                ("batch_size", "num_epochs", "seed"),
                "epoch rollout config; use training instead of sample_size",
            )
            expected = dict(training, seed=benchmark.get("seed", 0))
            if any(expected[key] != val for key, val in rollout["config"].items()):
                raise ExperimentError("Rollout parameters must match training and benchmark.seed")
        value["orchestrator"]["operators"]["rollout"] = dict(
            module="library.common.operators.rollout.epoch_batch",
            name="EpochBatchSampler",
            config=dict(training, seed=benchmark.get("seed", 0)),
            **({"metering": rollout["metering"]} if "metering" in rollout else {}),
        )
    if agent.get("resources") in ("benchmark-initial", "benchmark-evolution"):
        loop, target = value.get("loop"), agent.get("target")
        image_error = "Native initial baseline requires zero evolution and an isolated task image"
        if not isinstance(loop, dict) or not isinstance(target, dict) or not target.get("container_image"):
            raise ExperimentError(image_error)
        if agent["resources"] == "benchmark-initial" and loop.get("max_attempts") != 0:
            raise ExperimentError(image_error)
        if target.get("enable_file_tools") is not True or target.get("model_only_network") is not True:
            raise ExperimentError("Native supplied-context baseline requires file tools and model-only network")
    if value.get("evolution") is not None and not evaluation_only:
        from corsi.run.evolution import compile_policy
        from corsi.substrate.configuration import ConfigurationError

        try:
            _, operators = compile_policy(
                value,
                selected.no_access,
                declarations,
                instruction_file=selected.instruction_file,
                evolution_paths=selected.evolution_paths,
                backend=agent["backend"],
                method_operators=method_operators,
                explicit_bindings=single_file,
            )
        except ConfigurationError as exc:
            if exc.path.startswith("orchestrator."):
                raise
            raise ExperimentError(f"evolution.{exc.path}: {exc.reason}") from exc
        from corsi.run.harness import validate_evolution_profile

        try:
            validate_evolution_profile(agent, value["evolution"], operators=operators)
        except ValueError as exc:
            raise ExperimentError(str(exc)) from exc
        if method_operators is not None:
            value["orchestrator"]["operators"] = operators
    elif agent["backend"] == "jiuwenswarm" and value.get("loop", {}).get("max_attempts") != 0:
        raise ExperimentError("JiuwenSwarm nonzero attempts require an explicit evolution policy")
    if (value.get("loop") or {}).get("max_attempts") == 0:
        agent.setdefault("worker", {})
    if (
        agent.get("resources") == "benchmark-evolution"
        and value["loop"].get("max_attempts") != 0
        and not value.get("evolution")
    ):
        raise ExperimentError("Evolution profile requires an explicit evolution policy or frozen transfer")
    if "transfer_resources" in value:
        from corsi.agents.components import component_names

        try:
            component_names(value["transfer_resources"], "transfer_resources", declarations=declarations)
        except ValueError as exc:
            raise ExperimentError(str(exc)) from exc
        if not value.get("transfer_from"):
            raise ExperimentError("transfer_resources requires transfer_from")
    if "transfer_method" in value:
        from corsi.run.experiment_composition import METHOD_STRATEGIES

        method = value["transfer_method"]
        if "transfer_resources" not in value or not isinstance(method, str) or method not in METHOD_STRATEGIES:
            raise ExperimentError("transfer_method requires transfer_resources and a registered evolution method")
    if task_kind not in selected.task_kinds:
        raise ExperimentError("Harness does not support this benchmark task kind")
    # Native normalizers reject typos, unsupported options and credential values.
    from corsi.adapters.workers.client import AgentClient
    from corsi.run.harness import worker_selection

    roles = {}
    worker_options = None
    for role in ("target",) if evaluation_only else ("target", "worker"):
        if not isinstance(agent.get(role), dict):
            raise ExperimentError("target/worker must be option mappings")
        config = dict(agent[role])
        if "worker_execution" in config:
            raise ExperimentError("Use agent.worker.execution; worker_execution is a frozen Recipe field")
        base_dir = Path(path).resolve().parent
        if role == "target":
            if "backend" in config or "environment" in config:
                raise ExperimentError("Set Target backend and environment in agent")
            if task_kind == "repository_patch" and not config.get("container_image"):
                raise ExperimentError("Repository patch execution requires a Broker Task image")
            backend = agent["backend"]
            environment = agent.get("environment")
        else:
            try:
                worker_options = worker_selection(agent, value["orchestrator"]["operators"])
            except ValueError as exc:
                raise ExperimentError(str(exc)) from exc
            if worker_options.get("kind") == "llm":
                # Operators call the Worker's model themselves: no Harness Worker to check.
                roles[role] = dict(
                    backend="llm", execution="process", image=None, budget=dict(timeout=worker_options["timeout"])
                )
                continue
            config = dict(worker_options)
            backend = config.pop("backend")
            environment = config.pop("environment", None)
            image = config.get("container_image")
            if image and environment is not None:
                raise ExperimentError("Worker cannot select both an image and a local environment")
            if image is None:
                config.pop("container_image", None)
            if environment is not None and not harness(backend).external:
                raise ExperimentError("Bundled Worker uses the main environment")
            if environment is None and backend == agent["backend"]:
                environment = agent.get("environment")
        if role == "worker":
            execution = config.pop("execution", None)
            if backend == "jiuwenswarm":
                config["worker_execution"] = execution
        config["backend"] = backend
        if role == "target" and backend == "jiuwenswarm-source":
            explicit = agent.get("resources")
            previous = config.pop("source_resources", None)
            if explicit is not None and previous not in (None, resource_profile):
                raise ExperimentError("JiuwenSwarm source resource profile differs from Target configuration")
            if explicit is None and previous == "joint" and resource_profile == "text":
                for key in ("source_resources", "prompt_profile", "prompt_profile_identity"):
                    config.pop(key, None)
                    agent[role].pop(key, None)
            if resource_profile != "text":
                config["source_resources"] = resource_profile
        if harness(backend).external and not (
            config.get("container_image") or config.get("worker_execution") == "broker"
        ):
            if not environment:
                raise ExperimentError("YAML external harness requires a managed environment")
            config.update(source_dir=".", python_executable="python")
        if role == "target":
            try:
                normalized = normalize_native(config, base_dir)
            except FileNotFoundError as exc:
                if backend != "jiuwenswarm-source" or not config.get("source_environment"):
                    raise
                raise MissingManagedEnvironment(
                    f"Prepare the JiuwenSwarm source environment at {config['source_environment']} "
                    "with corsi agent setup --backend jiuwenswarm-source --directory PATH"
                ) from exc
        else:
            normalized = AgentClient.normalize_config(config, base_dir=base_dir)
            if "ask" not in normalized["operations"]:
                raise ExperimentError("Experiment evolution requires a Worker with ask enabled")
            worker_options["operations"] = normalized["operations"]
        role_options = agent["target"] if role == "target" else worker_options
        if "runtime_identity" in normalized:
            role_options["runtime_identity"] = deepcopy(normalized["runtime_identity"])
        if "source_build_identity" in normalized:
            for key in ("source_environment", "source_build_identity"):
                agent[role][key] = deepcopy(normalized[key])
        if role == "target" and backend == "jiuwenswarm-source" and resource_profile != "text":
            for key in ("source_resources", "prompt_profile", "prompt_profile_identity"):
                if key in normalized:
                    role_options[key] = deepcopy(normalized[key])
        budget_fields = ("max_turns", "timeout", "max_calls")
        role_options.update({key: normalized[key] for key in budget_fields if key in normalized})
        from corsi.substrate.sandbox.options import broker_options

        role_options.update(broker_options(normalized))
        role_info = {
            **broker_options(normalized),
            "backend": backend,
            "execution": "container" if normalized.get("container_image") else "process",
            "image": normalized.get("container_image"),
        }
        if role == "worker":
            from corsi.adapters.shared.worker_options import operation_config

            role_info["operations"] = {}
            for operation in normalized["operations"]:
                budget = operation_config(normalized, operation)
                role_info["operations"][operation] = {key: budget[key] for key in budget_fields if key in budget}
                if role_info["execution"] == "container":
                    role_info["operations"][operation].setdefault("max_calls", budget.get("max_turns"))
        else:
            budget = {key: normalized[key] for key in budget_fields if key in normalized}
            role_info["budget"] = budget
        roles[role] = role_info
        if (
            role == "target"
            and backend == "jiuwenswarm"
            and config.get("prompt_profile") in ("qa_text_v1", "qa_skill_v1")
        ):
            # Freeze the trusted implementation before composition and preparation,
            # rather than first discovering its identity during Target execution.
            agent[role]["prompt_profile_identity"] = deepcopy(normalized["prompt_profile_identity"])
    if not selected.external and agent.get("environment") is not None:
        raise ExperimentError("Bundled harness uses the main environment")
    _keys(
        value.get("loop"),
        (
            "max_attempts",
            "run_seed",
            "stage_timeout",
            "max_retries",
            "total_timeout",
            "budget",
            "concurrency",
            "candidate_train",
            "stage_overrides",
        ),
        "loop",
    )
    _keys(
        value.get("evaluation"),
        ("repetitions", "execution_timeout", "grading_timeout", "total_timeout", "recovery"),
        "evaluation",
    )
    from corsi.orchestration.assembly import configurable_bindings

    flow = value.get("orchestrator", {})
    try:
        configurable_bindings(flow.get("use", "default"), flow.get("operators"))
    except ValueError as exc:
        raise ExperimentError(str(exc)) from exc
    _normalize_run_options(value)
    loop = value["loop"]
    for stage, binding in value["orchestrator"]["operators"].items():
        _validate_operator_binding(stage, binding)
    from corsi.run.swebench_reference import validate as validate_trace_reference

    validate_trace_reference(value)
    if not isinstance(value.get("system_prompt"), str) or (
        not selected.preserve_instruction and not value["system_prompt"].strip()
    ):
        raise ExperimentError("A neutral system_prompt is required")
    if agent["backend"] == "jiuwenswarm-source":
        from corsi.agents.jiuwenswarm.source import validate_experiment_instruction

        validate_experiment_instruction(resource_profile, value["system_prompt"])
    if "mode" in value:
        from corsi.run.experiment_composition import MODES

        mode = value["mode"]
        mode_error = "Experiment mode differs from its execution configuration"
        if not isinstance(mode, str) or mode not in MODES:
            raise ExperimentError(mode_error)
        if (mode == "transfer") != bool(value.get("transfer_from")):
            raise ExperimentError(mode_error)
        if (mode == "evolution") != (loop["max_attempts"] > 0):
            raise ExperimentError(mode_error)
        if mode != "evolution" and value.get("training") is not None:
            raise ExperimentError(mode_error)
    if value.get("transfer_from") is not None and loop["max_attempts"] != 0:
        raise ExperimentError("Frozen transfer requires loop.max_attempts=0")
    if worker_options is not None:
        agent["worker"] = worker_options
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return dict(
        schema_version=version,
        config=value,
        sha256=hashlib.sha256(encoded).hexdigest(),
        sources=sources,
        roles=roles,
    )


def builtin_experiment(name):
    return profile_path(f"{name}/{name}.yaml")


def effective_experiment_config(config, operation):
    """Project a complete source configuration onto its recorded operation."""
    if operation != "evaluate" or config["loop"]["max_attempts"] == 0:
        return config
    effective = deepcopy(config)
    effective.pop("evolution", None)
    effective.pop("trace_reference", None)
    if "mode" in effective:
        effective["mode"] = "baseline"
    effective["agent"]["worker"] = {}
    effective["training"] = None
    effective["orchestrator"] = dict(use="evaluation", config={}, operators={})
    effective["loop"]["max_attempts"] = 0
    for field in ("candidate_train", "stage_overrides"):
        effective["loop"].pop(field, None)
    return effective


def plan_experiment(path, destination, *, frozen=None, operation=None, cancelled=lambda: False):
    """Compile future inputs by inspecting the selected Benchmark without creating directories."""
    resolved = load_experiment(path) if frozen is None else frozen
    path = _config_path(path)
    from corsi.compatibility import experiment as canonical_experiment
    from corsi.run.experiment_composition import validate_action

    if operation is not None:
        validate_action(resolved, operation)
    config = effective_experiment_config(canonical_experiment(resolved["config"]), operation)
    agent, benchmark = config["agent"], config["benchmark"]
    if frozen is not None:
        from corsi.agents.project_source import SOURCE_BACKENDS, current_source_path

        backend = agent["backend"]
        if backend in SOURCE_BACKENDS and "source_layout" not in agent["target"].get("source_build_identity", {}):
            components = agent.get("components") or {}
            if "code" in components:
                paths = components["code"]
                components["code"] = [current_source_path(path, backend) for path in paths]
            modules = (config.get("evolution") or {}).get("modules") or {}
            for name, paths in modules.items():
                modules[name] = [current_source_path(path, backend) for path in paths]
    _require_active_data_source(benchmark["config"])
    selected = harness(agent["backend"])
    native = {}
    from corsi.run.harness import (
        ACE_REFLECTION_GRADER,
        _recipe,
        container_only_target,
        effective_resource_profile,
        resource_declaration,
        target_configuration,
        worker_selection,
    )

    worker_options = None
    if config["orchestrator"]["use"] != "evaluation":
        worker_options = worker_selection(agent, config["orchestrator"]["operators"])
    if selected.external and not container_only_target(config, worker_options):
        try:
            managed = load_managed_environment(agent["backend"], agent["environment"])
        except FileNotFoundError as exc:
            raise MissingManagedEnvironment(
                f"Prepare the {agent['backend']} environment at {agent['environment']} "
                f"with corsi agent setup --backend {agent['backend']} --directory PATH"
            ) from exc
        native = {key: managed[key] for key in ("source_dir", "python_executable")}
        native["environment"] = agent["environment"]

    transfer = None
    resource_transfer = config.get("transfer_from") and "transfer_resources" in config
    if resource_transfer:
        from corsi.run.resource_transfer import rebase_source_export, selected_resources

        expected = (
            resolved["composition"]["method_id"] if resolved["schema_version"] == 2 else config.get("transfer_method")
        )
        method_check = {"expected_method": expected} if expected is not None else {}
        transfer, transferred, root_files = selected_resources(
            config["transfer_from"], config["transfer_resources"], **method_check
        )
        source_target = transfer["target_adapter"]
        target_config = normalize_native(
            target_configuration(agent["backend"], native, agent["target"]),
            Path(path).resolve().parent,
        )
        if source_target["config"] != target_config:
            raise ExperimentError(
                "Frozen resource transfer requires identical Task model references and execution budgets"
            )
        from corsi.agents.components import component_for

        allowed = resource_declaration(
            selected,
            agent.get("components"),
            profile=effective_resource_profile(agent, config.get("evolution")),
            target=agent.get("target"),
        )
        transferred, root_files, removed = rebase_source_export(
            transferred,
            root_files,
            transfer.get("removed", ()),
            agent["backend"],
        )
        if any(
            component_for(path, allowed) not in config["transfer_resources"] for path in set(transferred) | set(removed)
        ):
            raise ExperimentError("Transferred file is outside the destination resource declaration")
        prompt = config["system_prompt"]
    elif config.get("transfer_from"):
        transfer, prompt = _transfer_prompt(config["transfer_from"])
    else:
        prompt = config["system_prompt"]
    provider = dataset_provider(benchmark)
    planner = getattr(provider, "plan_dataset", None)
    name = experiment_name(benchmark)
    sources = resolved["sources"]
    dataset_source = resolved.get("composition", {}).get("references", {}).get("dataset")
    source = dataset_source or (sources[0] if sources else {"path": path})
    dataset_plan = (
        planner(
            deepcopy(benchmark["config"]),
            dict(benchmark=name, base_dir=Path(source["path"]).resolve().parent, cancelled=cancelled),
        )
        if callable(planner)
        else None
    )
    if dataset_plan is not None:
        if not isinstance(dataset_plan, dict) or not isinstance(dataset_plan.get("data"), dict):
            raise ExperimentError("Benchmark dataset plan must declare a data mapping")
        if dataset_plan.get("generated_resources") and not callable(getattr(provider, "materialize_dataset", None)):
            raise ExperimentError("Generated Benchmark resources require materialize_dataset")
        json.dumps(dataset_plan, allow_nan=False)
        verify_dataset_inputs(dataset_plan)
    definition = (
        {"benchmark": name, **dataset_plan["data"]}
        if dataset_plan is not None
        else dict(kind="embedded", benchmark=name, files={})
    )
    grading = dict(benchmark=experiment_binding(benchmark))
    if dataset_plan is not None and "recipe_config" in dataset_plan:
        grading["benchmark"] = dict(grading["benchmark"], config=dataset_plan["recipe_config"])
    profile = dict(
        explicit_bindings=config["schema_version"] == 3,
        benchmark=benchmark,
        dataset_plan=dataset_plan,
        grading=grading,
        target=agent["target"],
        worker=deepcopy(worker_options) if worker_options is not None else {},
        loop=config["loop"],
        evaluation=config["evaluation"],
        operators=config["orchestrator"]["operators"],
        orchestrator=config["orchestrator"],
        system_prompt=prompt,
        resources=effective_resource_profile(agent, config.get("evolution")),
        evolution=config.get("evolution"),
        components=agent.get("components"),
    )
    recipe = _recipe(
        agent["backend"],
        selected,
        native,
        profile,
        grading,
    )
    recipe["name"] = config["name"]
    generated = [
        dict(
            field="target.source",
            path=str(Path(destination).resolve() / "source"),
            kind="directory",
        ),
    ]
    benchmark_field = "evaluation.benchmark.config."
    benchmark_reference = recipe["evaluation"]["benchmark"]
    if (
        benchmark_reference.get("module"),
        benchmark_reference.get("name"),
    ) == ACE_REFLECTION_GRADER:
        benchmark_field += "benchmark.config."
    for item in (dataset_plan or {}).get("generated_resources", ()):
        resource_path = Path(item["path"])
        if resource_path.is_absolute() or not resource_path.parts or ".." in resource_path.parts:
            raise ExperimentError("Generated Benchmark resources require a distinct relative input path")
        if resource_path.parts[0] in ("source", "recipe.yaml", "resolved-experiment.yaml", "resolved-experiment.json"):
            raise ExperimentError("Generated Benchmark resources require a distinct relative input path")
        generated.append(
            dict(
                item,
                field=benchmark_field + item["field"],
                path=str(Path(destination).resolve() / resource_path),
            )
        )
    return dict(
        resolved=resolved,
        profile=profile,
        recipe=recipe,
        data_plan=definition,
        generated_resources=generated,
        base_dir=str(Path(destination).resolve()),
        transfer=transfer,
        resource_transfer=resource_transfer,
        prompt=prompt,
        transferred=transferred if resource_transfer else None,
        root_files=root_files if resource_transfer else None,
    )


def validate_experiment(
    path,
    destination,
    *,
    run_dir=None,
    dataset_cache=None,
    offline=False,
    cancelled=lambda: False,
    frozen=None,
    operation=None,
):
    from corsi.doctor import PreflightError, environment_checks, failed
    from corsi.kernel.recipe import normalize_recipe

    plan = plan_experiment(path, destination, frozen=frozen, operation=operation, cancelled=cancelled)
    resolved = normalize_recipe(plan["recipe"], base_dir=plan["base_dir"], cancelled=cancelled)
    checks = environment_checks(
        resolved.config,
        run_dir=run_dir,
        planned=True,
        offline=offline,
        dataset_cache=dataset_cache,
        data_plan=plan["data_plan"],
        input_resources=resolved.input_resources,
        generated_resources=plan.get("generated_resources", ()),
    )
    if operation == "run" and frozen is None:
        from corsi.run.swebench_reference import broker_readiness

        checks.extend(broker_readiness(plan["resolved"]["config"]))
    if failed(checks):
        raise PreflightError(checks)
    if cancelled():
        raise InterruptedError("Experiment validation cancelled")
    plan["checked_recipe"] = resolved
    return plan


def prepare_experiment(path, destination, *, dataset_cache=None, offline=False, cancelled=lambda: False):
    plan = validate_experiment(
        path,
        destination,
        dataset_cache=dataset_cache,
        offline=offline,
        cancelled=cancelled,
        operation="prepare",
    )
    return prepare_validated_experiment(
        plan, destination, dataset_cache=dataset_cache, offline=offline, cancelled=cancelled
    )


def prepare_validated_experiment(plan, destination, *, dataset_cache=None, offline=False, cancelled=lambda: False):
    """Materialize a plan returned by validate_experiment into a staging directory.

    Use the same input settings as validation. The staging directory can differ
    from the planned destination and may contain partial files on failure.
    The caller owns publication and cleanup.
    """
    from corsi.compatibility import experiment as canonical_experiment
    from corsi.run.harness import container_only_target, prepare_profile

    config = canonical_experiment(plan["resolved"]["config"])
    resolved, profile = plan["resolved"], plan["profile"]
    agent = config["agent"]
    transfer, resource_transfer, prompt = (
        plan["transfer"],
        plan["resource_transfer"],
        plan["prompt"],
    )
    transferred, root_files = plan["transferred"], plan["root_files"]
    recipe_path = prepare_profile(
        destination,
        backend=agent["backend"],
        source_dir=None,
        python_executable=None,
        environment=agent.get("environment"),
        dataset_cache=dataset_cache,
        offline=offline,
        cancelled=cancelled,
        profile=profile,
        container_only=container_only_target(config),
    )
    from corsi.doctor import PreflightError, failed, input_resource_checks

    prepared = plan["checked_recipe"]
    resources = deepcopy(prepared.input_resources)
    actual_config = deepcopy(prepared.config)
    planned_root = Path(plan["base_dir"])
    actual_root = Path(destination).resolve()

    def prepared_path(value):
        path = Path(value)
        return str(actual_root / path.relative_to(planned_root)) if path.is_relative_to(planned_root) else str(path)

    actual_config["target"]["source"] = prepared_path(actual_config["target"]["source"])
    for items in (resources or {}).values():
        for item in items or ():
            item["path"] = prepared_path(item["path"])
    checks = input_resource_checks(actual_config, resources)
    if failed(checks):
        raise PreflightError(checks)
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    recipe["name"] = config["name"]
    if recipe != plan["recipe"]:
        raise ExperimentError("Prepared Recipe differs from the validated memory plan")
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    if transfer is not None:
        if resource_transfer:
            from corsi.run.resource_transfer import install_resources

            install_resources(recipe_path.parent / "source", transferred, root_files, config["transfer_resources"])
        else:
            (recipe_path.parent / "source/prompts/system.md").write_bytes(prompt.encode("utf-8"))
        (recipe_path.parent / "transfer-provenance.json").write_text(json.dumps(transfer, indent=2), encoding="utf-8")
    (recipe_path.parent / "resolved-experiment.yaml").write_text(
        yaml.safe_dump(resolved["config"], sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (recipe_path.parent / "resolved-experiment.json").write_text(
        json.dumps(resolved, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if resource_transfer and _target_reference(prepared.config["target"]["adapter"]) != _target_reference(
        transfer["target_adapter"]
    ):
        raise ExperimentError("Frozen transfer requires the original Target adapter")
    return recipe_path


def _target_reference(reference):
    from corsi.compatibility import reference as canonical

    reference = canonical(reference)
    pair = reference["module"], reference["name"]
    if pair in {
        ("corsi.adapters.targets.harness.legacy", "SnapshotHarness"),
        ("corsi.adapters.targets.harness.agent", "AgentTarget"),
    }:
        return "corsi.adapters.targets.local", "LocalTarget"
    return pair


def _transfer_prompt(directory):
    from corsi.run.resource_transfer import selected_resources

    source, selected, root = selected_resources(directory, ["prompt"])
    if any(
        path != "prompts/system.md" and selected.get(path) != root.get(path)
        for path in set(selected) | {path for path in root if path.startswith("prompts/")}
    ):
        raise ExperimentError(
            "Legacy transfer copies system Prompt only; use transfer_resources for other evolved Prompt files"
        )
    prompt = selected["prompts/system.md"].content
    text = prompt.decode("utf-8")
    if not text.strip():
        raise ExperimentError("Source Prompt is empty")
    return dict(
        source_run_id=source["source_run_id"],
        selected_version=source["selected_version"],
        prompt_sha256=hashlib.sha256(prompt).hexdigest(),
        source_run=str(directory),
        scope="prompts/system.md only; target runtime/tools remain fixed",
    ), text
