# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Prepare harness resources and one Recipe; production never goes through smoke."""

import os
from copy import deepcopy
from pathlib import Path

import yaml

from adapters.workers.jiuwenswarm.worker import JIUWEN_WORKER_IMAGE, jiuwen_worker_execution
from corsi.adapters.benchmarks.binding import (
    dataset_provider,
    experiment_name,
    verify_dataset_inputs,
)
from corsi.adapters.shared.worker_options import ahe_edit_budgets
from corsi.agents.components import backend_rules
from corsi.agents.registry import component, harness, load_managed_environment, resolve

ACE_REFLECTION_GRADER = ("library.algorithms.ace.reflection_grading", "ACEReflectionBenchmark")


def _runtime(backend, source_dir, python_executable, environment, cancelled, *, container_only=False):
    selected = harness(backend)
    if container_only and selected.external:
        return selected, {}
    if environment is not None:
        if source_dir is not None or python_executable is not None or not selected.external:
            raise ValueError("Use one registered managed environment, not source/path overrides")
        managed = resolve(selected.environment_check)(environment, cancelled=cancelled)
        if managed["backend"] != backend:
            raise ValueError("Backend differs from managed environment")
        source_dir, python_executable = managed["source_dir"], managed["python_executable"]
    if selected.external:
        if source_dir is None or python_executable is None:
            raise ValueError("External harness requires fixed source and independent interpreter")
        native = dict(
            source_dir=str(Path(source_dir).resolve()),
            python_executable=os.path.abspath(python_executable),
        )
        if environment is not None:
            native["environment"] = str(Path(environment).resolve())
    else:
        if source_dir is not None or python_executable is not None:
            raise ValueError("Bundled harness uses its registered resources and current interpreter")
        native = {}
    return selected, native


#: The model Worker (``agent.worker.kind: llm``): operators get the Worker's model itself, not a Harness Worker.
LLM_WORKER = "corsi.substrate.metering.model_client:EnvironmentModelClient"


def llm_worker(options):
    """True for a model Worker (``kind: llm``); any other ``kind`` is refused, and so are named models on a Harness
    Worker."""
    options = options or {}
    kind = options.get("kind")
    if kind not in (None, "llm"):
        raise ValueError("agent.worker.kind must be llm, or absent for a Harness Worker")
    if kind is None and options.get("models") is not None:
        raise ValueError("agent.worker.models needs a model Worker (agent.worker.kind: llm)")
    return kind == "llm"


def llm_worker_config(options):
    """The model Worker's client configuration, checked: its fields are ``EnvironmentModelClient``'s, so a Harness
    Worker option is refused. Its named models are ``llm_worker_models``."""
    config = {key: value for key, value in options.items() if key not in ("kind", "models")}
    return _environment_model_config(config, "agent.worker")


def llm_worker_models(options):
    """The model Worker's named models (``agent.worker.models``), each configured as the Worker's model is; an
    operator finds them by name in ``ctx.models``. Empty when none are declared."""
    declared = options.get("models")
    if declared is None:
        return {}
    if not isinstance(declared, dict) or not declared or not all(isinstance(name, str) for name in declared):
        raise ValueError("agent.worker.models must be a nonempty mapping of named models")
    return {name: _environment_model_config(declared[name], f"agent.worker.models.{name}") for name in sorted(declared)}


def _environment_model_config(config, path):
    """``config`` checked as ``EnvironmentModelClient``'s; an error names the field under ``path``."""
    from corsi.substrate.configuration import ConfigurationError
    from corsi.substrate.metering.model_client import EnvironmentModelClient

    try:
        return EnvironmentModelClient.normalize_config(config, base_dir=None)
    except ConfigurationError as exc:
        field = f"{path}.{exc.path}" if exc.path else path
        if exc.reason == "Unknown field":
            raise ValueError(f"{field} is not a model Worker option") from exc
        raise ValueError(f"{field}: {exc.reason}") from exc


def effective_worker(backend, options=None, *, operators=None):
    """Resolve the actual Worker independently from the Task's native runtime."""
    options = options or {}
    if "type" in options:
        raise ValueError(
            "agent.worker.type refers to the retired FlashRSI Worker; select a Harness with agent.worker.backend"
        )
    if llm_worker(options):
        return dict(kind="llm", backend="llm", client=LLM_WORKER, options={}, builtin_editor=False)
    from corsi.run.native_methods import is_liteagent_editor

    builtin = is_liteagent_editor((operators or {}).get("optimize", {}))
    name = options.get("backend", "liteagent" if builtin else backend)
    budgets = ahe_edit_budgets(dict(options, backend=name)) if builtin else {}
    return dict(
        backend=name,
        client="corsi.adapters.workers.client:AgentClient",
        options=budgets,
        builtin_editor=builtin,
    )


def container_only_target(config, worker=None):
    agent = config["agent"]
    backend = agent["backend"]
    if not harness(backend).external or not agent["target"].get("container_image") or config.get("transfer_from"):
        return False
    orchestrator = config["orchestrator"]
    if orchestrator["use"] == "evaluation":
        return True
    if worker is None:
        worker = worker_selection(agent, orchestrator["operators"])
    if worker.get("kind") == "llm":
        return True
    return bool(worker.get("container_image") or worker.get("environment") or worker["backend"] != backend)


def legacy_container_environment(agent):
    target = agent.get("target")
    return (
        agent.get("backend") == "jiuwenswarm"
        and isinstance(target, dict)
        and target.get("container_image") == "corsi-jiuwenswarm:latest"
        and agent.get("environment") == "/opt/corsi-backends/jiuwenswarm"
    )


def worker_image(agent, backend):
    """Select the Worker image independently, retaining explicit local environments."""
    options = agent["worker"]
    if options.get("execution") == "process":
        if options.get("container_image"):
            raise ValueError("Process Worker cannot use a container image")
        return None
    if options.get("container_image") is not None or options.get("environment") is not None:
        return options.get("container_image")
    target_image = agent["target"].get("container_image")
    if target_image not in ("corsi-corsi:latest", "corsi-jiuwenswarm:latest", "corsi-codex:latest"):
        return None
    target = agent["backend"]
    if harness(target).external:
        if target_image != "corsi-jiuwenswarm:latest":
            return None
        if agent.get("environment") is not None and not legacy_container_environment(agent):
            return None
    if backend == target:
        return target_image if harness(backend).worker else None
    return {"liteagent": "corsi-corsi:latest", "jiuwenswarm": JIUWEN_WORKER_IMAGE}.get(backend)


def configure_recipe_editor(recipe, operators):
    """Apply the built-in editor's Worker defaults to a direct Recipe."""
    from corsi.run.native_methods import is_liteagent_editor

    worker = recipe.get("worker")
    client = worker.get("client") if isinstance(worker, dict) else None
    optimize = operators.get("optimize")
    if not isinstance(client, dict):
        return
    if (client.get("module"), client.get("name")) != ("corsi.adapters.workers.client", "AgentClient"):
        return
    if not isinstance(optimize, dict) or not is_liteagent_editor(optimize):
        return
    options = client.get("config", {})
    if isinstance(options, dict):
        client["config"] = dict(options, **ahe_edit_budgets(options))


def worker_selection(agent, operators):
    options = dict(agent["worker"])
    if llm_worker(options):
        models = llm_worker_models(options)
        return dict(llm_worker_config(options), kind="llm", **({"models": models} if models else {}))
    selection = effective_worker(agent["backend"], options, operators=operators)
    options.update(selection["options"], backend=selection["backend"])
    image = worker_image(agent, selection["backend"])
    if options.get("execution") not in (None, "process", "broker", "container"):
        raise ValueError("Worker execution must be process or broker")
    if selection["backend"] == "jiuwenswarm":
        local = not image and options.get("environment") is not None
        options["execution"] = jiuwen_worker_execution(options.get("execution"), local=local)
        if options["execution"] == "broker":
            if options.get("environment") is not None:
                raise ValueError("JiuwenSwarm Broker Worker uses its Task image, not a host environment")
            image = image or JIUWEN_WORKER_IMAGE
    if options.get("execution") in ("broker", "container") and not image:
        raise ValueError("Container Worker requires a container image")
    if image is not None:
        options["container_image"] = image
    else:
        options.pop("container_image", None)
    return options


def worker_configuration(backend, native, options, *, cancelled=None, operators=None):
    options = dict(options)
    if llm_worker(options):
        return effective_worker(backend, options), llm_worker_config(options)
    execution = options.pop("execution", None)
    worker = effective_worker(backend, options, operators=operators)
    actual_backend = worker["backend"]
    if actual_backend == "jiuwenswarm":
        execution = jiuwen_worker_execution(
            execution,
            local=not options.get("container_image") and options.get("environment") is not None,
        )
        options["worker_execution"] = execution
        if execution == "broker":
            if options.get("environment") is not None:
                raise ValueError("JiuwenSwarm Broker Worker uses its Task image, not a host environment")
            options["container_image"] = options.get("container_image") or JIUWEN_WORKER_IMAGE
            return worker, dict(options, backend=actual_backend, **worker["options"])
    if "container_image" in options and options["container_image"] is None:
        options = {key: value for key, value in options.items() if key != "container_image"}
    config = dict(options)
    config.update(worker["options"], backend=worker["backend"])
    if options.get("container_image"):
        return worker, config
    if "backend" in options or "environment" in options:
        name = config.pop("backend")
        environment = config.pop("environment", None)
        selected = harness(name)
        if selected.worker is None:
            raise ValueError(f"Harness {name} does not provide a Worker")
        if name == backend and environment is None:
            worker_native = native
        elif environment is not None and cancelled is None:
            managed = load_managed_environment(name, environment)
            worker_native = {key: managed[key] for key in ("source_dir", "python_executable")}
            worker_native["environment"] = environment
        else:
            _, worker_native = _runtime(name, None, None, environment, cancelled)
        return dict(worker, backend=name), dict(config, backend=name, **worker_native)
    worker_native = native if worker["backend"] == backend else {}
    return worker, dict(config, **worker_native)


def target_configuration(backend, native, options):
    return dict(options, backend=backend, **native)


def effective_resource_profile(agent, policy=None):
    """Resolve preparation resources without adding a redundant user option."""
    if "resources" in agent:
        return agent["resources"]
    if agent.get("backend") == "jiuwenswarm-source":
        from corsi.agents.jiuwenswarm.source import experiment_resource_profile

        if policy is not None:
            return experiment_resource_profile(policy)
        target = agent.get("target")
        return target.get("source_resources", "text") if isinstance(target, dict) else "text"
    return "text"


def validate_evolution_profile(agent, policy, *, operators=None):
    selected = harness(agent["backend"])
    resource_profile = effective_resource_profile(agent, policy)
    if resource_profile not in selected.evolution_profiles:
        raise ValueError("Harness resource profile is not enabled for evolution")
    worker = agent.get("worker", {})
    if "type" in worker:
        effective_worker(agent["backend"], worker, operators=operators)
    # A model Worker has no turns: its operators call the model themselves. The checks below still apply.
    if not llm_worker(worker):
        worker_backend = effective_worker(agent["backend"], worker, operators=operators)["backend"]
        broker_worker = worker.get("container_image") and harness(worker_backend).broker_worker
        if worker_backend == "jiuwenswarm":
            broker_worker = (
                jiuwen_worker_execution(worker.get("execution"), local=worker.get("environment") is not None)
                == "broker"
            )
        if not broker_worker and worker.get("max_turns") != 1:
            raise ValueError("Resource evolution uses a one-turn text Worker")
    strategy = policy["strategy"]
    if agent["backend"] == "jiuwenswarm-source" and strategy == "ahe":
        from corsi.agents.components import _covers
        from corsi.agents.jiuwenswarm.source import TREE_LAYOUT, subtree_exclusions, subtree_layout

        identity = source_layout_identity(agent["target"])
        layout = subtree_layout(identity)
        if layout is not None or identity.get("source_layout") == TREE_LAYOUT:
            excluded = subtree_exclusions() if layout is None else layout["exclude"]
            paths = (path for entries in policy["modules"].values() for path in entries)
            if any(any(_covers(rule, path) for rule in excluded) for path in paths):
                raise ValueError("AHE modules exceed the JiuwenSwarm subtree layout")
    if agent["backend"] == "jiuwenswarm" and strategy == "ahe" and operators is not None:
        if not effective_worker(agent["backend"], worker, operators=operators)["builtin_editor"]:
            raise ValueError("JiuwenSwarm AHE requires the built-in LiteAgent editor")


def bind_scoped_filter(operators, backend):
    """Freeze the selected Harness into built-in resource Filter options."""
    from corsi.compatibility import operator_module

    filter_binding = operators.get("filter", {})
    module = operator_module(filter_binding.get("module"), filter_binding.get("name"))
    resource_bindings = {
        ("library.common.operators.filter.resource_guard", "ResourceGuard"),
        ("library.algorithms.ahe.operators.filter.ahe_manifest_filter", "AHEManifestFilter"),
    }
    if (module, filter_binding.get("name")) in resource_bindings or filter_binding.get("use") in (
        "resource_guard",
        "ahe_manifest_filter",
    ):
        options = filter_binding.get("config", {})
        filter_binding["config"] = dict(options, backend=backend)


def bind_target_scoped_filter(target, operators):
    """Derive the resource Filter backend from an AgentTarget binding."""
    from corsi.compatibility import reference

    adapter = reference(target["adapter"])
    if (adapter["module"], adapter["name"]) in {
        ("corsi.adapters.targets.harness.agent", "AgentTarget"),
        ("corsi.adapters.targets.local", "LocalTarget"),
    }:
        bind_scoped_filter(operators, adapter["config"].get("backend", "liteagent"))


def _environment_selected(client, config):
    """A Recipe Worker model that the environment selects: its metering identity is not the model's own name."""
    return dict(client=component(client, config), provider="openai-compatible", model_name="environment-selected-agent")


def _recipe(backend, selected, native, profile, grading, *, cancelled=None):
    from corsi.run.evolution import compile_policy

    evaluation_only = profile["orchestrator"].get("use") == "evaluation"
    scope_profile = dict(profile, evolution=None) if evaluation_only else profile
    scope, operators = compile_policy(
        scope_profile,
        selected.no_access,
        resource_declaration(
            selected,
            profile.get("components"),
            profile=profile.get("resources", "text"),
            target=profile["target"],
        ),
        instruction_file=selected.instruction_file,
        evolution_paths=selected.evolution_paths,
        backend=backend,
        explicit_bindings=profile.get("explicit_bindings", False),
    )
    bind_scoped_filter(operators, backend)
    policy = profile.get("evolution") or {}
    if policy.get("strategy") == "ace" and profile["loop"]["max_attempts"]:
        grading = deepcopy(grading)
        grading["benchmark"] = dict(
            module=ACE_REFLECTION_GRADER[0],
            name=ACE_REFLECTION_GRADER[1],
            config=dict(benchmark=grading["benchmark"]),
        )
    recipe_worker = None
    if not evaluation_only:
        worker, worker_options = worker_configuration(
            backend, native, profile["worker"], cancelled=cancelled, operators=operators
        )
        recipe_worker = _environment_selected(worker["client"], worker_options)
        if llm_worker(profile["worker"]):
            models = llm_worker_models(profile["worker"])
            if models:
                recipe_worker["models"] = {
                    name: _environment_selected(LLM_WORKER, config) for name, config in models.items()
                }
    return dict(
        schema_version=1,
        name="agent-harness-" + backend,
        target=dict(
            source="source",
            include=["**"],
            exclude=[],
            adapter=component(selected.target, target_configuration(backend, native, profile["target"])),
        ),
        worker=recipe_worker,
        scope=scope,
        orchestrator=dict(profile.get("orchestrator", dict(use="default", config={})), operators=operators),
        loop=deepcopy(profile["loop"]),
        evaluation=dict(deepcopy(profile["evaluation"]), **grading),
    )


def source_layout_identity(target):
    return target.get("source_build_identity") or (
        {"source_layout": target["source_layout"]} if "source_layout" in target else {}
    )


def resource_declaration(selected, explicit=None, *, profile="text", target=None):
    if selected.resource_key == "jiuwenswarm" and selected.artifact_mounts:
        identity = source_layout_identity(target or {})
        if "source_layout" in identity:
            from corsi.agents.components import _covers, rules
            from corsi.agents.jiuwenswarm.source import resource_components

            upper = resource_components(profile, source_identity=identity)
            declaration = upper if explicit is None else rules(explicit)
            for kind, paths in declaration.items():
                for path in paths:
                    if not any(_covers(bound, path) for bound in upper.get(kind, ())):
                        raise ValueError(f"Resource {kind}: {path} exceeds the JiuwenSwarm layout")
            return declaration
    if selected.resource_key == "jiuwenswarm" and selected.resource_categories:
        from corsi.agents.jiuwenswarm import resource_components, validate_components

        explicit = validate_components(explicit if explicit is not None else resource_components(profile), profile)
    return backend_rules(selected, explicit)


def _freeze_declaration(source, selected, explicit=None, *, profile="text", target=None):
    declaration = resource_declaration(selected, explicit, profile=profile, target=target)
    path = source / "components.yaml"
    from corsi.agents.components import read_yaml

    if explicit is not None or not path.is_file() or read_yaml(path.read_bytes()) != declaration:
        path.write_text(yaml.safe_dump(declaration, sort_keys=True), encoding="utf-8")


def prepare_profile(
    destination,
    *,
    backend,
    source_dir,
    python_executable,
    environment,
    dataset_cache,
    offline,
    cancelled,
    profile,
    container_only=False,
):
    benchmark = profile["benchmark"]
    plan = profile["dataset_plan"]
    verify_dataset_inputs(plan)
    selected, native = _runtime(
        backend, source_dir, python_executable, environment, cancelled, container_only=container_only
    )
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=False)
    if plan is not None:
        materialize = getattr(dataset_provider(benchmark), "materialize_dataset", None)
        if callable(materialize):
            name = plan["data"].get("benchmark", experiment_name(benchmark))
            cache = dataset_cache or Path.home() / ".cache/corsi" / name
            materialize(
                deepcopy(plan),
                dict(
                    root=root,
                    cache=Path(cache),
                    offline=offline,
                    cancelled=cancelled,
                ),
            )
    resource_profile = profile.get("resources", "text")
    resource_options = {"profile": resource_profile} if backend == "jiuwenswarm" or resource_profile != "text" else {}
    resource_options.update(
        {key: profile["target"][key] for key in selected.resource_target_options if key in profile["target"]}
    )
    source = resolve(selected.resources)(root / "source", **resource_options)
    _freeze_declaration(
        source,
        selected,
        profile.get("components"),
        profile=profile.get("resources", "text"),
        target=profile["target"],
    )
    instruction = selected.instruction_file
    if profile["loop"]["max_attempts"] and (profile.get("evolution") or {}).get("strategy") in (
        "gepa",
        "ace",
        "opro",
    ):
        if not instruction or not (source / instruction).is_file():
            raise ValueError("Target instruction_file is missing from prepared resources")
        if not (source / instruction).read_text(encoding="utf-8").strip():
            raise ValueError("Target instruction_file must be nonempty UTF-8 text")
        if backend == "liteagent":
            from corsi.agents.components import validate_agent

            selections = validate_agent((source / "agent.yaml").read_bytes())
            if selections.get("prompts", {}).get("system", instruction) != instruction:
                raise ValueError("Target instruction_file differs from the selected system prompt")
    if not selected.preserve_instruction or profile["system_prompt"]:
        (source / (instruction or "prompts/system.md")).write_text(profile["system_prompt"] + "\n", encoding="utf-8")
    recipe = _recipe(
        backend,
        selected,
        native,
        profile,
        profile["grading"],
        cancelled=cancelled,
    )
    path = root / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    return path
