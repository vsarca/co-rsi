# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Experiment policies compiled into the existing Scope and operator contracts."""

from copy import deepcopy

from corsi.agents.components import rules
from corsi.contracts.models import ScopeSpec, validate_relative_path
from corsi.run.evolution_policy import normalize
from corsi.substrate.configuration import ConfigurationError
from corsi.substrate.storage.scope_guard import ScopeGuard

OPTIMIZE_RESOURCE = "library.common.operators.optimize.resource_evolution"


def bindings(config, declarations=None):
    if config["strategy"] == "component_rca":
        args = dict(policy=deepcopy(config), declarations=rules(declarations))
        return dict(
            diagnose=dict(
                module="library.common.operators.diagnose.component_rca",
                name="ComponentDiagnose",
                config=args,
            ),
            optimize=dict(
                module="library.common.operators.optimize.component_rca",
                name="ComponentOptimize",
                config=deepcopy(args),
            ),
        )
    args = {
        key: value
        for key, value in config.items()
        if key not in ("strategy", "editable_components", "readonly_components", "modules")
    }
    return dict(
        diagnose=dict(use="raw_passthrough"),
        optimize=dict(module=OPTIMIZE_RESOURCE, name="BoundedPatchOptimize", config=args),
    )


def ahe_path_allowed(profile, path):
    target = profile.get("target", profile.get("agent", {}).get("target", {}))
    return path.startswith(("prompts/", "skills/")) or bool(target.get("trusted_model_gateway"))


def compile_policy(
    profile,
    no_access,
    declarations=None,
    *,
    instruction_file=None,
    evolution_paths=None,
    backend=None,
    method_operators=None,
    explicit_bindings=False,
):
    policy = profile.get("evolution")
    operators = deepcopy(profile["orchestrator"].get("operators", {}))
    skill_profile = False
    if evolution_paths is not None:
        if backend == "jiuwenswarm":
            from corsi.agents.jiuwenswarm import (
                SKILL_PROFILE,
                resource_components,
                validate_components,
            )

            selected_profile = profile.get("resources", profile.get("agent", {}).get("resources", "text"))
            skill_profile = selected_profile == SKILL_PROFILE
            trusted = validate_components(declarations or resource_components(selected_profile), selected_profile)
            evolution_paths = None if skill_profile else tuple(p for values in trusted.values() for p in values)
            if not skill_profile:
                no_access = list(dict.fromkeys([*no_access, "agent.yaml"]))
        else:
            trusted = rules({"prompt": list(evolution_paths)})
        if declarations is not None and rules(declarations) != trusted:
            raise ValueError("Harness components must match its trusted prompt-only declaration")
        declarations = trusted

    def scope(editable, readonly, fixed):
        if skill_profile or (backend and backend.endswith("-source")):
            fixed = list(dict.fromkeys([*no_access, *fixed]))
        if evolution_paths is not None:
            if (readonly and not skill_profile) or any(path not in evolution_paths for path in [*editable, *readonly]):
                raise ValueError("Harness permits only its trusted prompt paths and no Observable resources")
            fixed = list(dict.fromkeys([*no_access, *fixed]))
        return dict(editable=editable, readonly=readonly, no_access=fixed)

    def bind_resource_validator(bound):
        if explicit_bindings or profile["orchestrator"].get("use") == "evaluation":
            return bound
        from corsi.agents.registry import harness

        registered = harness(backend) if backend else None
        optimize = bound.get("optimize", {})
        if (
            registered is not None
            and registered.resource_validator
            and optimize.get("name") in ("ComponentOptimize", "BoundedPatchOptimize")
        ):
            optimize.setdefault("config", {})["resource_validator"] = registered.resource_validator
        return bound

    if policy is None:
        if skill_profile:
            return scope(
                [p for values in declarations.values() for p in values], [], list(no_access)
            ), bind_resource_validator(operators)
        if evolution_paths is not None:
            return scope(list(evolution_paths), [], list(no_access)), bind_resource_validator(operators)
        declarations = rules(declarations)
        from corsi.agents.components import component_for

        instruction = instruction_file or "prompts/system.md"
        declared = component_for(instruction, declarations) is not None
        if not declared and profile["loop"]["max_attempts"]:
            raise ValueError(f"Default Prompt is outside the declared resources: {instruction}")
        editable = [instruction] if declared else []
        return dict(editable=editable, readonly=declarations.get("skill", []), no_access=list(no_access)), operators
    declarations = rules(declarations)
    policy = normalize(policy, declarations)
    from corsi.run.native_methods import METHODS, harness_adaptations, is_liteagent_editor

    if policy["strategy"] in METHODS:
        paths = sorted({p for values in policy["modules"].values() for p in values})
        if policy["strategy"] == "skillopt":
            if not paths:
                paths = declarations["skill"]
        elif policy["strategy"] not in ("ahe", "dgm", "hyperagents", "meta_harness", "wallace"):
            if not isinstance(instruction_file, str) or not instruction_file:
                raise ValueError("Target must declare an instruction_file")
            validate_relative_path(instruction_file)
            from corsi.agents.components import component_for

            if "*" in instruction_file or component_for(instruction_file, declarations) != "prompt":
                raise ValueError("Target instruction_file must belong to the prompt component")
            if paths != [instruction_file]:
                raise ValueError("Instruction methods require only the Target instruction_file editable")
        if policy["strategy"] in ("ahe", "dgm", "hyperagents", "meta_harness", "wallace") and any(
            not ahe_path_allowed(profile, path) for path in paths
        ):
            raise ValueError("Executable/config resources require trusted_model_gateway")
        readonly = [p for name in policy["readonly_components"] for p in declarations[name]]
        fixed = ["components.yaml"]
        if backend == "jiuwenswarm-source" and policy["strategy"] in ("ahe", "dgm", "hyperagents", "meta_harness"):
            from corsi.agents.jiuwenswarm.source import (
                BEHAVIOR_LAYOUT,
                TREE_LAYOUT,
                source_paths,
                subtree_exclusions,
                subtree_layout,
            )
            from corsi.run.harness import source_layout_identity

            target = profile.get("target", profile.get("agent", {}).get("target", {}))
            identity = source_layout_identity(target)
            layout = identity.get("source_layout")
            subtree = subtree_layout(identity)
            if subtree is not None or layout == TREE_LAYOUT:
                fixed.extend(subtree["exclude"] if subtree is not None else subtree_exclusions())
                if subtree is not None:
                    available = ScopeGuard(ScopeSpec(declarations.get("code", ()), [], fixed))
                    writes = ScopeGuard(ScopeSpec(paths, [], fixed))
                    readonly = sorted(
                        set(readonly)
                        | {
                            path
                            for path in source_paths(identity)
                            if available.resolve(path) == "editable" and writes.resolve(path) != "editable"
                        }
                    )
            elif layout == BEHAVIOR_LAYOUT or isinstance(layout, dict):
                declared_sources = set(source_paths(identity)).intersection(declarations.get("code", ()))
                readonly = sorted(set(readonly) | declared_sources.difference(paths))
        compiled = scope(
            paths,
            readonly,
            fixed,
        )
        if method_operators is None:
            return compiled, operators
        method = policy["strategy"]
        defaults = deepcopy(method_operators)
        adapted = harness_adaptations(policy, instruction_file=instruction_file)
        standard = {
            "gepa": {"diagnose": "gepa_reflection", "optimize": "gepa_instruction"},
            "ace": {"diagnose": "ace_playbook_reflector", "optimize": "ace_playbook_updater"},
            "ahe": {
                "diagnose": "ahe_debugger",
                "optimize": "ahe_agentic_mutator",
                "filter": "ahe_manifest_filter",
            },
            "opro": {"diagnose": "opro_history", "optimize": "opro_text"},
            "skillopt": {"diagnose": "skillopt_reflection", "optimize": "skillopt_update"},
            "dgm": {"diagnose": "dgm_reflection", "optimize": "direct_llm_patch"},
            "hyperagents": {"diagnose": "hyperagents_meta_reflect", "optimize": "direct_llm_patch"},
            "meta_harness": {"diagnose": "meta_harness_diagnose", "optimize": "direct_llm_patch"},
            "wallace": {"diagnose": "wallace_digest", "optimize": "wallace_agent_proposer"},
        }[method]
        from corsi.agents.registry import harness
        from corsi.kernel.registry import RegistryError, builtin_registry
        from corsi.run.experiment import _merge, _validate_operator_binding

        for stage, original in defaults.items():
            _validate_operator_binding(stage, original)
        for stage, supplied in operators.items():
            _validate_operator_binding(stage, supplied, partial=True)

        registry = builtin_registry()

        def uses_standard(stage, binding):
            if method == "ahe" and stage == "optimize" and is_liteagent_editor(binding):
                return True
            if binding.get("use") == standard[stage]:
                return True
            if "module" not in binding:
                return False
            entry = registry.resolve(stage, standard[stage])
            return (binding.get("module"), binding.get("name")) == (
                entry.module,
                entry.implementation,
            )

        visible = ScopeGuard(ScopeSpec(compiled["editable"], compiled["readonly"], compiled["no_access"]))

        remaining = dict(operators)
        for stage, binding in adapted.items():
            original = defaults.get(stage, {})
            supplied = remaining.get(stage, {})
            selected = supplied if supplied.keys() & {"use", "module", "name"} else original
            if not uses_standard(stage, selected):
                continue
            if stage == "gate" and selected is supplied:
                continue
            remaining.pop(stage, None)
            same_editor = (
                method != "ahe" or stage != "optimize" or is_liteagent_editor(selected) == is_liteagent_editor(original)
            )
            inherited = original if uses_standard(stage, original) and same_editor else {}
            if stage in ("diagnose", "optimize"):
                if "use" in selected:
                    entry = registry.resolve(stage, selected["use"])
                    binding.update(module=entry.module, name=entry.implementation)
                else:
                    binding.update(module=selected["module"], name=selected["name"])
            source = inherited.get("config", {})
            override = supplied.get("config", {})
            declaration = supplied if "metering" in supplied else inherited
            if "metering" in declaration:
                binding["metering"] = declaration["metering"]
            native = binding["config"]
            # Portable Recipe resource defaults bind to the selected Harness.
            # Explicit placements must already agree with the registered resource.
            portable = {}
            if method in ("gepa", "ace") and stage in ("diagnose", "optimize"):
                portable = {
                    "components": {"instruction": ["prompts/system.md"]},
                    "optimization_object": {"kind": "instruction", "paths": ["prompts/system.md"]},
                }
            if method == "ahe" and stage == "filter":
                if instruction_file and visible.resolve(instruction_file) not in (
                    "editable",
                    "readonly",
                ):
                    native.get("required_entries", {}).pop(instruction_file, None)
            for key, default in portable.items():
                value = native.get(key)
                source_conflict = key in source and source[key] not in (default, value)
                if source_conflict or (key in override and override[key] != value):
                    raise ConfigurationError(
                        f"orchestrator.operators.{stage}.config.{key}",
                        "Conflicts with the selected Harness",
                    )
            options = {key: value for key, value in source.items() if key not in portable}
            override = {key: value for key, value in override.items() if key not in portable}
            binding["config"] = _merge(
                _merge(native, options), override, ("orchestrator", "operators", stage, "config")
            )
            if method == "ahe" and stage == "optimize" and not is_liteagent_editor(binding):
                for key in ("agent", "timeout"):
                    if key not in binding["config"]:
                        raise ConfigurationError(
                            f"orchestrator.operators.optimize.config.{key}",
                            "Required for AHE command editing",
                        )
            if stage == "optimize":
                registered = harness(backend or "liteagent")
                workspace = dict(
                    max_operations=policy["edit_budget"],
                    resource_validator=registered.resource_validator,
                )
                workspace_options = _merge(inherited.get("workspace", {}), supplied.get("workspace", {}))
                if (
                    workspace_options.get("resource_validator", registered.resource_validator)
                    != registered.resource_validator
                ):
                    raise ConfigurationError(
                        "orchestrator.operators.optimize.workspace.resource_validator",
                        "Conflicts with the selected Harness",
                    )
                binding["workspace"] = _merge(workspace, workspace_options)
            defaults[stage] = binding
            if stage == "filter" and isinstance(binding["config"].get("required_entries"), dict):
                required = binding["config"]["required_entries"]
                for path in required:
                    if visible.resolve(path) not in ("editable", "readonly"):
                        raise ConfigurationError(
                            "orchestrator.operators.filter.config.required_entries",
                            f"Path {path} is outside the selected Harness Scope",
                        )
                for path, required_value in native.get("required_entries", {}).items():
                    if required.get(path) != required_value:
                        raise ConfigurationError(
                            "orchestrator.operators.filter.config.required_entries",
                            f"Conflicts with the registered resource {path}",
                        )
        defaults = bind_resource_validator(defaults)

        def concrete(stage, binding):
            if "use" not in binding:
                return binding
            try:
                entry = registry.resolve(stage, binding["use"])
            except RegistryError as exc:
                raise ConfigurationError(f"orchestrator.operators.{stage}.use", str(exc)) from None
            return dict(
                {key: value for key, value in binding.items() if key != "use"},
                module=entry.module,
                name=entry.implementation,
            )

        for stage in ("diagnose", "optimize"):
            original = defaults.get(stage, {})
            supplied = remaining.pop(stage, {})
            if not original and not supplied:
                continue
            original, supplied = concrete(stage, original), concrete(stage, supplied)
            has_selector = supplied.keys() & {"module", "name"}
            same_implementation = all(original.get(key) == supplied.get(key) for key in ("module", "name"))
            defaults[stage] = supplied if has_selector and not same_implementation else _merge(original, supplied)
        return compiled, _merge(defaults, remaining, ("orchestrator", "operators"))
    readonly_paths = [path for name in policy["readonly_components"] for path in declarations[name]]
    paths = [path for name in policy["editable_components"] for path in declarations[name]]
    if policy.get("modules"):
        paths = sorted({path for values in policy["modules"].values() for path in values})
    expanded = any(not path.startswith(("prompts/", "skills/")) for path in paths)
    if expanded:
        if not profile.get("target", profile.get("agent", {}).get("target", {})).get("trusted_model_gateway"):
            raise ValueError("Executable/config resources require trusted_model_gateway")
    compiled = scope(paths, readonly_paths, ["components.yaml"])
    if explicit_bindings:
        return compiled, operators
    operators.update(bindings(policy, declarations))
    visible = ScopeGuard(ScopeSpec(compiled["editable"], compiled["readonly"], compiled["no_access"]))
    filter_binding = operators.get("filter", {})
    is_resource_guard = filter_binding.get("use") == "resource_guard" or (
        filter_binding.get("module"),
        filter_binding.get("name"),
    ) == ("library.common.operators.filter.resource_guard", "ResourceGuard")
    if is_resource_guard:
        config = filter_binding.setdefault("config", {})
        required = dict(config.get("required_entries", {}))
        prompt = instruction_file or "prompts/system.md"
        if visible.resolve(prompt) in ("editable", "readonly"):
            required[prompt] = True
        else:
            required.pop(prompt, None)
        if visible.resolve("skills/main/SKILL.md") not in ("editable", "readonly"):
            required.pop("skills/main/SKILL.md", None)
        elif not skill_profile and declarations.get("skill") == ["skills/**"]:
            required["skills/main/SKILL.md"] = True
        config["required_entries"] = required
    if expanded and not skill_profile:
        if not is_resource_guard:
            raise ValueError("Executable resource evolution requires ResourceGuard composition")
        if filter_binding.get("use") == "resource_guard":
            operators["filter"] = dict(
                {key: value for key, value in filter_binding.items() if key != "use"},
                module="library.common.operators.filter.resource_guard",
                name="ResourceGuard",
            )
    return compiled, bind_resource_validator(operators)
