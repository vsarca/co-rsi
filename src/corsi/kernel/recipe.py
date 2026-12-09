# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Detached Recipe loading; no run resources or model clients are created here."""

import copy
import importlib
import inspect
import shutil
import tempfile
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path

import yaml

from corsi.contracts.models import ScopeSpec
from corsi.kernel.execution.supervisor import ExecutionUncertain, ProcessExecutor, decode
from corsi.substrate.configuration import (
    ConfigurationError,
    fields,
    integer,
    json_copy,
    number,
    stage_overrides,
    text,
)
from corsi.substrate.storage.scope_guard import ScopeGuard, _compile
from corsi.substrate.yaml_config import load_configuration

from .registry import OperatorRegistry, RegistryError, builtin_registry

METHODS = dict(
    select="select",
    rollout="plan_rollout",
    diagnose="diagnose",
    optimize="optimize",
    filter="check",
    gate="decide",
    target="execute",
    benchmark="grade",
    client="invoke",
    trainer="train",
    experience="summarize",
    pairwise="compare",
)


class RecipeError(ValueError):
    def __init__(self, errors):
        self.errors = copy.deepcopy(errors)
        super().__init__("; ".join(f"{e['path']}: {e['reason']}" for e in errors))


class ResolvedRecipe:
    def __init__(self, config, implementations, *, base_dir=None, input_resources=None):
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else None
        self._config = json_copy(config)
        self._implementations = json_copy(implementations)
        self._input_resources = json_copy(input_resources)

    @property
    def config(self):
        return copy.deepcopy(self._config)

    @property
    def implementations(self):
        return copy.deepcopy(self._implementations)

    @property
    def execution_config(self):
        config = self.config
        requirements = self._implementations.get("target.adapter", {}).get("broker_requirements")
        if requirements is not None:
            config["target"]["broker_requirements"] = copy.deepcopy(requirements)
        return config

    @property
    def input_resources(self):
        return copy.deepcopy(self._input_resources)


def _no_secrets(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            location = f"{path}.{key}".strip(".")
            if str(key).lower() in {
                "api_key",
                "password",
                "authorization",
                "access_token",
                "secret",
            }:
                raise ConfigurationError(location, "Use a credential environment reference")
            _no_secrets(child, location)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _no_secrets(child, f"{path}[{i}]")


def load_recipe(
    path: str | Path,
    *,
    validation_timeout: float = 20,
    registry: OperatorRegistry | None = None,
    components: bool = True,
    cancelled=lambda: False,
) -> ResolvedRecipe:
    path = Path(path).resolve()
    try:
        data = load_configuration(path.read_bytes())
    except (yaml.YAMLError, ConfigurationError, RecursionError) as exc:
        reason = getattr(exc, "problem", None) or "Invalid YAML mapping"
        raise RecipeError([dict(path="recipe", reason=reason)]) from None
    try:
        return normalize_recipe(
            data,
            base_dir=path.parent,
            validation_timeout=validation_timeout,
            registry=registry,
            components=components,
            cancelled=cancelled,
        )
    except RecursionError:
        raise RecipeError([dict(path="recipe", reason="Recursive YAML aliases are unsupported")]) from None


def _resource(value, base, path):
    return str((base / text(value, path)).resolve())


def _patterns(value, path):
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        raise ConfigurationError(path, "Expected a list of path patterns")
    for pattern in value:
        try:
            _compile(pattern)
        except ValueError:
            raise ConfigurationError(path, "Unsupported path pattern") from None
    return sorted(set(value))


def _reference_fields(value, required=()):
    result = fields(value, {"config": {}, "metering": None}, required)
    if "metering" in value and result["metering"] not in ("gateway", "external", "none"):
        raise ConfigurationError("metering", "Expected gateway, external or none")
    if result["metering"] is None:
        result.pop("metering")
    if not isinstance(result["config"], dict):
        raise ConfigurationError("config", "Expected a mapping")
    return result


def _reference(value):
    result = _reference_fields(value, ("module", "name"))
    for key in ("module", "name"):
        text(result[key], key)
        if not all(part.isidentifier() for part in result[key].split(".")):
            raise ConfigurationError(key, "Expected a dotted Python identifier")
    return result


def validate_operator_binding(value, *, partial=False, stage=None):
    """Validate the binding envelope before resolving a registry alias."""
    workspace = None
    if isinstance(value, dict) and "workspace" in value:
        if stage != "optimize":
            raise ConfigurationError("workspace", "Only Optimize accepts a workspace policy")
        value = dict(value)
        workspace = value.pop("workspace")
        try:
            workspace = fields(workspace, dict(max_operations=None, resource_validator=None))
            if workspace["max_operations"] is not None:
                integer(workspace["max_operations"], "max_operations", 1)
            if workspace["resource_validator"] is not None:
                from corsi.agents.registry import normalize_resource_validator

                try:
                    normalize_resource_validator(workspace["resource_validator"])
                except ValueError as exc:
                    raise ConfigurationError("resource_validator", str(exc)) from None
        except ConfigurationError as exc:
            raise ConfigurationError(".".join(filter(None, ("workspace", exc.path))), exc.reason) from None
    if isinstance(value, dict) and "use" in value:
        if "module" in value or "name" in value:
            raise ConfigurationError("use", "Use either use or module/name, not both")
        result = _reference_fields(value, ("use",))
        text(result["use"], "use")
    elif partial and isinstance(value, dict) and not value.keys() & {"module", "name"}:
        result = _reference_fields(value)
    else:
        result = _reference(value)
    if workspace is not None:
        result["workspace"] = workspace
    return result


def _operator_reference(value, stage, registry):
    result = validate_operator_binding(value, stage=stage)
    if "use" in result:
        try:
            entry = registry.resolve(stage, result.pop("use"))
        except RegistryError as exc:
            raise ConfigurationError("use", str(exc)) from None
        result.update(module=entry.module, name=entry.implementation)
    return result


class ComponentCheck:
    """Import and validate a selected implementation inside the supervised worker."""

    @staticmethod
    def check(reference, kind, base_dir):
        try:
            module = importlib.import_module(reference["module"])
            cls = module
            for part in reference["name"].split("."):
                cls = getattr(cls, part)
            method = METHODS[kind]
            if kind != "benchmark" and not callable(getattr(cls, method, None)):
                raise ConfigurationError("", "Missing required method")
            arity = dict(
                select=3,
                rollout=4,
                diagnose=3,
                optimize=3,
                filter=5,
                gate=3,
                target=2,
                benchmark=2,
                client=0,
                trainer=0,
                experience=2,
                pairwise=2,
            )[kind]
            keywords = {"timeout": 1} if kind in ("target", "benchmark") else {}
            if kind == "client":
                keywords = {"messages": []}
            if kind == "trainer":
                keywords = dict(parent_ref=None, records=[], recipe_config=None, output_model_id="")
            if kind == "pairwise":
                keywords = {"context": {}}
            if kind != "benchmark":
                inspect.signature(getattr(cls, method)).bind(None, *([None] * arity), **keywords)
            resolve_config = cls.resolve_config if kind == "benchmark" else cls.normalize_config
            options = reference["config"]
            session = None
            if kind in ("select", "rollout", "diagnose", "optimize", "filter", "gate") and "session" in options:
                from corsi.adapters.workers.continuous_session.turn import session_options

                session = session_options(options)
                if session:
                    scope = getattr(cls, "session_scope", None)
                    if not callable(scope):
                        raise ConfigurationError(
                            "config.session.enabled", "Operator must implement session_scope(ctx)"
                        )
                    inspect.signature(scope).bind(None, None)
                else:
                    options = {key: value for key, value in options.items() if key != "session"}
            config = resolve_config(options, base_dir=Path(base_dir))
            if session and not session_options(config):
                raise ConfigurationError("config.session.enabled", "Operator dropped the enabled session")
            config = json_copy(config)
            _no_secrets(config)
            if kind in ("target", "pairwise", "trainer"):
                inspect.signature(cls.from_runtime).bind(config, {})
            elif kind != "benchmark":
                inspect.signature(cls).bind(**config)
            if kind == "benchmark":
                inspect.signature(cls.prepare).bind(config, None)
                inspect.signature(cls.create).bind({}, None)
                inspect.signature(cls.grade).bind(None, None, None, timeout=1)
                no_model = getattr(cls, "no_model", False)
                if no_model is not True and no_model is not False:
                    raise ConfigurationError("", "Benchmark no_model must be a boolean")
            capabilities = getattr(cls, "required_capabilities", ())
            if not isinstance(capabilities, (tuple, list)) or any(not isinstance(v, str) for v in capabilities):
                raise ConfigurationError("", "Invalid required_capabilities declaration")
            metering = reference.get("metering", getattr(cls, "metering", "none"))
            if metering not in ("gateway", "external", "none"):
                raise ConfigurationError("metering", "Invalid metering declaration")
            info = dict(
                metering=metering,
                retry_safe=getattr(cls, "retry_safe", False),
                required_capabilities=sorted(set(capabilities)),
            )
            if kind == "target" and hasattr(cls, "broker_requirements"):
                from corsi.substrate.sandbox.options import normalize_target_requirements

                declaration = cls.broker_requirements(copy.deepcopy(config))
                try:
                    declared = normalize_target_requirements(declaration)
                except ValueError as exc:
                    raise ConfigurationError("broker_requirements", str(exc)) from None
                if declared is not None:
                    _no_secrets(declared)
                    info["broker_requirements"] = declared
            if kind == "diagnose":
                formats = getattr(cls, "provided_plan_formats", ())
                if not isinstance(formats, (tuple, list)) or any(
                    not isinstance(value, str) or not value.strip() for value in formats
                ):
                    raise ConfigurationError("", "Invalid provided_plan_formats declaration")
                if formats:
                    info["provided_plan_formats"] = sorted(set(formats))
            if kind == "optimize":
                required = getattr(cls, "required_plan_format", None)
                if required is not None:
                    if not isinstance(required, str) or not required.strip():
                        raise ConfigurationError("", "Invalid required_plan_format declaration")
                    info["required_plan_format"] = required
                info["uses_worker_edit"] = bool(
                    "worker_edit" in info["required_capabilities"] or getattr(cls, "supports_worker_edit", False)
                )
            operations = getattr(cls, "worker_operations", ())
            operation_resolver = getattr(cls, "configured_operations", None)
            if kind == "client" and isinstance(config, dict) and config.get("source") == "candidate_snapshot":
                info["worker_source"] = "candidate_snapshot"
            if kind == "client" and operation_resolver is not None:
                operations = operation_resolver(config)
                info["worker_backend"] = config["backend"]
            backend = getattr(cls, "required_worker_backend", None)
            if kind == "optimize" and backend is not None:
                info["required_worker_backend"] = backend
            retry = getattr(cls, "configured_retry_safe", None)
            if retry is not None:
                info["retry_safe"] = retry(config)
            if kind == "client" and operations:
                info["worker_operations"] = sorted(set(operations))
            if not isinstance(info["retry_safe"], bool):
                raise ConfigurationError("", "retry_safe must be boolean")
            timeout_field = {"target": "execution_timeout", "benchmark": "grading_timeout"}.get(kind)
            if timeout_field:
                if kind == "benchmark":
                    from corsi.contracts.benchmark import DEFAULT_GRADING_TIMEOUT

                    timeout = getattr(cls, timeout_field, DEFAULT_GRADING_TIMEOUT)
                else:
                    timeout = getattr(cls, timeout_field)
                info[timeout_field] = number(timeout, timeout_field)
            from corsi.substrate.input_resources import declarations

            resources = declarations(cls, config)
            return dict(config=config, implementation=info, input_resources=resources)
        except ConfigurationError as exc:
            return dict(error=dict(path=exc.path, reason=exc.reason))
        except Exception as exc:
            # Arbitrary constructor/import exceptions can contain configuration values.
            return dict(error=dict(path="", reason=f"Component check failed ({type(exc).__name__})"))


def _normalize_observability(config):
    # Keep default fields out of the normalized Recipe to preserve frozen identity.
    defaults = dict(
        batch_size=32,
        flush_interval=0.25,
        log_level="INFO",
        queue_bytes=1048576,
        segment_bytes=4194304,
        retained_segments=16,
    )
    value = fields(config.pop("observability"), defaults)
    for key in ("batch_size", "queue_bytes", "segment_bytes", "retained_segments"):
        integer(value[key], key, 1)
    if value["log_level"] not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        raise ConfigurationError("log_level", "Invalid logging level")
    number(value["flush_interval"], "flush_interval")
    if value["flush_interval"] > 60:
        raise ConfigurationError("flush_interval", "Maximum is 60 seconds")
    if value != defaults:
        config["observability"] = value


def _normalize_components(
    mapping: Mapping,
    *,
    base_dir: str | Path,
    validation_timeout: float = 20,
    registry: OperatorRegistry | None = None,
    components: bool = True,
    cancelled=lambda: False,
    required_operators,
    operator_kinds=None,
) -> ResolvedRecipe:
    if registry is None:
        registry = builtin_registry()
    errors, implementations, resources = [], {}, {}

    def checked(path, action):
        try:
            return action()
        except ConfigurationError as exc:
            errors.append(dict(path=".".join(filter(None, (path, exc.path))), reason=exc.reason))
        except (TypeError, ValueError, RecursionError):
            errors.append(dict(path=path, reason="Invalid configuration"))
        return None

    def structure():
        _no_secrets(mapping)
        value = json_copy(dict(mapping) if isinstance(mapping, Mapping) else mapping)
        return fields(
            value,
            {"worker": None, "trainer": None, "loop": {}, "experience": None, "observability": {}},
            ("schema_version", "name", "target", "scope", "operators", "evaluation"),
        )

    config = checked("", structure)
    if config is None:
        raise RecipeError(errors)
    checked("observability", lambda: _normalize_observability(config))
    checked("schema_version", lambda: integer(config["schema_version"], "", 1))
    if config["schema_version"] != 1:
        errors.append(dict(path="schema_version", reason="Unsupported schema version"))
    checked("name", lambda: text(config["name"], ""))
    checked("validation_timeout", lambda: number(validation_timeout, ""))
    base = Path(base_dir).resolve()

    def target_fields():
        t = fields(config["target"], {"exclude": [], "context": None}, ("source", "include", "adapter"))
        t["source"] = _resource(t["source"], base, "source")
        if t["context"] is None:
            t.pop("context")
        else:
            t["context"] = _resource(t["context"], base, "context")
        for k in ("include", "exclude"):
            t[k] = _patterns(t[k], k)
        if not t["include"]:
            raise ConfigurationError("include", "At least one managed file pattern is required")
        return t

    target = checked("target", target_fields)

    def scope_fields():
        s = fields(config["scope"], dict(editable=[], readonly=[], no_access=[]))
        s = {k: _patterns(v, k) for k, v in s.items()}
        ScopeGuard(ScopeSpec(s["editable"], s["readonly"], s["no_access"]))
        return s

    scope = checked("scope", scope_fields)

    def loop_fields():
        loop = fields(
            config["loop"],
            dict(
                max_attempts=1,
                candidate_train=False,
                run_seed=0,
                stage_timeout=60,
                stage_overrides={},
                max_retries=2,
                concurrency={},
                total_timeout=None,
                budget={},
            ),
        )
        if not isinstance(loop["candidate_train"], bool):
            raise ConfigurationError("candidate_train", "Expected a boolean")
        if not loop["candidate_train"]:
            loop.pop("candidate_train")
        for k in ("max_attempts", "max_retries"):
            integer(loop[k], k, 0)
        from corsi.substrate.configuration import concurrency_options

        concurrency = concurrency_options(loop.pop("concurrency"))
        if concurrency != dict(max_operator_calls=1, max_active_workers=1):
            loop["concurrency"] = concurrency
        integer(loop["run_seed"], "run_seed")
        number(loop["stage_timeout"], "stage_timeout")
        overrides = stage_overrides(loop.pop("stage_overrides"), loop["stage_timeout"])
        if overrides:
            loop["stage_overrides"] = overrides
        if loop["total_timeout"] is not None:
            number(loop["total_timeout"], "total_timeout")
        b = fields(
            loop["budget"],
            dict(
                token_limit=None,
                cost_limit=None,
                gpu_hours_limit=None,
                currency="USD",
                cost_basis="estimate",
                price_file=None,
            ),
        )
        if b["token_limit"] is not None:
            integer(b["token_limit"], "budget.token_limit", 0)
        if b["gpu_hours_limit"] is not None:
            number(b["gpu_hours_limit"], "budget.gpu_hours_limit", inclusive=True)
            b["gpu_hours_limit"] = float(b["gpu_hours_limit"])
        else:
            b.pop("gpu_hours_limit", None)
        if b["cost_limit"] is not None:
            try:
                cost = Decimal(str(b["cost_limit"]))
                if not cost.is_finite() or cost < 0:
                    raise InvalidOperation
                b["cost_limit"] = str(cost.normalize())
            except InvalidOperation:
                raise ConfigurationError("budget.cost_limit", "Expected a nonnegative decimal") from None
        if b["cost_basis"] not in ("estimate", "provider"):
            raise ConfigurationError("budget.cost_basis", "Unknown cost basis")
        currency = b["currency"]
        if not isinstance(currency, str) or len(currency) != 3:
            raise ConfigurationError("budget.currency", "Expected a three-letter currency")
        if not currency.isascii() or not currency.isalpha() or not currency.isupper():
            raise ConfigurationError("budget.currency", "Expected a three-letter currency")
        if b["price_file"] is not None:
            b["price_file"] = _resource(b["price_file"], base, "budget.price_file")
        loop["budget"] = b
        return loop

    loop = checked("loop", loop_fields)

    def evaluation_fields():
        e = fields(
            config["evaluation"],
            dict(
                repetitions=1,
                execution_timeout=None,
                grading_timeout=None,
                total_timeout=None,
                recovery={},
                primary_metric=None,
                pairwise=None,
            ),
            ("benchmark",),
        )
        if e["pairwise"] is None:
            e.pop("pairwise")  # optional port; absent keeps existing recipes byte-identical
        if e["primary_metric"] is not None:
            text(e["primary_metric"], "primary_metric")
        integer(e["repetitions"], "repetitions", 1)
        for k in ("execution_timeout", "grading_timeout", "total_timeout"):
            if e[k] is not None:
                number(e[k], k)
        r = fields(e["recovery"], dict(max_retries=2, initial_delay=1, max_delay=30))
        integer(r["max_retries"], "recovery.max_retries", 0)
        for k in ("initial_delay", "max_delay"):
            number(r[k], "recovery." + k, inclusive=True)
        if r["max_delay"] < r["initial_delay"]:
            raise ConfigurationError("recovery.max_delay", "Must be at least initial_delay")
        e["recovery"] = r
        return e

    evaluation = checked("evaluation", evaluation_fields)
    operators = checked("operators", lambda: fields(config["operators"], {}, required_operators))

    def worker_fields(value=None, *, named=True):
        if value is None:
            value = config["worker"]
        if value is None:
            return None
        w = fields(
            value,
            {"normalization": {}, **({"models": None} if named else {})},
            ("client", "provider", "model_name"),
        )
        # Absent unless declared: a Recipe without named models keeps its original identity.
        declared = w.pop("models", None)
        if declared is not None:
            if not isinstance(declared, dict) or not declared:
                raise ConfigurationError("models", "Expected a nonempty mapping of named models")
            for name in declared:
                if (
                    not isinstance(name, str)
                    or not name
                    or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name)
                ):
                    raise ConfigurationError("models", "Model names use lowercase letters, digits, - and _")
            w["models"] = {name: worker_fields(declared[name], named=False) for name in sorted(declared)}
        for k in ("provider", "model_name"):
            text(w[k], k)
        w["normalization"] = fields(
            w["normalization"],
            dict(
                input_includes_cache=True,
                output_includes_reasoning=True,
                absent_cache_is_zero=False,
            ),
        )
        for k, v in w["normalization"].items():
            if not isinstance(v, bool):
                raise ConfigurationError("normalization." + k, "Expected boolean")
        return w

    worker = checked("worker", worker_fields)
    trainer = checked(
        "trainer",
        lambda: None if config["trainer"] is None else _reference(config["trainer"]),
    )
    if trainer is not None:
        config["trainer"] = trainer

    def experience_fields():
        if config["experience"] is None:
            return None
        e = fields(config["experience"], {"timeout": 60, "model": None}, ("operator",))
        number(e["timeout"], "timeout")
        if e["model"] is not None:
            e["model"] = worker_fields(e["model"], named=False)
        return e

    experience = checked("experience", experience_fields)
    references = []
    if target:
        references.append(("target.adapter", target, "adapter", "target"))
    if evaluation:
        references.append(("evaluation.benchmark", evaluation, "benchmark", "benchmark"))
        if "pairwise" in evaluation:
            references.append(("evaluation.pairwise", evaluation, "pairwise", "pairwise"))
    if worker:
        references.append(("worker.client", worker, "client", "client"))
        for name, model in (worker.get("models") or {}).items():
            references.append((f"worker.models.{name}.client", model, "client", "client"))
    if trainer:
        references.append(("trainer", config, "trainer", "trainer"))
    if operators:
        references.extend((f"operators.{k}", operators, k, (operator_kinds or {}).get(k, k)) for k in operators)
    if experience:
        references.append(("experience.operator", experience, "operator", "experience"))
        if experience["model"]:
            references.append(("experience.model.client", experience["model"], "client", "client"))

    def benchmark_reference(value, resolve):
        try:
            return _reference(resolve(value))
        except ValueError as exc:
            raise ConfigurationError("", str(exc)) from exc

    for path, parent, key, _kind in references:
        if parent is operators or (parent is experience and key == "operator"):
            parent[key] = checked(path, lambda p=parent, k=key, kind=_kind: _operator_reference(p[k], kind, registry))
        elif _kind == "benchmark":
            from corsi.adapters.benchmarks.binding import resolve_reference

            parent[key] = checked(
                path, lambda p=parent, k=key, resolve=resolve_reference: benchmark_reference(p[k], resolve)
            )
        else:
            parent[key] = checked(path, lambda p=parent, k=key: _reference(p[k]))
    if errors:
        raise RecipeError(errors)
    from corsi.run.harness import bind_target_scoped_filter

    bind_target_scoped_filter(target, operators)
    if not components:
        config.update(
            target=target,
            scope=scope,
            loop=loop,
            evaluation=evaluation,
            operators=operators,
            worker=worker,
        )
        if trainer is None:
            config.pop("trainer", None)
        else:
            config["trainer"] = trainer
        if experience is None:
            config.pop("experience", None)
        else:
            config["experience"] = experience
        return ResolvedRecipe(config, {}, base_dir=base)
    from corsi.kernel.execution.preflight import scope_self_check

    scope_self_check(cancelled=cancelled)
    temporary = Path(tempfile.mkdtemp(prefix="corsi-config-"))
    executor = ProcessExecutor(temporary)
    try:
        for path, parent, key, kind in references:
            result = executor.execute(
                path,
                dict(module=__name__, name="ComponentCheck"),
                "check",
                [parent[key], kind, str(base)],
                timeout=validation_timeout,
                cancelled=cancelled,
            )
            if cancelled():
                raise InterruptedError("Component validation cancelled; execution stopped")
            if result["status"] != "completed":
                errors.append(dict(path=path, reason="Component check failed or timed out"))
                continue
            value = decode(result["value"])
            if "error" in value:
                error = value["error"]
                errors.append(
                    dict(
                        path=".".join(filter(None, (path, "config", error["path"]))),
                        reason=error["reason"],
                    )
                )
                continue
            parent[key]["config"] = value["config"]
            parent[key]["metering"] = value["implementation"]["metering"]
            implementations[path] = value["implementation"]
            resources[path] = value["input_resources"]
            required = set(value["implementation"]["required_capabilities"])
            supported = {"model"} if kind in ("optimize", "diagnose", "filter") and worker is not None else set()
            if kind == "filter":
                supported.add("probe")
            if kind == "optimize" and trainer is not None:
                supported.add("trainer")
            if kind in ("optimize", "diagnose") and trainer is not None:
                supported.add("model_catalog")
            if kind == "optimize" and "edit" in implementations.get("worker.client", {}).get("worker_operations", ()):
                supported.add("worker_edit")
            if kind == "experience" and experience and experience["model"]:
                supported.add("model")
            unused_optimize_model = (
                kind == "optimize" and required == {"model"} and worker is None and loop["max_attempts"] == 0
            )
            required_backend = value["implementation"].get("required_worker_backend")
            if (
                required_backend is not None
                and implementations.get("worker.client", {}).get("worker_backend") != required_backend
            ):
                errors.append(dict(path=path, reason=f"Requires a {required_backend} Worker"))
            if required - supported and not unused_optimize_model:
                errors.append(dict(path=path, reason="Required capabilities are unavailable"))
    finally:
        try:
            executor.reconcile()
        except ExecutionUncertain:
            raise ExecutionUncertain(f"Component check termination is uncertain; evidence: {temporary}") from None
        else:
            shutil.rmtree(temporary)
    if not errors:
        required = implementations.get("operators.optimize", {}).get("required_plan_format")
        provided = implementations.get("operators.diagnose", {}).get("provided_plan_formats", ())
        if required is not None and required not in provided:
            errors.append(
                dict(
                    path="operators.optimize",
                    reason=(f"The selected Diagnose operator must provide plan format {required!r} for Optimize"),
                )
            )
        if (
            "operators.optimize" in implementations
            and implementations.get("worker.client", {}).get("worker_source") == "candidate_snapshot"
            and not implementations["operators.optimize"].get("uses_worker_edit", False)
        ):
            errors.append(
                dict(
                    path="operators.optimize",
                    reason=(
                        "Candidate snapshot Worker requires an Optimize operator that uses native Worker edit "
                        "(for example native_agent)"
                    ),
                )
            )
    if errors:
        raise RecipeError(errors)

    def check_model_name(model, path):
        # AgentCoreClient calls client.config.model, so metering must name the same model.
        if (model["client"]["module"], model["client"]["name"]) == (
            "corsi.substrate.metering.model_client",
            "AgentCoreClient",
        ) and model["model_name"] != model["client"]["config"]["model"]:
            raise RecipeError([dict(path=path, reason="Must match client.config.model")])

    if worker:
        check_model_name(worker, "worker.model_name")
        for name, model in (worker.get("models") or {}).items():
            check_model_name(model, f"worker.models.{name}.model_name")
    if experience and experience["model"]:
        check_model_name(experience["model"], "experience.model.model_name")
    for key, path in (
        ("execution_timeout", "target.adapter"),
        ("grading_timeout", "evaluation.benchmark"),
    ):
        if evaluation[key] is None:
            evaluation[key] = implementations[path][key]
    config.update(
        target=target,
        scope=scope,
        loop=loop,
        evaluation=evaluation,
        operators=operators,
        worker=worker,
    )
    if trainer is None:
        config.pop("trainer", None)
    if experience is None:
        config.pop("experience", None)
    else:
        config["experience"] = experience
    return ResolvedRecipe(config, implementations, base_dir=base, input_resources=resources)


def normalize_recipe(
    mapping, *, base_dir, validation_timeout=20, registry=None, components=True, cancelled=lambda: False, frozen=False
):
    from corsi.orchestration.recipe import normalize_recipe as normalize_builtin_recipe

    return normalize_builtin_recipe(
        mapping,
        base_dir=base_dir,
        validation_timeout=validation_timeout,
        registry=registry,
        components=components,
        cancelled=cancelled,
        normalize_components=_normalize_components,
        frozen=frozen,
    )


def normalize_worker_binding(worker, *, recipe, base_dir):
    """Check one Worker independently of other roles' backend requirements."""
    envelope = {}
    for key in ("schema_version", "name", "target", "scope", "evaluation", "loop"):
        envelope[key] = copy.deepcopy(recipe[key])
    envelope.update(worker=worker, operators={})
    resolved = _normalize_components(envelope, base_dir=base_dir, required_operators=())
    return resolved.config["worker"], resolved.implementations.get("worker.client", {})
