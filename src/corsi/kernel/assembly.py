# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Recipe-driven initialization and recovery under one run owner."""

import copy
import hashlib
import importlib
import json
import os
import time
import uuid
from pathlib import Path

from corsi.contracts.benchmark import Task, execution_spec, validate_execution_input, validate_metrics
from corsi.contracts.models import FileAccess, ScopeSpec
from corsi.kernel.component_identity import recipe_identity
from corsi.kernel.execution.supervisor import ExecutionFailed, ProcessExecutor, decode
from corsi.kernel.state.journal import Journal

# Re-export the established assembly API.
from corsi.run.run_format import create_run as create_run
from corsi.run.run_format import open_preflighted_run as open_preflighted_run
from corsi.run.run_format import resume_run as resume_run
from corsi.substrate.configuration import json_copy
from corsi.substrate.evaluation.evaluator import Recovery
from corsi.substrate.metering.llm_meter import UsageMeter, UsageRecorder
from corsi.substrate.metering.pricing import PriceCatalog
from corsi.substrate.preparation import PreparationContext
from corsi.substrate.storage._archive_storage import (
    artifact_digest,
    durable_publish,
    encode_json,
    read_regular,
)
from corsi.substrate.storage.archive import Archive
from corsi.substrate.storage.scope_guard import ScopeGuard, _compile
from corsi.substrate.storage.snapshot_store import (
    FileRules,
    SnapshotError,
    SnapshotStore,
    build_snapshot,
)
from corsi.substrate.storage.workspace_manager import read_regular_file
from corsi.substrate.telemetry.runtime_logging import emit, run_log_scope

from .recipe import normalize_recipe
from .runtime import Kernel, archive_workspace_artifacts


class RunConflict(ValueError):
    """The requested inputs do not describe the saved run."""


class RunBusy(RuntimeError):
    """Another scheduler owns this run."""


def _is_bool(value):
    return value is True or value is False


def _rules(target):
    include = tuple(_compile(p) for p in target["include"])
    exclude = tuple(_compile(p) for p in target["exclude"])
    return FileRules(
        lambda p: any(rule.fullmatch(p) for rule in include),
        "recipe.target",
        lambda p: any(rule.fullmatch(p) for rule in exclude),
    )


def _source_files(source, rules, *, prefix=""):
    contents = {}
    for directory, directories, names in os.walk(source, followlinks=False):
        relative = Path(directory).relative_to(source)
        directories[:] = [
            name for name in directories if not rules.excludes(prefix + (relative / name).as_posix(), directory=True)
        ]
        for name in [*names, *(d for d in directories if (Path(directory) / d).is_symlink())]:
            local = (relative / name).as_posix()
            path = prefix + local
            if rules.managed(path) and not rules.excludes(path):
                contents[path] = read_regular_file(source, local, error_cls=SnapshotError)
    return contents


def _source_snapshot(target, scope=None):
    source, rules = Path(target["source"]), _rules(target)
    if not source.is_dir():
        raise RunConflict("Missing target.source directory")
    contents = _source_files(source, rules)
    if "context" in target:
        context = Path(target["context"])
        if not context.is_dir():
            raise RunConflict("Missing target.context directory")
        files = _source_files(context, rules, prefix="context/")
        shared_paths = contents.keys() & files.keys()
        all_paths = contents.keys() | files.keys()
        if shared_paths or any(parent.as_posix() in all_paths for path in all_paths for parent in Path(path).parents):
            raise RunConflict("target.source overlaps the reserved context namespace")
        if not files:
            raise RunConflict("target.include selects no context files")
        guard = ScopeGuard(ScopeSpec(scope["editable"], scope["readonly"], scope["no_access"]))
        if any(guard.resolve(path) != FileAccess.READONLY for path in all_paths if path.startswith("context/")):
            raise RunConflict("Every captured target.context file requires readonly Scope")
        contents.update(files)
    if not contents:
        raise RunConflict("target.include selects no initial files")
    return build_snapshot(contents)


class PreparationCall:
    @staticmethod
    def capture(directory, target, expected_root, scope=None):
        snapshot = _source_snapshot(target, scope)
        if snapshot.snapshot_id != expected_root:
            raise RunConflict("Initial managed assets changed before capture completed")
        store = SnapshotStore(Path(directory), _rules(target))
        store.save(snapshot)
        return dict(root_id=snapshot.snapshot_id)

    @staticmethod
    def prepare(reference, context):
        cls = importlib.import_module(reference["module"])
        for part in reference["name"].split("."):
            cls = getattr(cls, part)
        prepared = json_copy(cls.prepare(reference["config"], PreparationContext(**context)))
        if isinstance(prepared, dict) and isinstance(prepared.get("conditions"), dict):
            mode = reference["metering"]
            prepared["conditions"]["grading_metering"] = dict(
                mode=mode,
                no_model=mode == "none" and getattr(cls, "no_model", False),
            )
        return prepared


def _check_artifacts(directory, references):
    if not isinstance(references, list):
        raise RunConflict("Expected an artifact list")
    indexed = {}
    for ref in references:
        if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
            raise RunConflict("Invalid prepared artifact reference")
        if artifact_digest(directory, ref["path"]) != ref["sha256"]:
            raise RunConflict("Prepared artifact digest changed")
        if ref["path"] in indexed and indexed[ref["path"]] != ref:
            raise RunConflict("Conflicting prepared artifact references")
        indexed[ref["path"]] = ref
    return indexed


def _validate_prepared(value, directory, config):
    expected = {"schema_version", "tasks", "public_artifacts", "private_artifacts", "conditions"}
    invalid_schema = "Invalid prepared benchmark schema"
    if not isinstance(value, dict) or set(value) != expected:
        raise RunConflict(invalid_schema)
    if type(value["schema_version"]) is not int or value["schema_version"] != 2:
        raise RunConflict(invalid_schema)
    public = _check_artifacts(directory, value["public_artifacts"])
    private = _check_artifacts(directory, value["private_artifacts"])
    if public.keys() & private.keys():
        raise RunConflict("Prepared resources cannot be both public and private")

    def check_references(obj, allowed):
        if isinstance(obj, dict):
            if set(obj) == {"path", "sha256"} and allowed.get(obj["path"]) != obj:
                raise RunConflict("Benchmark refers to an undeclared resource")
            for item in obj.values():
                check_references(item, allowed)
        elif isinstance(obj, list):
            for item in obj:
                check_references(item, allowed)

    tasks, ids = [], set()
    for raw in value["tasks"]:
        task = Task(**raw)
        if not task.task_id or not isinstance(task.task_id, str) or task.task_id in ids:
            raise RunConflict("Prepared task IDs must be unique nonempty strings")
        if not isinstance(task.content_id, str) or not task.content_id or task.split not in ("train", "val", "test"):
            raise RunConflict("Invalid task content identity or split")
        if type(task.repetition) is not int or task.repetition != 0 or not isinstance(task.public_input, dict):
            raise RunConflict("Invalid initial task input or repetition")
        if task.seed is not None and type(task.seed) is not int:
            raise RunConflict("Invalid task seed")
        check_references(task.public_input, public)
        tasks.append(task)
        ids.add(task.task_id)
    splits = {task.split for task in tasks}
    from corsi.orchestration.assembly import required_training_splits

    use = config["orchestrator"]["use"]
    required = required_training_splits(use)
    if use == "evaluation":
        valid_splits = bool({"val", "test"} & splits)
    elif config["loop"]["max_attempts"] or "val" not in required:
        valid_splits = required <= splits
    else:
        valid_splits = "val" in splits or splits == {"test"}
    if not valid_splits:
        raise RunConflict("Prepared benchmark lacks required task splits")
    conditions = value["conditions"]
    if not isinstance(conditions, dict) or set(conditions) != {
        "grader_id",
        "runtime_id",
        "metrics",
        "primary_metric",
        "grading_metering",
        "execution",
        "grading",
    }:
        raise RunConflict("Invalid preparation conditions")
    for key in ("grader_id", "runtime_id"):
        if not isinstance(conditions[key], str) or not conditions[key]:
            raise RunConflict("Missing benchmark condition: " + key)
    for key in ("execution", "grading", "metrics"):
        if not isinstance(conditions[key], dict):
            raise RunConflict("Expected a condition mapping: " + key)
    check_references(conditions["execution"], public)
    check_references(conditions["grading"], {**public, **private})
    try:
        spec = execution_spec(conditions["execution"])
        for task in tasks:
            validate_execution_input(spec, task.execution_input)
            check_references(task.execution_input, public)
        if "workspace" in spec:
            target = config["target"]["adapter"]
            target_type = importlib.import_module(target["module"])
            for part in target["name"].split("."):
                target_type = getattr(target_type, part)
            validate_spec = getattr(target_type, "validate_execution_spec", None)
            if not callable(validate_spec):
                raise ValueError("Selected Target does not support a Git workspace")
            validate_spec(target["config"], spec)
    except ValueError as exc:
        raise RunConflict(str(exc)) from exc
    for paths, prefix in ((public, "preparation/public/"), (private, "preparation/private/")):
        if any(not path.startswith(prefix) for path in paths):
            raise RunConflict("Prepared Benchmark artifact has the wrong visibility")
    try:
        validate_metrics(conditions["metrics"])
    except ValueError as exc:
        raise RunConflict(str(exc)) from exc
    declared = conditions["primary_metric"]
    if not isinstance(declared, str) or declared not in conditions["metrics"]:
        raise RunConflict("Prepared Benchmark primary metric is not declared")
    selected = config["evaluation"].get("primary_metric")
    if selected is not None and selected not in conditions["metrics"]:
        raise RunConflict("evaluation.primary_metric is not declared by Benchmark")
    metering = conditions["grading_metering"]
    if not isinstance(metering, dict) or metering.keys() != {"mode", "no_model"}:
        raise RunConflict("Prepared Benchmark grading metering disagrees with the binding")
    if metering["mode"] != config["evaluation"]["benchmark"]["metering"] or not _is_bool(metering["no_model"]):
        raise RunConflict("Prepared Benchmark grading metering disagrees with the binding")
    if metering["mode"] != "none" and metering["no_model"]:
        raise RunConflict("Prepared Benchmark grading metering disagrees with the binding")
    return tuple(tasks)


def _resumable_workspace_execution_ids(journal, store, run_id: str) -> set[str]:
    """Return execution IDs whose uncommitted optimize stage will reuse its workspace on resume."""
    prefix = f"{run_id}:"
    resumable: set[str] = set()
    for lease in store.workspaces.list_leases():
        if lease.state not in ("provisioning", "active", "releasing") or not lease.execution_id:
            continue
        exec_id = lease.execution_id
        if not exec_id.startswith(prefix):
            continue
        body = exec_id.removeprefix(prefix)
        if ":" not in body:
            continue
        stage_key, ordinal_str = body.rsplit(":", 1)
        if not ordinal_str.isdigit():
            continue
        if journal.get(stage_key) is not None or journal.get(f"{stage_key}:recovery:{ordinal_str}") is not None:
            continue
        started = journal.get(f"{stage_key}:start:{ordinal_str}")
        if started is None or not isinstance(started.get("workspace"), dict):
            continue
        if started["workspace"].get("lease_id") == lease.lease_id:
            resumable.add(exec_id)
    return resumable


def _invoke(
    journal,
    executor,
    key,
    method,
    args,
    identity,
    *,
    retry_safe,
    validate=lambda value: None,
    cancelled=lambda: False,
):
    committed = journal.get(key)
    if committed is not None:
        emit("preparation_reused", stage=key)
        return committed
    loop = identity["config"]["loop"]
    for ordinal in range(loop["max_retries"] + 1):
        if cancelled():
            raise InterruptedError("Preparation cancelled")
        execution_id = f"{identity['run_id']}:{key}:{ordinal}"
        start_key = f"{key}:execution:{ordinal}"
        started = journal.get(start_key)
        result = executor.recover(execution_id) if started else None
        if result is None:
            deadline = identity["deadline"]
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError("Run deadline reached during preparation")
            if started is None:
                call_deadline = min(time.time() + loop["stage_timeout"], deadline or float("inf"))
                arguments = copy.deepcopy(args)
                if method == "prepare":
                    arguments[1].update(execution_id=execution_id, deadline=call_deadline)
                started = journal.put(start_key, dict(args=arguments, deadline=call_deadline))
            result = executor.execute(
                execution_id,
                dict(module=__name__, name="PreparationCall", retry_safe=retry_safe),
                method,
                started["args"],
                timeout=loop["stage_timeout"],
                deadline=started["deadline"],
                cancelled=cancelled,
            )
        result_key = f"{key}:result:{ordinal}"
        old_result = journal.get(result_key)
        if old_result is not None:
            result = old_result
        else:
            journal.put(result_key, result)
        if result["status"] == "completed":
            value = decode(result["value"])
            if key == "recipe:benchmark":
                from corsi.compatibility import record as canonical

                value = canonical(value)
            validate(value)
            saved = journal.put(key, value)
            emit("preparation_committed", stage=key, execution_id=execution_id)
            return saved
        if result.get("cancelled") and cancelled():
            raise InterruptedError("Preparation cancelled after worker termination")
        retryable = result.get("retryable") or result.get("cancelled")
        if not retry_safe or not retryable or ordinal == loop["max_retries"]:
            raise ExecutionFailed(result)
        recovery_key = f"{key}:recovery:{ordinal}"
        if journal.get(recovery_key) is None and journal.get(f"{key}:execution:{ordinal + 1}") is None:
            journal.put(
                recovery_key,
                dict(
                    previous_execution_id=execution_id,
                    next_ordinal=ordinal + 1,
                    reason=result.get("reason"),
                    decided_at=time.time(),
                ),
            )
        emit("preparation_retry", stage=key, execution_id=execution_id, next_ordinal=ordinal + 1)
    raise RuntimeError("Preparation exhausted without a result")


def _behavior(config):
    result = copy.deepcopy(config)
    result.pop("name", None)
    result.pop("observability", None)
    if result.get("loop", {}).get("concurrency") is not None:
        from corsi.substrate.configuration import concurrency_options

        result["loop"]["concurrency"] = concurrency_options(result["loop"]["concurrency"])
        if result["loop"]["concurrency"] == dict(max_operator_calls=1, max_active_workers=1):
            result["loop"].pop("concurrency")
    from corsi.run.harness import bind_target_scoped_filter

    bind_target_scoped_filter(result["target"], result["orchestrator"]["operators"])
    return result


def _differences(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [
            path
            for key in sorted(a.keys() | b.keys())
            for path in _differences(a.get(key), b.get(key), f"{prefix}.{key}".strip("."))
        ]
    return [] if a == b else [prefix]


def recipe_identity_path():
    return f"runtime/{hashlib.sha256(b'recipe:identity').hexdigest()}.json"


class PreparedRun:
    def __init__(self, kernel, root, identity):
        self._kernel, self._root, self._identity = kernel, root, identity
        self._active = True

    def close(self):
        """Invalidate this handle when its run context exits."""
        self._active = False

    @property
    def run_id(self):
        return self._kernel.archive.run_id

    @property
    def root_id(self):
        return self._root.snapshot_id

    @property
    def directory(self):
        return self._kernel.archive.directory

    def _check(self):
        if not self._active:
            raise RuntimeError("Run context is closed")

    @property
    def orchestrator_use(self):
        return self._identity["config"]["orchestrator"]["use"]

    def run(self, *, recover_train=None, recover_ahe_validation=None):
        """Run evolution, optionally continuing a pending Train or AHE Validation evaluation."""
        self._check()
        flow = self._identity["config"]["orchestrator"]
        from corsi.orchestration.assembly import required_training_splits

        train_only = (
            "val" not in required_training_splits(flow["use"])
            or flow["use"] == "ahe"
            or (flow["use"] == "ace" and flow["config"]["mode"] == "online")
        )
        required_split = "train" if train_only else "val"
        if not any(task.split == required_split for task in self._kernel.tasks):
            raise ValueError(f"Evolution requires {required_split} tasks; Test-only runs require evaluate_frozen()")
        return self._kernel.run_owned(
            self._root,
            initialization=self._identity,
            recover_train=recover_train,
            recover_ahe_validation=recover_ahe_validation,
        )

    def evaluate_frozen(self):
        """Evaluate only this run's frozen root on Test, without evolution."""
        self._check()
        return self._kernel.evaluate_frozen_owned(self._root, initialization=self._identity)

    def evaluate(self, snapshot_id, split, *, evaluation_id):
        self._check()
        from corsi.compatibility import SPLITS

        split = SPLITS.get(split, split)
        if split == "val" and not any(task.split == "val" for task in self._kernel.tasks):
            raise ValueError("Prepared benchmark has no Validation tasks")
        return self._kernel.evaluate_owned(
            snapshot_id, split, evaluation_id=evaluation_id, initialization=self._identity
        )

    def candidates(self, *, scope="all", anchor=None, status=None):
        """Read the committed attempt tree without running targets or models."""
        self._check()
        from corsi.kernel.state.candidates import CandidateTree

        return CandidateTree(self._kernel.archive).query(scope=scope, anchor=anchor, status=status)

    def version_state(self):
        self._check()
        from corsi.kernel.state.versions import version_state

        return version_state(self._kernel.archive)

    def evolution_tree(self, *, committed_only=True):
        """Public ancestry and exploration metrics, including existing serial runs."""
        self._check()
        from corsi.orchestration.runtime import OrchestrationRuntime

        return OrchestrationRuntime(self._kernel).evolution_tree(committed_only=committed_only)

    def audit(self, snapshot_id, *, evaluation_id="test-audit", recover_from=None):
        """Audit a final version, optionally inheriting graded items from a prior Test audit."""
        self._check()
        if not any(task.split == "test" for task in self._kernel.tasks):
            return dict(status="not_started", reason="no_test_tasks")
        return self._kernel.audit_owned(snapshot_id, evaluation_id=evaluation_id, recover_from=recover_from)


def _assemble(
    directory,
    recipe,
    *,
    resume,
    cancelled=lambda: False,
    log_stack,
    validated=None,
    execution_environment=None,
):
    identity_file = directory / recipe_identity_path()
    identity = json.loads(read_regular(directory, recipe_identity_path())) if identity_file.exists() else None
    from corsi.compatibility import record as canonical

    if identity is not None:
        identity = recipe_identity(canonical(identity))
    if identity is not None and not resume:
        raise RunConflict("Run already exists; use resume_run")
    if identity is None:
        if recipe is None:
            raise RunConflict("Recipe is required to complete initial identity capture")
        if any(p.name not in ("run.lock", "runtime", "run-format.json") for p in directory.iterdir()):
            raise RunConflict("Directory contains content without a Recipe run identity")
        pending = directory / "runtime"
        if pending.exists() and any(not p.name.startswith(".archive-") or not p.is_file() for p in pending.iterdir()):
            raise RunConflict("Unrecognized initialization artifacts")
        config = json.loads(json.dumps(recipe.config, sort_keys=True))
        current = validated if validated is not None else normalize_recipe(config, base_dir=directory, frozen=True)
        differences = _differences(recipe.implementations, current.implementations, "implementations")
        if differences:
            raise RunConflict("Selected implementation changed since loading: " + ", ".join(differences))
        started = time.time()
        identity = dict(
            run_id=f"corsi-{uuid.uuid4().hex}",
            config=config,
            implementations=recipe.implementations,
            started_at=started,
            deadline=started + config["loop"]["total_timeout"] if config["loop"]["total_timeout"] else None,
            expected_root=_source_snapshot(config["target"], config["scope"]).snapshot_id,
        )
        from corsi.orchestration.assembly import operator_slots

        _, fixed = operator_slots(config["orchestrator"]["use"])
        if fixed:
            identity["fixed_operator_stages"] = sorted(fixed)
        pending.mkdir(exist_ok=True)
        durable_publish(identity_file, encode_json(identity))
    else:
        config = copy.deepcopy(identity["config"])
        if recipe is not None:
            if "observability" in recipe.config:
                config["observability"] = recipe.config["observability"]
            else:
                config.pop("observability", None)
        current = validated if validated is not None else normalize_recipe(config, base_dir=directory, frozen=True)
        differences = _differences(identity["implementations"], current.implementations, "implementations")
        if recipe is not None:
            differences.extend(_differences(_behavior(config), _behavior(recipe.config)))
            differences.extend(_differences(identity["implementations"], recipe.implementations, "implementations"))
        if differences:
            raise RunConflict("Run identity changed: " + ", ".join(sorted(set(differences))))
    if resume and execution_environment is not None:
        log_stack.enter_context(execution_environment(current.execution_config))
    store = SnapshotStore(directory, _rules(config["target"]), run_id=identity["run_id"])
    archive = Archive(directory, identity["run_id"], snapshots={identity["run_id"]: store})
    from corsi.substrate.storage.run_events import RunEvents, event_scope

    options = {k: v for k, v in config.get("observability", {}).items() if k != "log_level"}
    events = RunEvents(archive, observation_options=options)
    log_stack.callback(events.close)
    log_stack.enter_context(event_scope(events))
    log_stack.enter_context(run_log_scope(directory, identity["run_id"], config=config))
    emit("initialization_entered", resumed=resume)
    journal = Journal(archive)
    journal.put("recipe:identity", identity)
    executor = ProcessExecutor(directory / "executions", events=events)
    executor.reconcile()
    store.reconcile_orphans(
        workspace_parent=directory / "workspaces",
        active_execution_ids=_resumable_workspace_execution_ids(journal, store, identity["run_id"]),
        archive_callback=lambda ws_dir, lease: archive_workspace_artifacts(archive, ws_dir, lease),
    )
    root_info = _invoke(
        journal,
        executor,
        "recipe:root",
        "capture",
        [str(directory), config["target"], identity["expected_root"]]
        + ([config["scope"]] if "context" in config["target"] else []),
        identity,
        retry_safe=True,
        cancelled=cancelled,
    )
    root = store.load(root_info["root_id"])
    store.pins.pin(
        "snapshot",
        root.snapshot_id,
        reason="seed",
        owner="run:seed",
        run_id=identity["run_id"],
    )
    benchmark = _invoke(
        journal,
        executor,
        "recipe:benchmark",
        "prepare",
        [
            config["evaluation"]["benchmark"],
            dict(directory=str(directory), run_id=identity["run_id"]),
        ],
        identity,
        retry_safe=identity["implementations"]["evaluation.benchmark"]["retry_safe"],
        validate=lambda value: _validate_prepared(value, directory, config),
        cancelled=cancelled,
    )
    benchmark = json.loads(json.dumps(benchmark, sort_keys=True))
    tasks = _validate_prepared(benchmark, directory, config)
    pricing = journal.get("recipe:pricing")
    if pricing is None:
        captured = directory / "preparation/prices.yaml"
        captured_path = captured.relative_to(directory).as_posix()
        if captured.exists():
            artifact = dict(path=captured_path, sha256=artifact_digest(directory, captured_path))
        else:
            source = config["loop"]["budget"]["price_file"]
            catalog = PriceCatalog(source)
            artifact = archive.write_artifact(captured_path, catalog.read_bytes())
        pricing = journal.put("recipe:pricing", artifact)
    _check_artifacts(directory, [pricing])
    budget = dict(config["loop"]["budget"], price_file=str(directory / pricing["path"]))
    meter = UsageMeter(identity["run_id"], UsageRecorder(archive), **budget)
    # Validate even unused price rows once; resume uses the captured bytes.
    meter.prices.get(("", ""))

    def bound(reference, path, runtime=None):
        result = dict(reference, retry_safe=identity["implementations"][path]["retry_safe"])
        if runtime is not None:
            result["runtime"] = runtime
        return result

    from corsi.kernel.evaluation.managed import construct, recipe_bindings

    target, grader = recipe_bindings(config, benchmark, directory, identity["run_id"], root.snapshot_id)
    target["retry_safe"] = identity["implementations"]["target.adapter"]["retry_safe"]
    grader["retry_safe"] = identity["implementations"]["evaluation.benchmark"]["retry_safe"]
    target_instance = construct(target)
    benchmark_instance = construct(grader)
    trainer = None
    if config.get("trainer") is not None:
        decontam = journal.get("recipe:decontamination")
        if decontam is None:
            from corsi.substrate.storage.decontaminate import DecontaminationGuard

            decontam_rel = "preparation/decontamination.json"
            decontam_tasks = [task for task in tasks if task.split in ("val", "test")]
            guard = DecontaminationGuard.from_tasks(decontam_tasks)
            guard_bytes = encode_json(
                dict(
                    schema_version=1,
                    ngram_size=guard.ngram_size,
                    exact_hashes=sorted(guard.exact_hashes),
                    ngram_hashes=sorted(guard.ngram_hashes),
                )
            )
            decontam = journal.put("recipe:decontamination", archive.write_artifact(decontam_rel, guard_bytes))
        _check_artifacts(directory, [decontam])
        trainer_runtime = dict(
            target["runtime"],
            decontamination_index=str(directory / decontam["path"]),
            checkpoint_root=str(directory / "trainer_checkpoints"),
            model_catalog_path=str(directory / "model_catalog.json"),
        )
        trainer = bound(config["trainer"], "trainer", trainer_runtime)
        construct(trainer)
        if "model/checkpoint_ref.json" in root.files:
            from corsi.contracts.model_rsi import ModelRef
            from corsi.substrate.storage.blob_store import BlobStore

            seed_ref = ModelRef.from_bytes(root.files["model/checkpoint_ref.json"].content)
            if seed_ref.blob_sha256:
                blob_dir = (trainer.get("config") or {}).get("blob_store_dir") or str(directory / "shared_blobs")
                seed_blob_store = BlobStore(blob_dir, run_id=identity["run_id"])
                seed_blob_store.resolve(seed_ref.blob_sha256, verify=True)
                seed_blob_store.pins.pin(
                    "blob",
                    seed_ref.blob_sha256,
                    reason="seed",
                    owner="run:seed",
                    run_id=identity["run_id"],
                )
    policy = journal.get("recipe:cost-policy")
    if policy is None:
        reason = None
        if meter.cost_limit is not None and meter.cost_basis == "estimate":
            models = []
            from corsi.substrate.configuration import active_reference

            for path, model_config in (
                ("worker", config.get("worker")),
                ("experience.model", (config.get("experience") or {}).get("model")),
            ):
                if model_config and active_reference(config, path):
                    models.append((model_config["provider"], model_config["model_name"]))
                    models.extend(
                        (named["provider"], named["model_name"])
                        for named in (model_config.get("models") or {}).values()
                    )
            for component, binding in ((target_instance, target), (benchmark_instance, grader)):
                if binding["metering"] != "none":
                    models.append(
                        (
                            getattr(component, "usage_provider", ""),
                            getattr(component, "usage_model", ""),
                        )
                    )
            if not models:
                reason = "No priced model identity is declared"
            for model_identity in models:
                price = meter.prices.get(model_identity)
                if price is None or price["currency"] != meter.currency:
                    reason = "Required model price or budget currency is unavailable"
                    break
                rates = price.get("tiers", [price])
                if any(
                    row[key] is None
                    for row in rates
                    for key in ("ordinary_input", "cache_read", "cache_write", "output_tokens")
                ):
                    reason = "Required token price categories are incomplete"
                    break
        policy = journal.put("recipe:cost-policy", dict(cost_limit_ignored_reason=reason))
    if policy["cost_limit_ignored_reason"]:
        meter = UsageMeter(identity["run_id"], UsageRecorder(archive), **budget, **policy)
    if archive.get("runtime:branch:state"):
        from corsi.checkpoint.state import validate_imported_reports

        validate_imported_reports(archive, tasks, target_instance, benchmark_instance, config["evaluation"], benchmark)
    evaluation = {k: v for k, v in config["evaluation"].items() if k not in ("benchmark", "primary_metric", "pairwise")}
    pairwise = None
    if config["evaluation"].get("pairwise"):
        # The pairwise evaluator shares the benchmark's runtime and sees its (normalized) config.
        pairwise = bound(
            config["evaluation"]["pairwise"],
            "evaluation.pairwise",
            dict(grader["runtime"], prepared=benchmark, benchmark_config=grader["config"]),
        )
        construct(pairwise)
    journal.put(
        "recipe:prepared",
        dict(
            root_id=root.snapshot_id,
            benchmark_key="recipe:benchmark",
            identity_key="recipe:identity",
            pricing=pricing,
            evaluation=evaluation,
        ),
    )
    evaluation["recovery"] = Recovery(**evaluation["recovery"])
    loop = {k: v for k, v in config["loop"].items() if k != "budget"}
    experience = config.get("experience")
    if experience:
        experience = dict(experience, operator=bound(experience["operator"], "experience.operator"))
    flow = config["orchestrator"]
    kernel = Kernel(
        archive,
        store,
        {k: bound(v, f"orchestrator.operators.{k}") for k, v in flow["operators"].items()},
        target,
        grader,
        tasks,
        scope=ScopeSpec(config["scope"]["editable"], config["scope"]["readonly"], config["scope"]["no_access"]),
        implementation_id="recipe-v1",
        primary_metric=config["evaluation"].get("primary_metric") or benchmark["conditions"]["primary_metric"],
        evaluation_options=evaluation,
        meter=meter,
        model=config["worker"],
        experience=experience,
        orchestrator=dict(use=flow["use"], config=flow["config"]),
        **({"pairwise": pairwise} if pairwise is not None else {}),
        **({"trainer": trainer} if trainer is not None else {}),
        cancelled=cancelled,
        events=events,
        validate_candidate=getattr(target_instance, "validate_candidate", None),
        **loop,
    )
    from corsi.run.harness import bind_target_scoped_filter

    # Kernel has already captured the archived bindings for identity checks.
    # Supply the selected backend only to Filter dispatch on older runs.
    bind_target_scoped_filter(config["target"], kernel.operators)
    kernel.observation_options = config.get("observability", {})
    from corsi.run.broker_environment import hotfix_environment

    def component_environment(role):
        return hotfix_environment(kernel, role)

    kernel.component_environment = component_environment
    journal.event(
        "root-snapshot",
        "snapshot_recorded",
        snapshot=dict(run_id=identity["run_id"], snapshot_id=root.snapshot_id),
    )
    return PreparedRun(kernel, root, identity)
