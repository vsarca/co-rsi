# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Managed execution, durable facts and POSIX ownership for evolution."""

import contextlib
import copy
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import stat
import time
from pathlib import Path

from filelock import lock_descriptor

from corsi.compatibility import keyword_aliases
from corsi.contracts.models import (
    CachedRollout,
    RolloutPlan,
    ScopeSpec,
    Stage,
    VersionSummary,
)
from corsi.contracts.validation import (
    InvalidEvaluationResult,
    InvalidOperatorOutput,
    validate_optimize_result,
)
from corsi.kernel.execution.run_state import RunStateService
from corsi.kernel.execution.supervisor import (
    ExecutionFailed,
    ExecutionUncertain,
    ProcessExecutor,
    decode,
    encode,
)
from corsi.kernel.execution.worker_model import collect_usage
from corsi.kernel.state.journal import Journal
from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder, manual_evaluation_key
from corsi.substrate.evaluation.evaluator import Evaluator, operator_feedback
from corsi.substrate.metering.llm_meter import BudgetExhausted, UsageMeter, UsageRecorder
from corsi.substrate.storage._archive_storage import artifact_digest
from corsi.substrate.storage.change_summary import conditions_id
from corsi.substrate.storage.run_events import event_operation, for_archive
from corsi.substrate.storage.scope_guard import ScopeGuard
from corsi.substrate.storage.snapshot_store import CandidateDirectory, ScopeViolation
from corsi.substrate.storage.workspace_manager import force_rmtree
from corsi.substrate.telemetry.runtime_logging import emit, logged_run

from .scheduling import CallBatch, ExecutionRequest

_TRAIN_RECOVERY_SOURCE = re.compile(r"(attempt-(?:0|[1-9][0-9]*)):train")
_TRAIN_RECOVERY_DESTINATION = re.compile(r"attempt-(?:0|[1-9][0-9]*):train:recovery:[1-9][0-9]*")
_AHE_VALIDATION_SOURCE = re.compile(r"ahe:validation:(root|[a-f0-9]{64})")
_AHE_VALIDATION_DESTINATION = re.compile(r"ahe:validation:(?:root|[a-f0-9]{64}):recovery:[1-9][0-9]*")
_DIAGNOSTIC_EXTENSIONS = (".log", ".jsonl", ".stderr", ".stdout")


def archive_workspace_artifacts(archive, ws_dir: Path, lease) -> None:
    """Persist diagnostic logs and declared artifacts from a workspace before deletion."""
    if getattr(archive, "read_only", False) or not ws_dir.is_dir():
        return
    globs = getattr(lease, "artifact_globs", ()) or ()
    guard = ScopeGuard(ScopeSpec(editable_globs=tuple(globs))) if globs else None
    for root_str, _, filenames in os.walk(ws_dir, followlinks=False):
        root_path = Path(root_str)
        for name in sorted(filenames):
            full = root_path / name
            if full.is_symlink():
                continue
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            rel = full.relative_to(ws_dir).as_posix()
            if rel.startswith("__pycache__/") or "/__pycache__/" in rel or rel.endswith(".pyc"):
                continue
            is_diag = rel.endswith(_DIAGNOSTIC_EXTENSIONS) or (guard is not None and guard.resolve(rel) == "editable")
            if not is_diag:
                continue
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            with os.fdopen(os.open(full, flags, mode=0o600), "rb") as stream:
                data = stream.read()
            archive.write_artifact(f"workspace-artifacts/{lease.lease_id}/{rel}", data)


def _require_evaluation_facility(report):
    if any(
        item.get("failure_kind") in ("configuration", "facility") or any(call.get("fatal") for call in item["calls"])
        for item in report["items"]
    ):
        raise RuntimeError(f"Shared evaluation facility failed: {report['evaluation_id']}")


def operator_class(spec):
    cls = importlib.import_module(spec["module"])
    for name in spec["name"].split("."):
        cls = getattr(cls, name)
    return cls


def implementation(spec, method):
    cls = operator_class(spec)
    if method == "grade":
        inspect.signature(cls.create).bind(spec["prepared"], None)
    elif "runtime" in spec:
        inspect.signature(cls.from_runtime).bind(spec.get("config", {}), spec["runtime"])
    else:
        inspect.signature(cls).bind(**spec.get("config", {}))
    if method != "grade" and not callable(getattr(cls, method, None)):
        raise ValueError(f"Missing implementation method: {method}")
    if not isinstance(spec.get("retry_safe", False), bool):
        raise ValueError("retry_safe must be a boolean")
    return dict(spec)


def _worker_model(model):
    """Check every client of the Worker, its named models' included, before any execution constructs one."""
    result = dict(model, client=implementation(model["client"], "invoke"))
    if model.get("models"):
        result["models"] = {
            name: dict(named, client=implementation(named["client"], "invoke"))
            for name, named in model["models"].items()
        }
    return result


@keyword_aliases(surface="scope")
class Kernel:
    def __init__(
        self,
        archive,
        snapshots,
        operators,
        target,
        benchmark,
        tasks,
        *,
        scope: ScopeSpec,
        implementation_id: str,
        max_attempts=1,
        candidate_train=False,
        orchestrator=None,
        multi_candidate=None,
        population=None,
        ace=None,
        ahe=None,
        max_retries=2,
        concurrency=None,
        events=None,
        stage_timeout=60,
        stage_overrides=None,
        total_timeout=None,
        evaluation_options=None,
        meter=None,
        model=None,
        trainer=None,
        experience=None,
        primary_metric=None,
        run_seed=0,
        pairwise=None,
        cancelled=lambda: False,
        checkpoint=lambda _: None,
        validate_candidate=None,
    ):
        from corsi.compatibility import reference

        operators = {k: reference(v) for k, v in operators.items()}
        from corsi.orchestration.assembly import operator_slots
        from library.common.orchestrators import legacy_flow

        if orchestrator is not None and any(v is not None for v in (multi_candidate, population, ace, ahe)):
            raise ValueError("Cannot combine orchestrator with legacy algorithm arguments")
        flow = (
            orchestrator
            if orchestrator is not None
            else legacy_flow(multi_candidate=multi_candidate, population=population, ace=ace, ahe=ahe)
        )
        configurable, fixed = operator_slots(flow["use"])
        required_roles = (set(configurable) & {stage.value for stage in Stage}) | set(fixed)
        from corsi.orchestration.assembly import load as load_orchestrator

        entry = load_orchestrator(flow["use"])
        extract_extra = getattr(entry, "extract_stage_operators", None)
        extra_roles = set(extract_extra(flow.get("config", {}))[0]) if extract_extra else set()
        expected_roles = required_roles | extra_roles
        if set(operators) != expected_roles:
            raise ValueError(f"{flow['use']} requires operator bindings {sorted(expected_roles)}")
        if fixed:
            from corsi.kernel.registry import builtin_registry

            for stage, binding in fixed.items():
                entry = builtin_registry().resolve(stage, binding["use"])
                if (operators[stage]["module"], operators[stage]["name"]) != (
                    entry.module,
                    entry.implementation,
                ):
                    raise ValueError(f"orchestrator.operators.{stage} implementation is fixed")
        if not implementation_id or type(max_attempts) is not int or max_attempts < 0:
            raise ValueError("Invalid run identity or attempt limit")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("Invalid recovery limit")
        from corsi.substrate.configuration import stage_overrides as normalize_overrides

        overrides = normalize_overrides({} if stage_overrides is None else stage_overrides, stage_timeout)
        if total_timeout is not None and (not math.isfinite(total_timeout) or total_timeout <= 0):
            raise ValueError("Invalid run timeout")
        if type(run_seed) is not int:
            raise ValueError("run_seed must be an integer")
        if not isinstance(candidate_train, bool):
            raise ValueError("candidate_train must be a boolean")
        uses_model = model is not None or trainer is not None or (experience and experience.get("model"))
        if uses_model and meter is None:
            meter = UsageMeter(archive.run_id, UsageRecorder(archive))
        self.model = copy.deepcopy(model)
        self.trainer = copy.deepcopy(trainer)
        self.experience = copy.deepcopy(experience)
        operators, target, benchmark, tasks = copy.deepcopy((operators, target, benchmark, tasks))
        self.archive, self.snapshots, self.operators = archive, snapshots, operators
        self.target, self.benchmark, self.tasks = target, benchmark, tasks
        self.scope = ScopeGuard(scope)
        if validate_candidate is None and self.trainer is not None:
            from corsi.substrate.storage.blob_store import validate_lightweight_model_workspace

            validate_candidate = validate_lightweight_model_workspace
        self.validate_candidate = validate_candidate
        self.meter, self.cancelled, self.checkpoint = meter, cancelled, checkpoint
        if events is not None and events.archive is not archive:
            raise ValueError("Event service belongs to another Archive")
        self.events = events if events is not None else for_archive(archive)
        self.journal = Journal(archive)
        self.executor = ProcessExecutor(archive.directory / "executions", events=self.events)
        budget_cfg = (
            None
            if meter is None
            else dict(
                token_limit=meter.token_limit,
                cost_limit=str(meter.cost_limit) if meter.cost_limit is not None else None,
                currency=meter.currency,
                cost_basis=meter.cost_basis,
                price_file=str(meter.prices.path),
                cost_limit_ignored_reason=meter.cost_limit_ignored_reason,
                **({"gpu_hours_limit": meter.gpu_hours_limit} if meter.gpu_hours_limit is not None else {}),
            )
        )
        self.config = dict(
            implementation_id=implementation_id,
            primary_metric=primary_metric,
            run_seed=run_seed,
            model=None if model is None else _worker_model(model),
            operators={
                k: implementation(
                    v,
                    dict(
                        select="select",
                        rollout="plan_rollout",
                        diagnose="diagnose",
                        optimize="optimize",
                        filter="check",
                        gate="decide",
                    )[k.rsplit(".", 1)[-1] if k.startswith("stage.") else k],
                )
                for k, v in operators.items()
            },
            target=implementation(target, "execute"),
            benchmark=implementation(benchmark, "grade"),
            tasks=encode(tasks),
            scope=dataclasses.asdict(scope),
            max_attempts=max_attempts,
            max_retries=max_retries,
            stage_timeout=stage_timeout,
            total_timeout=total_timeout,
            evaluation_options=encode(evaluation_options or {}),
            budget=budget_cfg,
        )
        if self.trainer is not None:
            self.config["trainer"] = implementation(self.trainer, "train")
        if overrides:
            self.config["stage_overrides"] = overrides
        if candidate_train:
            self.config["candidate_train"] = True
        from corsi.orchestration.configuration import prepare

        orchestration = prepare(
            flow=flow,
            operators=operators,
            tasks=tasks,
            model=model,
            evaluation_options=evaluation_options,
            implementation=implementation,
        )
        self.orchestrator = orchestration.binding
        self.config.update(orchestration.identity)
        if fixed:
            self.config["fixed_operator_stages"] = sorted(fixed)
        self.per_task_scores = orchestration.per_task_scores
        if meter is not None and meter.run_id != archive.run_id:
            raise ValueError("Meter belongs to another run")
        if self.experience is not None:
            self.experience["operator"] = implementation(self.experience["operator"], "summarize")
            self.config["experience"] = self.experience
        if pairwise is not None:
            # Optional pairwise port: Gate gets decide_paired when it implements it, else decide.
            if "gate" not in operators:
                raise ValueError("Pairwise evaluation requires a bound Gate")
            gate_cls = operator_class(operators["gate"])
            self.config["pairwise"] = dict(
                evaluator=implementation(copy.deepcopy(pairwise), "compare"),
                gate_method="decide_paired" if callable(getattr(gate_cls, "decide_paired", None)) else "decide",
            )
        concurrency = {} if concurrency is None else concurrency
        from corsi.substrate.configuration import concurrency_options

        concurrency = concurrency_options(concurrency)
        if concurrency != dict(max_operator_calls=1, max_active_workers=1):
            self.config["concurrency"] = concurrency
        from .scheduling import Coordinator

        saved_run = self.journal.get("run")
        self.runtime_schema_version = 1 if saved_run is None else saved_run["config"].get("runtime_schema_version", 0)
        if self.runtime_schema_version:
            self.config["runtime_schema_version"] = self.runtime_schema_version
        if saved_run is not None and "concurrency" in saved_run["config"]:
            previous = saved_run["config"]["concurrency"]
            if concurrency_options(previous) == concurrency:
                self.config["concurrency"] = previous
        self.coordinator = Coordinator(self, **concurrency)
        self.executor.coordinator = self.coordinator
        if self.runtime_schema_version:
            self.executor.run_id = archive.run_id
        self.deadline = None
        self.active_stage = "select"
        from corsi.kernel.hotfix import RoundConfiguration

        self.round_configuration = RoundConfiguration(self)

    def close(self):
        self.events.close()

    def stop_reason(self):
        """Return the current cancellation or budget stop reason."""
        return self._stop()

    def _stop(self):
        if self.cancelled():
            return "cancelled"
        if self.deadline is not None and time.time() >= self.deadline:
            return "deadline"
        if self.meter is not None:
            try:
                self.meter.check_budget()
            except BudgetExhausted:
                return "budget_exhausted"
        return None

    @event_operation
    def _stage(self, *args, **kwargs):
        return self.coordinator.run_calls([lambda: self._stage_steps(*args, **kwargs)])[0]

    def operator_steps(
        self,
        attempt,
        stage,
        args,
        validate,
        *,
        parent=None,
        call_key=None,
        role=None,
        scope_spec=None,
        run_state=None,
    ):
        """Drive one bound operator through the managed stage scheduler."""
        return self._stage_steps(
            attempt,
            stage,
            args,
            validate,
            parent=parent,
            call_key=call_key,
            role=role,
            scope_spec=scope_spec,
            run_state=run_state,
        )

    def _stage_steps(
        self,
        attempt,
        stage,
        args,
        validate,
        *,
        parent=None,
        call_key=None,
        role=None,
        scope_spec=None,
        run_state=None,
    ):
        self.active_stage = stage
        role = role or stage
        effective_scope_guard = ScopeGuard(ScopeSpec(**scope_spec)) if scope_spec is not None else self.scope
        effective_scope_dict = scope_spec if scope_spec is not None else self.config["scope"]
        key = call_key or f"{attempt}:{stage}"
        committed = self.journal.get(key)
        if committed is not None:
            emit("stage_reused", attempt_id=attempt, stage=stage)
            self._record_stage(attempt, stage, decode(committed["value"]), call_key=key, role=role)
            if stage == "optimize":
                for ordinal in range(self.config["max_retries"] + 1):
                    started = self.journal.get(f"{key}:start:{ordinal}")
                    if started is not None and started["workspace"]:
                        ws = started["workspace"]
                        if Path(ws["path"]).exists() or ws.get("lease_id"):
                            self.executor.recover(started["execution_id"])
                            self._release_optimize_workspace(ws)
            return decode(committed["value"])
        emit("stage_started", attempt_id=attempt, stage=stage, call_id=key)
        environment = self.component_environment(role) if hasattr(self, "component_environment") else None
        # Initial bindings also get stable state storage. Keep this out of the
        # public call input identity so pre-hotfix archives remain replayable.
        if args and dataclasses.is_dataclass(args[-1]) and hasattr(args[-1], "config"):
            revision = self.round_configuration.components.get(role, 0)
            directory = self.archive.directory / "component-state" / role / str(revision)
            directory.mkdir(parents=True, exist_ok=True)
            context_config = dict(args[-1].config, component_state_dir=str(directory), component_revision=revision)
            session = self.operators[role].get("config", {}).get("session")
            if isinstance(session, dict) and session.get("enabled") is True:
                context_config.update(
                    run_id=self.archive.run_id,
                    worker_session=json.dumps([self.archive.run_id, stage, role, revision]),
                    worker_session_call=key,
                    worker_session_attempt=attempt,
                )
            args = [*args[:-1], dataclasses.replace(args[-1], config=context_config)]
        probe_service = None
        history_service = None
        if stage == "diagnose" and self.operators[role].get("config", {}).get("history_enabled", False):
            from corsi.kernel.state.history import HistoryService

            binding = self.operators[role]
            diagnoser = operator_class(binding)
            proposal_only = getattr(diagnoser, "comparable_train_history", False)
            if proposal_only or not getattr(diagnoser, "train_only_context", False):
                paths = binding["config"]["optimization_object"]["paths"] if proposal_only else None
                history_service = HistoryService(
                    self,
                    parent_id=parent.snapshot_id,
                    proposal_paths=paths,
                    experiences=args[-1].experiences,
                    config=binding["config"],
                )
        if stage == "optimize" and self.operators[role].get("config", {}).get("history_enabled", False):
            from corsi.kernel.state.history import HistoryService

            boundary_key = f"{key}:history-boundary"
            boundary = self.journal.get(boundary_key)
            if boundary is None:
                records = self.archive.history()
                boundary = self.journal.put(boundary_key, {"sequence": records[-1]["sequence"] if records else 0})
            history_service = HistoryService(
                self,
                parent_id=parent.snapshot_id,
                config=self.operators[role]["config"],
                train_feedback_only=True,
                snapshot_scope=effective_scope_guard,
                through_sequence=boundary["sequence"],
            )
        effective_timeout = (
            self.config.get("stage_overrides", {}).get(stage, {}).get("timeout", self.config["stage_timeout"])
        )
        timing = self.journal.get(f"{key}:deadline")
        if timing is None:
            previous = self.journal.get(f"{key}:start:0")
            started_at = time.time() if previous is None else previous.get("started_at")
            if type(started_at) not in (int, float) or not math.isfinite(started_at) or started_at <= 0:
                # A completed, terminated result can still be committed; only
                # new dispatch requires recoverable timing evidence.
                started_at = None
            timing = (
                None
                if started_at is None
                else self.journal.put(
                    f"{key}:deadline",
                    dict(
                        started_at=started_at,
                        effective_timeout=effective_timeout,
                        deadline=min(
                            started_at + effective_timeout,
                            self.deadline if self.deadline is not None else math.inf,
                        ),
                    ),
                )
            )
        stage_deadline = timing["deadline"] if timing is not None else None
        if stage == "filter":
            from corsi.kernel.evaluation.probe import ProbeService

            probe_service = ProbeService(self, attempt, args[0].snapshot_id, args[1].snapshot_id, stage_deadline)
        for ordinal in range(self.config["max_retries"] + 1):
            execution_id = f"{self.archive.run_id}:{key}:{ordinal}"
            start_key = f"{key}:start:{ordinal}"
            started = self.journal.get(start_key)
            workspace = None
            fresh = started is None
            if fresh:
                if self.coordinator.cancellation_requested():
                    raise BudgetExhausted("cancelled")
                if stage_deadline is None:
                    raise ExecutionUncertain("Stage start time cannot be established")
                if time.time() >= stage_deadline:
                    raise ExecutionFailed(dict(status="timeout", reason="Stage deadline reached", retryable=False))
                stop = self._stop()
                if stop:
                    raise BudgetExhausted(stop)
                if stage == "optimize":
                    lease_id = hashlib.sha256(execution_id.encode()).hexdigest()
                    existing_lease = self.snapshots.workspaces.get_lease(lease_id)
                    if existing_lease is not None and existing_lease.state in ("provisioning", "active", "releasing"):
                        self.snapshots.release_workspace(
                            lease_id,
                            archive_callback=lambda ws_dir, lease: archive_workspace_artifacts(
                                self.archive, ws_dir, lease
                            ),
                        )
                    legacy_path = self.archive.directory / "workspaces" / lease_id
                    if legacy_path.exists():
                        force_rmtree(legacy_path)
                    managed = self.snapshots.provision_workspace(
                        parent,
                        effective_scope_guard,
                        workspace_parent=self.archive.directory / "workspaces",
                        lease_id=lease_id,
                        execution_id=execution_id,
                    )
                    workspace = dict(
                        path=str(managed.path),
                        lease_id=managed.lease.lease_id,
                        parent_id=parent.snapshot_id,
                        scope=effective_scope_dict,
                    )
                    if self.operators[role].get("workspace") is not None:
                        workspace["policy"] = self.operators[role]["workspace"]
                started = self.journal.put(
                    start_key,
                    dict(
                        execution_id=execution_id,
                        ordinal=ordinal,
                        started_at=time.time(),
                        args=encode(args),
                        workspace=workspace,
                    ),
                )
                self.checkpoint(f"{stage}:started")
            else:
                workspace = started["workspace"]
            recovered = None if fresh else self.executor.recover(execution_id)
            if not fresh and recovered is None:
                result = dict(
                    execution_id=execution_id,
                    status="failed",
                    reason="Launch was not confirmed",
                    retryable=True,
                )
            else:
                result = (
                    recovered
                    if recovered is not None
                    else (
                        yield ExecutionRequest(
                            (
                                execution_id,
                                self.operators[role],
                                self._gate_method(stage, role)
                                or {
                                    "select": "select",
                                    "rollout": "plan_rollout",
                                    "diagnose": "diagnose",
                                    "optimize": "optimize",
                                    "filter": "check",
                                    "gate": "decide",
                                }[stage],
                                decode(started["args"]),
                            ),
                            dict(
                                timeout=effective_timeout,
                                deadline=stage_deadline,
                                event_context=(
                                    dict(
                                        run_id=self.archive.run_id,
                                        call_id=key,
                                        attempt_id=attempt,
                                        execution_id=execution_id,
                                        trace_id=hashlib.sha256(self.archive.run_id.encode()).hexdigest()[:32],
                                        span_id=hashlib.sha256(execution_id.encode()).hexdigest()[:16],
                                        parent_span_id=hashlib.sha256(key.encode()).hexdigest()[:16],
                                    )
                                    if self.runtime_schema_version
                                    else None
                                ),
                                probe_service=probe_service,
                                **({"history_service": history_service} if history_service is not None else {}),
                                **({"run_state_service": RunStateService(run_state)} if run_state is not None else {}),
                                workspace=workspace,
                                model=self._model_configuration(
                                    attempt,
                                    stage,
                                    parent,
                                    execution_id,
                                    role=role,
                                ),
                                **({"environment": environment} if environment else {}),
                                **(
                                    {"trainer": self._trainer_configuration(attempt, stage, parent, execution_id)}
                                    if self.trainer is not None and stage in ("diagnose", "optimize")
                                    else {}
                                ),
                                cancelled=self.cancelled,
                            ),
                        )
                    )
                )
            collect_usage(self.executor, self.archive, self.meter)
            execution_path = self.executor.directory / hashlib.sha256(execution_id.encode()).hexdigest()
            artifacts = [
                dict(
                    path=path.relative_to(self.archive.directory).as_posix(),
                    sha256=artifact_digest(self.archive.directory, path.relative_to(self.archive.directory).as_posix()),
                )
                for path in sorted((execution_path / "artifacts").glob("*.json"))
            ]
            if artifacts:
                self.journal.event(
                    f"{key}:artifacts:{ordinal}",
                    "runtime_recorded",
                    artifacts=artifacts,
                    metadata=dict(execution_id=execution_id),
                )
            saved_result = self.journal.get(f"{key}:execution:{ordinal}")
            if saved_result is not None:
                result = saved_result
            self.journal.put(f"{key}:execution:{ordinal}", result)
            self.checkpoint(f"{stage}:result")
            if result["status"] != "completed":
                if workspace:
                    self._release_optimize_workspace(workspace)
                if stage_deadline is None:
                    raise ExecutionUncertain("Stage start time cannot be established")
                if result.get("budget_exhausted"):
                    raise BudgetExhausted("budget_exhausted")
                if result.get("fatal"):
                    raise RuntimeError(result["reason"])
                if result.get("cancelled") or self.coordinator.cancellation_requested() or self._stop():
                    raise BudgetExhausted(self._stop() or "cancelled")
                can_retry = result.get("retryable") and self._can_retry_stage(role)
                if can_retry and "timeout" not in (result.get("status"), result.get("reason")):
                    can_retry = time.time() < stage_deadline and ordinal < self.config["max_retries"]
                else:
                    can_retry = False
                if can_retry:
                    recovery_key = f"{key}:recovery:{ordinal}"
                    if (
                        self.journal.get(recovery_key) is None
                        and self.journal.get(f"{key}:start:{ordinal + 1}") is None
                    ):
                        self.journal.put(
                            recovery_key,
                            dict(
                                previous_execution_id=execution_id,
                                next_ordinal=ordinal + 1,
                                reason=result.get("reason"),
                                decided_at=time.time(),
                            ),
                        )
                    emit(
                        "stage_retry",
                        attempt_id=attempt,
                        stage=stage,
                        execution_id=execution_id,
                        ordinal=ordinal,
                        next_ordinal=ordinal + 1,
                        reason=result.get("reason"),
                    )
                    continue
                raise ExecutionFailed(result)
            try:
                value = decode(result["value"])
            except (ValueError, TypeError, KeyError) as exc:
                raise InvalidOperatorOutput(f"Invalid {stage} wire result: {exc}") from exc
            if stage == "optimize":
                path = Path(workspace["path"])
                try:
                    validate_optimize_result(value)

                    def _validate_all(files):
                        if scope_spec is not None:
                            from corsi.substrate.storage.snapshot_store import actual_diff

                            before_vis = {
                                p: parent.files[p] for p in self.scope.visible_paths(parent.files, warn=False)
                            }
                            after_vis = {p: files[p] for p in self.scope.visible_paths(files, warn=False)}
                            root_violations = self.scope.violations(actual_diff(before_vis, after_vis))
                            if root_violations:
                                raise ScopeViolation(
                                    tuple(v.path for v in root_violations),
                                    violations=root_violations,
                                    unmanaged_paths=(),
                                )
                        if self.validate_candidate:
                            self._validate_candidate_resources(files)

                    candidate = self.snapshots.create_candidate(
                        parent,
                        CandidateDirectory(
                            path,
                            parent.snapshot_id,
                            effective_scope_guard,
                            lease_id=workspace.get("lease_id"),
                        ),
                        validate=_validate_all if (scope_spec is not None or self.validate_candidate) else None,
                    )
                except (InvalidOperatorOutput, ScopeViolation):
                    if workspace:
                        self._release_optimize_workspace(workspace)
                    raise
                value = dict(
                    snapshot_id=candidate.snapshot.snapshot_id if candidate.snapshot else None,
                    diff=encode(candidate.diff),
                )
                if self.operators[role]["config"].get("benchmark_tools") and getattr(
                    operator_class(self.operators[role]), "benchmark_tools_for_filter", True
                ):
                    tool_artifacts = []
                    for ref in artifacts:
                        name = Path(ref["path"]).name
                        if name.startswith("benchmark-tool-") and name.endswith("-result.json"):
                            tool_artifacts.append(ref)
                    value["benchmark_tool_artifacts"] = tool_artifacts
                if self.trainer is not None and candidate.snapshot is not None:
                    self._bind_candidate_model_snapshot(attempt, candidate.snapshot)
            else:
                value = validate(value)
            self.journal.put(key, dict(value=encode(value)))
            self.checkpoint(f"{stage}:saved")
            self._record_stage(attempt, stage, value, call_key=key, role=role)
            self.checkpoint(f"{stage}:committed")
            if workspace:
                self._release_optimize_workspace(workspace)
            return value
        raise AssertionError("Unreachable recovery state")

    def _release_optimize_workspace(self, workspace: dict | None) -> None:
        if not workspace:
            return
        lease_id = workspace.get("lease_id")
        if lease_id and self.snapshots.workspaces.get_lease(lease_id) is not None:
            self.snapshots.release_workspace(
                lease_id,
                archive_callback=lambda ws_dir, lease: archive_workspace_artifacts(self.archive, ws_dir, lease),
            )
        else:
            path = Path(workspace["path"])
            if path.exists() or path.is_symlink():
                force_rmtree(path)

    def _can_retry_stage(self, role):
        binding = self.operators[role]
        if not binding.get("retry_safe", False):
            return False
        # Preserve the native method execution policy for external Worker calls.
        # A lost Worker receipt does not establish that the call can be issued again.
        model = self.round_configuration.worker(role)
        stage_kind = role.rsplit(".", 1)[-1] if role.startswith("stage.") else role
        if stage_kind in ("diagnose", "optimize") and model is not None:
            if getattr(operator_class(binding), "train_only_context", False):
                worker = operator_class(model["client"])
                return getattr(worker, "usage_protocol", None) != "corsi.external-agent.v1"
        return True

    def validate_candidate_resources(self, files):
        """Validate candidate files using the run-bound resource contract."""
        return self._validate_candidate_resources(files)

    def _validate_candidate_resources(self, files):
        try:
            self.validate_candidate(files)
        except ValueError as exc:
            raise InvalidOperatorOutput(f"Invalid candidate resources: {exc}") from exc

    def _gate_method(self, stage, role):
        "Formal Gate uses decide_paired only when a pairwise port is configured and implemented."
        paired = self.config.get("pairwise")
        if stage == "gate" and paired is not None:
            if role == "gate":
                return paired["gate_method"]
            if role.startswith("stage.") and role.endswith(".gate"):
                gate_cls = operator_class(self.operators[role])
                return "decide_paired" if callable(getattr(gate_cls, "decide_paired", None)) else "decide"
        return None

    def pairwise(self, attempt, parent_id, candidate_id, *, gates=None):
        """Run the optional pairwise evaluator once per attempt; the journal makes it idempotent.

        ``gates`` (the same Gate projections the Gate receives) lets the evaluator skip work when
        the Gate scores alone already decide the attempt.
        """
        key = f"{attempt}:pairwise"
        committed = self.journal.get(key)
        if committed is not None:
            return committed["report"]
        spec = self.config["pairwise"]["evaluator"]
        timeout = decode(self.config["evaluation_options"]).get("grading_timeout") or self.config["stage_timeout"]
        context = dict(
            run_id=self.archive.run_id,
            attempt_id=attempt,
            split="val",
            seed=self.config["run_seed"],
            **(gates or {}),
        )
        for ordinal in range(self.config["max_retries"] + 1):
            stop = self._stop()
            if stop:
                raise BudgetExhausted(stop)
            execution_id = f"{self.archive.run_id}:{key}:{ordinal}"
            result = self.executor.execute(
                execution_id,
                spec,
                "compare",
                [parent_id, candidate_id],
                kwargs=dict(context=context),
                timeout=timeout,
                deadline=self.deadline,
                cancelled=self.cancelled,
            ) or dict(status="failed", reason="Launch was not confirmed", retryable=True)
            if result["status"] != "completed":
                if result.get("budget_exhausted"):
                    raise BudgetExhausted("budget_exhausted")
                if result.get("fatal"):
                    raise RuntimeError(result["reason"])
                if result.get("cancelled") or self._stop():
                    raise BudgetExhausted(self._stop() or "cancelled")
                if result.get("retryable") and ordinal < self.config["max_retries"]:
                    continue
                raise ExecutionFailed(result)
            report = decode(result["value"])
            if not isinstance(report, dict) or not isinstance(report.get("outcome"), str):
                raise InvalidEvaluationResult("Pairwise report requires a string outcome")
            usage = report.get("token_usage")
            if usage is not None and (not isinstance(usage, dict) or not {"usage", "provider", "model"} <= set(usage)):
                raise InvalidEvaluationResult("Pairwise token usage requires usage, provider and model")
            if usage is not None and self.meter is not None:
                from corsi.substrate.metering.llm_meter import CallContext

                self.meter.record(
                    f"{key}:{ordinal}",
                    CallContext(
                        self.archive.run_id,
                        "grading_usage",
                        "gate",
                        attempt_id=attempt,
                        evaluation_id=key,
                        snapshot_id=candidate_id,
                    ),
                    usage["usage"],
                    provider=usage["provider"],
                    model=usage["model"],
                    granularity=usage.get("granularity", "detail"),
                    call_count=usage.get("call_count", 1),
                    scope_id=usage.get("scope_id"),
                    normalization=usage.get("normalization"),
                    complete=usage.get("complete", True) is True,
                    metering="external",
                )
            self.journal.put(
                key,
                dict(
                    parent=self._ref(parent_id),
                    candidate=self._ref(candidate_id),
                    execution_id=execution_id,
                    report=report,
                ),
            )
            emit("pairwise_committed", attempt_id=attempt, outcome=report["outcome"])
            return report
        raise AssertionError("Unreachable recovery state")

    def record_stage(self, attempt, stage, value, *, call_key=None, role=None):
        """Publish a completed stage result for an attempt."""
        return self._record_stage(attempt, stage, value, call_key=call_key, role=role)

    def _record_stage(self, attempt, stage, value, *, call_key=None, role=None):
        key = call_key or f"{attempt}:{stage}"
        result = self.archive.get(f"runtime:{key}")
        fields = dict(status="completed")
        if key != f"{attempt}:{stage}" or role not in (None, stage):
            fields["metadata"] = dict(call_schema_version=1, step_id=key, role=role or stage)
        if stage in ("filter", "gate"):
            fields.update(status="accepted" if value.accepted else "rejected", reason=value.reason)
        self.journal.event(
            f"{key}:stage-result",
            "stage_result",
            attempt_id=attempt,
            stage=stage,
            artifacts=result["event"]["artifacts"],
            **fields,
        )
        emit("stage_committed", attempt_id=attempt, stage=stage)

    def evaluate(self, evaluation_id, snapshot_id, split, attempt=None, task_ids=None, **options):
        """Drive one managed evaluation and return its committed report."""
        return self._evaluate(evaluation_id, snapshot_id, split, attempt, task_ids, **options)

    def _evaluate(
        self,
        evaluation_id,
        snapshot_id,
        split,
        attempt=None,
        task_ids=None,
        **options,
    ):
        request = dict(
            evaluation_id=evaluation_id,
            snapshot_id=snapshot_id,
            split=split,
            attempt=attempt,
            task_ids=task_ids,
            **options,
        )
        limit = options.get("parallelism") or decode(self.config["evaluation_options"]).get("parallelism", 1)
        with self.coordinator.logical_call("evaluation", evaluation_id):
            return self._drive_evaluations([request], limit)[0]

    def evaluate_many(self, requests, *, parallelism):
        """Drive a group of managed evaluations under the requested parallelism."""
        return self._evaluate_many(requests, parallelism=parallelism)

    def _evaluate_many(self, requests, *, parallelism):
        """Share one Coordinator limit across independently archived evaluations.

        Requests retain their evaluation IDs, deadlines and item recovery keys.
        Reports preserve input order. Duplicate IDs fail before any dispatch.
        """
        requests = [dict(request, parallelism=parallelism) for request in requests]
        ids = [request["evaluation_id"] for request in requests]
        if len(ids) != len(set(ids)):
            raise ValueError("Evaluation batch IDs must be unique")
        if (
            type(parallelism) is not int
            or parallelism < 1
            or parallelism > min(self.coordinator.call_limit, self.coordinator.execution_limit)
        ):
            raise ValueError("Shared rollout parallelism exceeds managed capacity")
        with contextlib.ExitStack() as stack:
            for evaluation_id in ids:
                stack.enter_context(self.coordinator.logical_call("evaluation", evaluation_id))
            return self._drive_evaluations(requests, parallelism)

    def _drive_evaluations(self, requests, limit):
        from corsi.kernel.evaluation.managed import evaluation_waves, plan_dispatch

        reports = [None] * len(requests)
        assignments = plan_dispatch(self, requests) if requests else None
        for group in evaluation_waves(requests, assignments):
            result = self._drive_evaluation_wave([row for _, row in group], limit)
            for (index, _), report in zip(group, result, strict=True):
                reports[index] = report
        return reports

    def submitted_evaluation_steps(self, evaluation_id, snapshot_id, split, attempt, task_ids, **options):
        request = dict(
            evaluation_id=evaluation_id,
            snapshot_id=snapshot_id,
            split=split,
            attempt=attempt,
            task_ids=task_ids,
            **options,
        )
        with self.coordinator.logical_call("evaluation", evaluation_id):
            return (yield from self._submitted_evaluation(request))

    def _submitted_evaluation(self, request):
        from corsi.kernel.evaluation.managed import evaluation_waves, plan_dispatch_steps

        limit = request.get("parallelism") or decode(self.config["evaluation_options"]).get("parallelism", 1)
        try:
            assignments = yield from plan_dispatch_steps(self, [request])
        except ExecutionFailed as error:
            if error.result.get("cancelled"):
                raise BudgetExhausted("cancelled") from error
            raise
        groups = evaluation_waves([request], assignments)
        ((_, row),) = next(groups)
        with contextlib.closing(self._evaluation_report_steps(**row, _cooperative=True)) as steps:
            try:
                batch = next(steps)
            except StopIteration as completed:
                return completed.value
            items = yield CallBatch(batch, limit)
            try:
                steps.send(items)
            except StopIteration as completed:
                return completed.value
            raise RuntimeError("Evaluation yielded more than one item batch")

    def _drive_evaluation_wave(self, requests, limit):
        from corsi.substrate.storage.run_events import event_context

        reports, pending, factories, contexts, generators = [None] * len(requests), [], [], [], []
        shared_stop = [False]
        try:
            for index, request in enumerate(requests):
                steps = self._evaluation_report_steps(**request, _shared_stop=shared_stop)
                generators.append(steps)
                try:
                    batch = next(steps)
                except StopIteration as completed:
                    reports[index] = completed.value
                    continue
                pending.append((index, steps, len(batch)))
                factories.extend(batch)
                contexts.extend(dict(event_context.get()) for _ in batch)
            # Flatten work, not reports: candidate tails can fill each other's
            # slots without nesting coordinators or creating scheduler threads.
            items = self.coordinator.run_calls(factories, limit=limit, contexts=contexts) if factories else []
            offset = 0
            for index, steps, count in pending:
                end = offset + count
                try:
                    steps.send(items[offset:end])
                except StopIteration as completed:
                    reports[index] = completed.value
                else:
                    raise RuntimeError("Evaluation yielded more than one item batch")
                offset = end
            return reports
        finally:
            for steps in generators:
                steps.close()

    def _evaluation_evaluator(
        self,
        *,
        invocation=None,
        tasks_override=None,
        evaluation_dispatch=None,
        cancelled=lambda: False,
    ):
        from corsi.kernel.evaluation.managed import ManagedEvaluation

        benchmark = self.benchmark
        target = self.target
        if evaluation_dispatch is not None:
            benchmark = dict(
                benchmark,
                runtime=dict(benchmark["runtime"], evaluation_dispatch=evaluation_dispatch),
            )
            target = dict(target, runtime=dict(target["runtime"], evaluation_dispatch=evaluation_dispatch))
        calls = ManagedEvaluation(self.executor, target, benchmark, cancelled)

        def parallel_items(factories, *, limit):
            from corsi.substrate.storage.run_events import event_context

            context = dict(event_context.get())
            return self.coordinator.run_calls(factories, limit=limit, contexts=[context for _ in factories])

        return Evaluator(
            self.tasks if tasks_override is None else tasks_override,
            calls.target,
            calls.benchmark,
            EvaluationRecorder(self.archive, invocation=invocation),
            prepared=benchmark["prepared"],
            primary_metric=self.config["primary_metric"],
            usage_meter=self.meter,
            call_runner=calls,
            parallel_runner=parallel_items,
        )

    def formal_evaluation_conditions(self, split, *, task_ids=None, tasks_override=None):
        """Build the frozen scoring conditions without dispatching an evaluation."""
        options = decode(self.config["evaluation_options"])
        evaluator = self._evaluation_evaluator(tasks_override=tasks_override)
        condition_keys = ("repetitions", "seed", "execution_timeout", "grading_timeout")
        return evaluator.conditions(
            split,
            task_ids=task_ids,
            include_execution_inputs=tasks_override is not None,
            **{key: options[key] for key in condition_keys if key in options},
        )

    def _evaluation_report_steps(
        self,
        evaluation_id,
        snapshot_id,
        split,
        attempt=None,
        task_ids=None,
        *,
        invocation=None,
        deadline=None,
        tasks_override=None,
        parallelism=None,
        _shared_stop=None,
        evaluation_dispatch=None,
        accept_completed_on_stop=False,
        recover_from=None,
        _cooperative=False,
    ):
        from corsi.checkpoint.state import report_for

        if _TRAIN_RECOVERY_DESTINATION.fullmatch(evaluation_id):
            raise ValueError("Evaluation ID is reserved for managed Train recovery")
        if _AHE_VALIDATION_DESTINATION.fullmatch(evaluation_id):
            raise ValueError("Evaluation ID is reserved for AHE Validation recovery")
        key = manual_evaluation_key(evaluation_id)
        if invocation != "manual" and self.journal.get(key) is not None:
            raise ValueError("Evaluation ID belongs to an explicit evaluation")
        if recover_from is not None:
            task_selection = (attempt, task_ids, tasks_override)
            if invocation != "audit" or split != "test" or any(value is not None for value in task_selection):
                raise ValueError("Recovery is only available for a full Test audit")
        if invocation is None and split == "train" and evaluation_id == f"{attempt}:train":
            binding = self.journal.get(f"train-recovery:{evaluation_id}")
            if binding is not None:
                from corsi.substrate.storage.run_events import event_context

                wrong_rollout = (
                    event_context.get().get("call_id") != f"{attempt}:rollout"
                    or snapshot_id != binding["snapshot_id"]
                    or task_ids is None
                )
                if wrong_rollout or tasks_override is not None or evaluation_dispatch is not None:
                    raise ValueError("Train recovery does not match the managed Rollout")
                evaluation_id, recover_from = binding["destination"], evaluation_id
        if invocation is None and split == "val" and _AHE_VALIDATION_SOURCE.fullmatch(evaluation_id):
            binding = self.journal.get(f"ahe-validation-recovery:{evaluation_id}")
            if binding is not None:
                overrides = (attempt, task_ids, tasks_override, evaluation_dispatch)
                if snapshot_id != binding["snapshot_id"] or any(value is not None for value in overrides):
                    raise ValueError("Validation recovery does not match the AHE selection evaluation")
                evaluation_id, recover_from = binding["destination"], evaluation_id

        def cancelled():
            return (
                self.cancelled() or self.coordinator.cancellation_requested() or bool(_shared_stop and _shared_stop[0])
            )

        evaluator = self._evaluation_evaluator(
            invocation=invocation,
            tasks_override=tasks_override,
            evaluation_dispatch=evaluation_dispatch,
            cancelled=cancelled,
        )
        if _shared_stop is not None:

            def halt():
                _shared_stop[0] = True

            evaluator.halt_callback = halt
        options = decode(self.config["evaluation_options"])
        if recover_from is not None:
            options["recover_from"] = recover_from
        if parallelism is not None:
            if (
                type(parallelism) is not int
                or parallelism < 1
                or parallelism > min(self.coordinator.call_limit, self.coordinator.execution_limit)
            ):
                raise ValueError("Rollout parallelism exceeds the managed call/worker capacity")
            options = dict(options, parallelism=parallelism)
        if invocation is None and tasks_override is None:
            inherited = report_for(
                self.archive,
                evaluator,
                options,
                evaluation_id,
                snapshot_id,
                split,
                task_ids,
            )
            if inherited is not None:
                _require_evaluation_facility(inherited)
                return inherited
        report = yield from evaluator.iterate(
            run_id=self.archive.run_id,
            evaluation_id=evaluation_id,
            snapshot_id=snapshot_id,
            split=split,
            attempt_id=attempt,
            task_ids=task_ids,
            include_execution_inputs=tasks_override is not None,
            run_deadline=deadline if deadline is not None else self.deadline,
            cancelled=cancelled,
            _cooperative=_cooperative,
            **options,
        )
        _require_evaluation_facility(report)
        self._pin_evaluated_snapshot(snapshot_id, evaluation_id)
        if split == "val" and recover_from is not None and not report["complete"]:
            raise RuntimeError(f"AHE Validation recovery is incomplete: {evaluation_id}")
        if attempt is not None and not (accept_completed_on_stop and report["complete"]):
            stop = self._stop()
            if stop:
                raise BudgetExhausted(stop)
        return report

    def run(self, root, *, recover_train=None, recover_ahe_validation=None):
        with (self.archive.directory / "run.lock").open("a+b") as lock:
            try:
                if not lock_descriptor(lock.fileno(), blocking=False):
                    raise BlockingIOError("Lock is held")
            except BlockingIOError:
                return dict(status="running", run_id=self.archive.run_id)
            return self.run_owned(
                root,
                recover_train=recover_train,
                recover_ahe_validation=recover_ahe_validation,
            )

    @event_operation
    @logged_run
    def run_owned(self, root, *, initialization=None, recover_train=None, recover_ahe_validation=None):
        self.round_configuration.prepare_run()
        self.archive.reload()
        if self.journal.get("run:mode") == "frozen_evaluation":
            raise ValueError("Frozen evaluation cannot resume as evolution")
        identity = dict(config=self.config, root_id=root.snapshot_id)
        initialized = self.journal.get("run")
        if recover_train is not None and recover_ahe_validation is not None:
            raise ValueError("Request one evaluation recovery at a time")
        if initialized is None:
            if recover_train is not None:
                raise ValueError("Train recovery requires an existing evolution run")
            if recover_ahe_validation is not None:
                raise ValueError("Validation recovery requires an existing evolution run")
            now = initialization["started_at"] if initialization is not None else time.time()
            initialized = self.journal.put(
                "run",
                dict(
                    identity,
                    started_at=now,
                    deadline=initialization["deadline"]
                    if initialization is not None
                    else (now + self.config["total_timeout"] if self.config["total_timeout"] else None),
                ),
            )
        elif any(initialized[k] != json.loads(json.dumps(v)) for k, v in identity.items()):
            raise ValueError("Run configuration or implementation identity changed")
        self.deadline = initialized["deadline"]
        if self.meter is not None:
            self.meter.restore(UsageRecorder(self.archive).facts())
        recovery = self._prepare_train_recovery(recover_train) if recover_train is not None else None
        if recover_ahe_validation is not None:
            recovery = self._prepare_ahe_validation_recovery(recover_ahe_validation, root.snapshot_id)
        from corsi.orchestration.runtime import OrchestrationRuntime

        runtime = OrchestrationRuntime(self)
        if not self.orchestrator.recover(runtime, root.snapshot_id):
            from corsi.kernel.state.experience import recover_history

            recover_history(self)
        final = self.journal.get("run:finished")
        if final is not None:
            emit("run_result_reused")
            return final
        self.executor.reconcile()
        collect_usage(self.executor, self.archive, self.meter)
        if recovery is not None:
            stop = self._stop()
            if stop:
                label = "Train" if recover_train is not None else "Validation"
                raise ValueError(f"{label} recovery cannot start: {stop}")
            key, binding = recovery
            self.journal.put(key, binding)
        self.snapshots.save(root)
        if self.trainer is not None:
            self._ensure_model_catalog_seed(root)
        try:
            result = self.orchestrator.run(runtime, root.snapshot_id)
            self.coordinator.require_idle()
            return result
        finally:
            self.coordinator.close()

    def _prepare_train_recovery(self, request):
        from library.common.orchestrators.default import DefaultOrchestrator

        if not isinstance(request, tuple) or len(request) != 2 or not all(isinstance(value, str) for value in request):
            raise ValueError("Train recovery requires a (source, destination) evaluation ID pair")
        source, destination = request
        match = _TRAIN_RECOVERY_SOURCE.fullmatch(source)
        if (
            match is None
            or not destination.startswith(f"{source}:recovery:")
            or _TRAIN_RECOVERY_DESTINATION.fullmatch(destination) is None
        ):
            raise ValueError("Train recovery requires a managed attempt Train and a distinct recovery ID")
        if not isinstance(self.orchestrator.algorithm, DefaultOrchestrator):
            raise ValueError("Train recovery requires the default serial orchestrator")

        key = f"train-recovery:{source}"
        saved = self.journal.get(key)
        if saved is not None:
            if saved["destination"] != destination:
                raise ValueError("Train recovery already selected another destination")
            return None

        attempt = match[1]
        rollout = f"{attempt}:rollout"
        attempt_unavailable = (
            self.journal.get("run:finished") is not None
            or self.archive.get(f"{attempt}:start") is None
            or self.archive.get(f"{attempt}:terminal") is not None
        )
        if (
            attempt_unavailable
            or self.journal.get(f"call:{rollout}:terminal") is not None
            or self.journal.get(f"call:{attempt}:diagnose:identity") is not None
        ):
            raise ValueError("Train recovery requires a pending managed Rollout")

        indexed = self.archive.evaluation(source)
        if indexed is None:
            raise ValueError("Train recovery requires a committed incomplete Train report")
        event = indexed["event"]
        metadata = event.get("metadata", {})
        wrong_source = (
            event["purpose"] != "train" or event.get("attempt_id") != attempt or event.get("call_id") != rollout
        )
        invalid_source = "Train recovery requires a committed incomplete managed Train report"
        if wrong_source or event["run_id"] != self.archive.run_id or metadata.get("complete") is not False:
            raise ValueError(invalid_source)
        if any(metadata.get(field) is not None for field in ("invocation", "imported_from", "recovered_from")):
            raise ValueError(invalid_source)

        identity = self.journal.get(f"call:{rollout}:identity")
        saved_plan = self.journal.get(rollout)
        call_input = decode(identity["input"]) if identity is not None else {}
        plan = decode(saved_plan["value"]) if saved_plan is not None else None
        plan_mismatch = "Train recovery source differs from the managed Rollout plan"
        if identity is None or identity["stage"] != "rollout" or identity["role"] != "rollout":
            raise ValueError(plan_mismatch)
        if (
            call_input.get("attempt") != attempt
            or self._ref(call_input.get("parent")) != event["snapshot"]
            or any(call_input.get(field) is not None for field in ("report", "evaluation_id", "evaluation_attempt"))
        ):
            raise ValueError(plan_mismatch)
        if call_input.get("defer_evaluation") or not isinstance(plan, RolloutPlan) or plan.reuse_result_id is not None:
            raise ValueError(plan_mismatch)
        if set(plan.task_ids) != set(event["conditions"]["task_ids"]):
            raise ValueError(plan_mismatch)

        token = hashlib.sha256(repr((self.archive.run_id, destination)).encode()).hexdigest()
        if self.archive.evaluation(destination) is not None or any(
            (self.archive.directory / "evaluations" / token).glob("*.json")
        ):
            raise ValueError("Train recovery destination already belongs to another request")
        snapshot_id = event["snapshot"]["snapshot_id"]
        self._verify_recovery_source(source, snapshot_id, split="train", attempt=attempt)
        return key, dict(destination=destination, snapshot_id=snapshot_id)

    def _prepare_ahe_validation_recovery(self, request, root_id):
        from library.algorithms.ahe.orchestrator import AHEOrchestrator

        if not isinstance(request, tuple) or len(request) != 2 or not all(isinstance(value, str) for value in request):
            raise ValueError("Validation recovery requires a (source, destination) evaluation ID pair")
        source, destination = request
        match = _AHE_VALIDATION_SOURCE.fullmatch(source)
        if (
            match is None
            or not destination.startswith(f"{source}:recovery:")
            or _AHE_VALIDATION_DESTINATION.fullmatch(destination) is None
        ):
            raise ValueError("Validation recovery requires an AHE selection evaluation and a distinct ID")
        if not isinstance(self.orchestrator.algorithm, AHEOrchestrator) or not self.orchestrator.config.get(
            "select_on_validation"
        ):
            raise ValueError("Validation recovery requires AHE final selection")
        key = f"ahe-validation-recovery:{source}"
        saved = self.journal.get(key)
        if saved is not None:
            if saved["destination"] != destination:
                raise ValueError("Validation recovery already selected another destination")
            return None
        if any(self.journal.get(record) is not None for record in ("ahe:validation-selection", "run:finished")):
            raise ValueError("Validation recovery requires an unfinished AHE selection")

        indexed = self.archive.evaluation(source)
        if indexed is None:
            raise ValueError("Validation recovery requires a committed incomplete report")
        event = indexed["event"]
        metadata = event.get("metadata", {})
        snapshot_id = root_id if match[1] == "root" else match[1]
        wrong_source = (
            event["purpose"] != "val" or event.get("attempt_id") is not None or event.get("call_id") is not None
        )
        invalid_source = "Validation recovery requires a committed incomplete AHE selection evaluation"
        if wrong_source or event["run_id"] != self.archive.run_id or event["snapshot"] != self._ref(snapshot_id):
            raise ValueError(invalid_source)
        if metadata.get("complete") is not False or any(
            metadata.get(field) is not None for field in ("invocation", "imported_from", "recovered_from")
        ):
            raise ValueError(invalid_source)
        token = hashlib.sha256(repr((self.archive.run_id, destination)).encode()).hexdigest()
        if self.archive.evaluation(destination) is not None or any(
            (self.archive.directory / "evaluations" / token).glob("*.json")
        ):
            raise ValueError("Validation recovery destination already belongs to another request")
        self._verify_recovery_source(source, snapshot_id, split="val")
        return key, dict(destination=destination, snapshot_id=snapshot_id)

    def _verify_recovery_source(self, source, snapshot_id, *, split, attempt=None):
        from corsi.checkpoint.state import report_conditions
        from corsi.kernel.evaluation.managed import ManagedEvaluation

        label = "Train" if split == "train" else "Validation"
        recorder = EvaluationRecorder(self.archive)
        facts = recorder.load(source)
        if not facts or facts[-1]["kind"] != "report":
            raise ValueError(f"{label} recovery requires a committed terminal report")
        report = facts[-1]["report"]
        calls = ManagedEvaluation(self.executor, self.target, self.benchmark)
        evaluator = Evaluator(
            self.tasks,
            calls.target,
            calls.benchmark,
            recorder,
            prepared=self.benchmark["prepared"],
            primary_metric=self.config["primary_metric"],
            call_runner=calls,
        )
        if not report_conditions(evaluator, report, decode(self.config["evaluation_options"])):
            raise ValueError(f"{label} recovery conditions differ from the current evaluation")
        recorder.recovery_items(
            dict(
                run_id=self.archive.run_id,
                snapshot_id=snapshot_id,
                split=split,
                attempt_id=attempt,
                conditions=report["conditions"],
                conditions_id=report["conditions_id"],
                recovered_from=source,
            )
        )

    @event_operation
    @logged_run
    def evaluate_frozen_owned(self, root, *, initialization):
        """One existing Evaluator invocation; no Worker or search loop."""
        self.archive.reload()
        if self.config["max_attempts"] != 0:
            raise ValueError("Frozen evaluation requires max_attempts=0")
        mode = self.journal.get("run:mode")
        if mode is None:
            if self.journal.get("run") is not None or self.journal.get("run:finished") is not None:
                raise ValueError("Evolution cannot resume as frozen evaluation")
            self.journal.put("run:mode", "frozen_evaluation")
        elif mode != "frozen_evaluation":
            raise ValueError("Run mode conflict")
        identity = dict(
            config=self.config,
            root_id=root.snapshot_id,
            started_at=initialization["started_at"],
            deadline=initialization["deadline"],
        )
        saved = self.journal.get("run")
        if saved is None:
            self.journal.put("run", identity)
        elif saved != json.loads(json.dumps(identity)):
            raise ValueError("Frozen evaluation identity changed")
        self.deadline = identity["deadline"]
        if self.meter is not None:
            self.meter.restore(UsageRecorder(self.archive).facts())
        self.executor.reconcile()
        collect_usage(self.executor, self.archive, self.meter)
        report = self._evaluate("frozen-test", root.snapshot_id, "test", invocation="manual")
        final = dict(
            status="stopped",
            run_id=self.archive.run_id,
            reason="evaluation_only" if report["complete"] else "evaluation_incomplete",
            attempts=[],
            versions=[root.snapshot_id],
            selected_version=root.snapshot_id,
            usage=self.meter.summary() if self.meter else None,
        )
        previous = self.journal.get("run:finished")
        if previous is not None:
            return previous
        return self.journal.put("run:finished", final)

    @event_operation
    @logged_run
    def evaluate_owned(self, snapshot_id, split, *, evaluation_id, initialization):
        """Evaluate an explicitly requested version while the caller owns run.lock."""
        self.round_configuration.restore_latest()
        from corsi.compatibility import SPLITS

        split = SPLITS.get(split, split)
        if split not in ("train", "val", "test"):
            raise ValueError("Unknown evaluation split")
        if not isinstance(evaluation_id, str) or not evaluation_id.strip():
            raise ValueError("Evaluation ID must be nonempty")
        if (
            evaluation_id
            in (
                "baseline",
                "test-audit",
                "sealed-audit",
                "opro:initial-train",
            )
            or evaluation_id.startswith("attempt-")
            or _AHE_VALIDATION_DESTINATION.fullmatch(evaluation_id)
        ):
            raise ValueError("Evaluation ID is reserved for kernel evaluations")
        if not self.archive.query(kind="snapshot_recorded", snapshot=self._ref(snapshot_id)):
            raise ValueError("Snapshot is not recorded in this run")
        self.snapshots.load(snapshot_id)
        if not any(task.split == split for task in self.tasks):
            raise ValueError("No tasks in the requested split")
        final = self.journal.get("run:finished")
        if split == "test" and (final is None or snapshot_id not in final["versions"]):
            raise ValueError("Select a final eligible version after evolution finishes")
        key = manual_evaluation_key(evaluation_id)
        request = dict(evaluation_id=evaluation_id, snapshot_id=snapshot_id, split=split)
        previous = self.journal.get(key)
        if previous is not None and previous != request:
            raise ValueError("Evaluation identity conflict")
        if previous is None:
            token = hashlib.sha256(repr((self.archive.run_id, evaluation_id)).encode()).hexdigest()
            directory = self.archive.directory / "evaluations" / token
            if self.archive.evaluation(evaluation_id) is not None or (
                directory.exists() and any(directory.glob("*.json"))
            ):
                raise ValueError("Evaluation ID already belongs to another request")
            self.journal.put(key, request)
        recorder = EvaluationRecorder(self.archive, invocation="manual")
        facts = recorder.load(evaluation_id)
        if facts and facts[-1]["kind"] == "report":
            _require_evaluation_facility(facts[-1]["report"])
            emit("evaluation_reused", evaluation_id=evaluation_id)
            return facts[-1]["report"]
        initialized = self.journal.get("run")
        timeout = self.config["total_timeout"]
        self.deadline = (
            (initialized["started_at"] + timeout if timeout is not None else None)
            if initialized is not None
            else initialization["deadline"]
        )
        if self.meter is not None:
            self.meter.restore(UsageRecorder(self.archive).facts())
        self.executor.reconcile()
        collect_usage(self.executor, self.archive, self.meter)
        stop = self._stop()
        if stop and not facts:
            return dict(status="not_started", reason=stop, evaluation_id=evaluation_id)
        return self._evaluate(evaluation_id, snapshot_id, split, invocation="manual")

    def audit(self, snapshot_id, *, evaluation_id="test-audit", recover_from=None):
        """Explicit final-version audit; never feeds reports to evolution operators."""
        with (self.archive.directory / "run.lock").open("a+b") as lock:
            try:
                if not lock_descriptor(lock.fileno(), blocking=False):
                    raise BlockingIOError("Lock is held")
            except BlockingIOError:
                return dict(status="running", run_id=self.archive.run_id)
            return self.audit_owned(snapshot_id, evaluation_id=evaluation_id, recover_from=recover_from)

    @event_operation
    @logged_run
    def audit_owned(self, snapshot_id, *, evaluation_id="test-audit", recover_from=None):
        self.archive.reload()
        final = self.journal.get("run:finished")
        if final is None or snapshot_id not in final["versions"]:
            raise ValueError("Select a final eligible version after evolution finishes")
        if recover_from is not None:
            if snapshot_id != final.get("selected_version"):
                raise ValueError("Test recovery requires the selected version")
            self._require_audit_recovery(evaluation_id, recover_from, snapshot_id)
        initialized = self.journal.get("run")
        if initialized["config"] != json.loads(json.dumps(self.round_configuration.base_config)):
            raise ValueError("Run configuration or implementation identity changed")
        self.round_configuration.restore_latest()
        if self.meter is not None:
            self.meter.restore(UsageRecorder(self.archive).facts())
        # Test has its own evaluation timeout and shares model budgets,
        # but it does not spend time from the completed optimization.
        self.deadline = None
        try:
            facts = EvaluationRecorder(self.archive).load(evaluation_id)
            self.executor.reconcile()
            collect_usage(self.executor, self.archive, self.meter)
            options = (
                {}
                if recover_from is None
                else dict(
                    invocation="audit",
                    recover_from=recover_from,
                )
            )
            stop = self._stop()
            if stop and not facts:
                return dict(status="not_started", reason=stop)
            return self._evaluate(evaluation_id, snapshot_id, "test", **options)
        finally:
            self.deadline = initialized["deadline"]

    def _require_audit_recovery(self, evaluation_id, recover_from, snapshot_id):
        if any(not isinstance(val, str) or not val.strip() for val in (evaluation_id, recover_from)):
            raise ValueError("Test recovery requires nonempty evaluation IDs")
        if evaluation_id == recover_from:
            raise ValueError("Test recovery requires distinct evaluation IDs")
        source = self.archive.evaluation(recover_from)
        if source is None:
            raise ValueError("Test recovery requires a committed source Test audit")
        event = source["event"]
        metadata = event.get("metadata", {})
        wrong_source = (
            event["purpose"] != "test"
            or event["snapshot"] != self._ref(snapshot_id)
            or event.get("attempt_id") is not None
        )
        invalid_source = "Test recovery requires an incomplete Test audit of the selected version"
        if wrong_source:
            raise ValueError(invalid_source)
        if (
            metadata.get("complete") is not False
            or metadata.get("invocation") not in (None, "audit")
            or metadata.get("imported_from") is not None
        ):
            raise ValueError(invalid_source)
        destination = self.archive.evaluation(evaluation_id)
        if destination is not None and destination["event"].get("metadata", {}).get("recovered_from") != recover_from:
            raise ValueError("Evaluation ID already belongs to another request")

    def version_summaries(self, versions):
        """Read formal Validation summaries for the requested versions."""
        return self._versions(versions)

    def _versions(self, versions):
        from corsi.kernel.evaluation.facts import task_scores, validation_report

        metric = self.config["primary_metric"]
        conditions = self.formal_evaluation_conditions("val") if metric is not None else None
        results = []
        for order, snapshot_id in enumerate(versions):
            report = None if metric is None else validation_report(self, snapshot_id, conditions=conditions)
            score = report["metrics"][metric] if report is not None else None
            results.append(
                VersionSummary(
                    snapshot_id,
                    score,
                    order,
                    report["metrics"] if report and all(item["status"] == "graded" for item in report["items"]) else {},
                    report["conditions"]["metrics"] if report else {},
                    conditions_id(report["conditions"]) if report else None,
                    per_task=(task_scores(report, metric) if self.per_task_scores and report else {}),
                )
            )
        if self.trainer is not None:
            self._sync_promoted_models(results)
        return tuple(results)

    def cached_rollouts(self, parent_id, baseline):
        """Return reusable Train reports for the recorded parent and baseline."""
        return self._cached_rollouts(parent_id, baseline)

    def _pin_evaluated_snapshot(self, snapshot_id: str, evaluation_id: str) -> None:
        self.snapshots.pins.pin(
            "snapshot",
            snapshot_id,
            reason="evaluation",
            owner=evaluation_id,
            run_id=self.archive.run_id,
        )
        if self.trainer is not None:
            manifest = self.snapshots.load_manifest(snapshot_id)
            if "model/checkpoint_ref.json" in manifest.files:
                from corsi.contracts.model_rsi import ModelRef

                entry = manifest.files["model/checkpoint_ref.json"]
                ref = ModelRef.from_bytes(
                    self.snapshots.cas.read_bytes(entry.sha256, expected_size=entry.size, verify=True)
                )
                if ref.blob_sha256:
                    self._model_catalog().blob_store.pins.pin(
                        "blob",
                        ref.blob_sha256,
                        reason="evaluation",
                        owner=evaluation_id,
                        run_id=self.archive.run_id,
                    )

    def _model_catalog(self):
        from corsi.substrate.storage.blob_store import BlobStore, ModelCatalog

        trainer_cfg = (self.trainer or {}).get("config") or {}
        blob_dir = trainer_cfg.get("blob_store_dir") or str(self.archive.directory / "shared_blobs")
        catalog_path = ((self.trainer or {}).get("runtime") or {}).get("model_catalog_path") or str(
            self.archive.directory / "model_catalog.json"
        )
        run_id = self.archive.run_id
        return ModelCatalog(catalog_path, blob_store=BlobStore(blob_dir, run_id=run_id), run_id=run_id)

    def _ensure_model_catalog_seed(self, root):
        from corsi.contracts.model_rsi import ModelRef

        if "model/checkpoint_ref.json" in root.files:
            ref = ModelRef.from_bytes(root.files["model/checkpoint_ref.json"].content)
            self._model_catalog().register(ref, snapshot_id=root.snapshot_id, promoted=True)

    def _bind_candidate_model_snapshot(self, attempt, snapshot):
        from corsi.contracts.model_rsi import ModelRef

        if "model/checkpoint_ref.json" in snapshot.files:
            ref = ModelRef.from_bytes(snapshot.files["model/checkpoint_ref.json"].content)
            catalog = self._model_catalog()
            catalog.register(ref, snapshot_id=snapshot.snapshot_id, attempt_id=attempt)

    def _sync_promoted_models(self, version_summaries):
        catalog = self._model_catalog()
        for summary in version_summaries:
            catalog.mark_promoted(summary.snapshot_id, dict(summary.metrics or {}))

    def _trainer_configuration(self, attempt, stage, parent, execution_id):
        if self.trainer is None or stage not in ("diagnose", "optimize"):
            return None
        if self.meter is not None:
            self.meter.check_budget()
        trainer_spec = copy.deepcopy(self.trainer)
        runtime_cfg = dict(trainer_spec.get("runtime") or {})
        decontam_path = runtime_cfg.get("decontamination_index")
        if not decontam_path or not Path(decontam_path).is_file():
            from corsi.substrate.storage.decontaminate import DecontaminationGuard

            fallback_path = self.archive.directory / "preparation" / "decontamination.json"
            if not fallback_path.is_file():
                DecontaminationGuard.from_tasks(self.tasks).save(fallback_path)
            decontam_path = str(fallback_path)
            runtime_cfg["decontamination_index"] = decontam_path
        runtime_cfg.setdefault("directory", str(self.archive.directory))
        runtime_cfg.setdefault("run_id", self.archive.run_id)
        runtime_cfg.setdefault("checkpoint_root", str(self.archive.directory / "trainer_checkpoints"))
        runtime_cfg.setdefault("model_catalog_path", str(self.archive.directory / "model_catalog.json"))
        trainer_spec["runtime"] = runtime_cfg
        sealed_task_id_hashes = sorted(
            hashlib.sha256(t.task_id.encode("utf-8")).hexdigest()[:24] for t in self.tasks if t.split in ("val", "test")
        )
        budget = dict(self.config["budget"]) if self.config.get("budget") else {}
        return dict(
            stage=stage,
            receipt_root=str(self.archive.directory / "trainer_receipts"),
            trainer=trainer_spec,
            catalog_path=runtime_cfg["model_catalog_path"],
            blob_store_dir=(trainer_spec.get("config") or {}).get("blob_store_dir")
            or str(self.archive.directory / "shared_blobs"),
            decontamination_index=decontam_path,
            sealed_task_id_hashes=sealed_task_id_hashes,
            meter=budget,
            facts=UsageRecorder(self.archive).facts() if self.meter is not None else [],
            context=dict(
                run_id=self.archive.run_id,
                purpose="training_compute",
                stage="optimize",
                attempt_id=attempt,
                snapshot_id=parent.snapshot_id if parent is not None else None,
                scope_id=execution_id.rsplit(":", 1)[0],
            ),
        )

    def _cached_rollouts(self, parent_id, baseline):
        expected = {key: value for key, value in baseline["conditions"].items() if key != "tasks"}
        tasks = {task.task_id: task.content_id for task in self.tasks if task.split == "train"}
        cached = []
        for record in self.archive.query(purpose="train"):
            event = record["event"]
            if event.get("metadata", {}).get("invocation") == "manual":
                continue
            if event["snapshot"]["snapshot_id"] != parent_id or not event.get("metadata", {}).get("complete"):
                continue
            report = EvaluationRecorder(self.archive).load(event["evaluation_id"])[-1]["report"]
            conditions = report["conditions"]
            if {key: value for key, value in conditions.items() if key != "tasks"} != expected:
                continue
            if any(tasks.get(task) != content for task, content in conditions["tasks"]):
                continue
            cached.append(
                CachedRollout(
                    event["evaluation_id"],
                    parent_id,
                    tuple(task for task, _ in conditions["tasks"]),
                    operator_feedback(report),
                )
            )
        return tuple(cached)

    def change_history(self, history):
        inherited = self.journal.get("branch:state")
        previous_changes = inherited["changes"] if inherited else {}
        summaries = []
        for attempt in history:
            if not attempt.parent_id or not attempt.candidate_id:
                continue
            saved = self.journal.get(f"{attempt.attempt_id}:change-summary")
            if saved is None:
                saved = previous_changes.get(attempt.attempt_id)
            if saved is not None:
                summaries.append(decode(saved["value"]))
        return tuple(summaries)

    def _candidate_worker_config(self, stage, parent, model):
        if stage != "optimize" or parent is None or not isinstance(model, dict):
            return None
        client = model.get("client")
        client_cfg = client.get("config") if isinstance(client, dict) else None
        if not isinstance(client_cfg, dict) or client_cfg.get("source") != "candidate_snapshot":
            return None
        config = dict(
            snapshot_id=parent.snapshot_id,
            run_root=str(self.snapshots.run_root),
        )
        if client_cfg.get("worker_entry") is not None:
            config["entry"] = client_cfg["worker_entry"]
        return config

    def _model_configuration(self, attempt, stage, parent, execution_id, *, role=None):
        role = role or stage
        model = self.round_configuration.worker(role)
        guarded_model = (
            stage == "filter"
            and model is not None
            and role in self.operators
            and "model" in getattr(operator_class(self.operators[role]), "required_capabilities", ())
        )
        if (stage not in ("optimize", "diagnose") and not guarded_model) or model is None:
            return None
        self.meter.check_budget()
        budget = dict(self.config["budget"])
        context = dict(
            run_id=self.archive.run_id,
            purpose="worker_usage",
            stage=stage,
            attempt_id=attempt,
            snapshot_id=parent.snapshot_id if parent is not None else None,
            scope_id=execution_id,
        )
        candidate_worker = self._candidate_worker_config(stage, parent, model)
        if candidate_worker is not None:
            context["worker_snapshot_id"] = candidate_worker["snapshot_id"]
        result = dict(
            model=model,
            meter=budget,
            facts=UsageRecorder(self.archive).facts(),
            context=context,
        )
        if candidate_worker is not None:
            result["candidate_worker"] = candidate_worker
        return result

    def run_sandbox_hook(
        self,
        key,
        snapshot_id,
        entrypoint,
        payload,
        *,
        function_name="run",
        timeout=10.0,
        hook_runner=None,
    ):
        """Run a pure-function snapshot script inside an isolated sandbox, with journal replay."""
        if not isinstance(key, str) or not key or key.startswith("runtime:"):
            raise ValueError("Expected a nonempty logical hook key")
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            raise ValueError("Expected a valid snapshot_id for sandbox hook")
        identity = dict(
            kind="sandbox_hook",
            snapshot_id=snapshot_id,
            entrypoint=entrypoint,
            function_name=function_name,
            payload=payload,
        )
        self.journal.put(f"hook:{key}:identity", identity)
        saved = self.journal.get(f"hook:{key}:result")
        if saved is not None:
            emit("stage_reused", attempt_id=key, stage="sandbox_hook")
            return saved["value"]
        snapshot = self.snapshots.load(snapshot_id)
        files = {path: entry.content for path, entry in snapshot.files.items()}
        from corsi.substrate.sandbox.sandbox_hook import run_sandbox_hook as _default_hook_runner

        runner = hook_runner or getattr(self, "hook_runner", None) or _default_hook_runner
        result = runner(
            files,
            entrypoint,
            payload,
            function_name=function_name,
            timeout=timeout,
            run_id=self.archive.run_id,
            execution_id=f"{self.archive.run_id}:hook:{key}",
        )
        stored = self.journal.put(f"hook:{key}:result", dict(value=result))
        return stored["value"]

    def evaluate_ensemble(
        self,
        evaluation_id,
        aggregator_snapshot_id,
        member_eval_ids,
        split,
        *,
        attempt=None,
        task_ids=None,
        entrypoint="ensemble.py",
        function_name="ensemble",
        timeout=10.0,
        hook_runner=None,
    ):
        """Evaluate an evolved ensemble aggregator over archived first-order reports."""
        if not isinstance(evaluation_id, str) or not evaluation_id.strip():
            raise ValueError("Expected a nonempty evaluation_id for ensemble evaluation")
        if not member_eval_ids:
            raise ValueError("Ensemble evaluation requires at least one member evaluation")
        recorder = EvaluationRecorder(self.archive)
        existing = recorder.load(evaluation_id)
        if existing and existing[-1]["kind"] == "report":
            report = existing[-1]["report"]
            archived_members = sorted(m["evaluation_id"] for m in report.get("ensemble_members", ()))
            snapshot_mismatch = (
                report["snapshot_id"] != aggregator_snapshot_id
                or report["split"] != split
                or report.get("aggregator_snapshot_id") != aggregator_snapshot_id
            )
            task_mismatch = (
                task_ids is not None and set(task_ids) != {t[0] for t in report["conditions"]["tasks"]}
            )
            if snapshot_mismatch or archived_members != sorted(member_eval_ids) or task_mismatch:
                raise ValueError("Ensemble evaluation identity differs from archived report")
            return report
        member_reports = []
        for member_eval_id in member_eval_ids:
            member_facts = EvaluationRecorder(self.archive).load(member_eval_id)
            if not member_facts or member_facts[-1]["kind"] != "report":
                raise ValueError(f"Missing completed member evaluation: {member_eval_id}")
            member_reports.append(member_facts[-1]["report"])
        snapshot = self.snapshots.load(aggregator_snapshot_id)
        aggregator_files = {path: entry.content for path, entry in snapshot.files.items()}
        from corsi.kernel.evaluation.managed import construct
        from corsi.substrate.evaluation.ensemble import evaluate_ensemble as _evaluate_ensemble

        benchmark = construct(self.benchmark)
        prepared = decode(self.benchmark["prepared"])
        runner = hook_runner or getattr(self, "hook_runner", None)
        return _evaluate_ensemble(
            run_id=self.archive.run_id,
            evaluation_id=evaluation_id,
            aggregator_snapshot_id=aggregator_snapshot_id,
            aggregator_files=aggregator_files,
            member_reports=member_reports,
            tasks=self.tasks,
            benchmark=benchmark,
            prepared=prepared,
            save=recorder,
            split=split,
            attempt_id=attempt,
            task_ids=task_ids,
            entrypoint=entrypoint,
            function_name=function_name,
            primary_metric=self.config["primary_metric"],
            timeout=timeout,
            hook_runner=runner,
        )

    def experiences(self):
        """Return the current and inherited experience records for publication."""
        return self._experiences()

    def _experiences(self):
        if self.experience is None:
            return ()
        from corsi.kernel.state.experience import history

        inherited = self.journal.get("branch:state")
        return tuple(inherited["experiences"] if inherited else ()) + history(self)

    def snapshot_reference(self, snapshot_id):
        """Build the archive reference for a snapshot in this run."""
        return self._ref(snapshot_id)

    def _ref(self, snapshot_id):
        return dict(run_id=self.archive.run_id, snapshot_id=snapshot_id)

    def record_terminal(self, attempt, status, reason, *, parent=None, candidate=None, **fields):
        """Publish the terminal state and associated attempt evidence."""
        return self._terminal(attempt, status, reason, parent=parent, candidate=candidate, **fields)

    def _terminal(self, attempt, status, reason, *, parent=None, candidate=None, **fields):
        if parent is not None:
            fields["parent"] = self._ref(parent)
        if candidate is not None:
            fields["candidate"] = self._ref(candidate)
        if status == "failed":
            fields.update(stage=self.active_stage, failure_kind="operator")
            artifacts = []
            for ordinal in range(self.config["max_retries"] + 1):
                for fact in ("start", "execution"):
                    record = self.archive.get(f"runtime:{attempt}:{self.active_stage}:{fact}:{ordinal}")
                    if record is not None:
                        artifacts.extend(record["event"]["artifacts"])
            self.journal.event(
                f"{attempt}:{self.active_stage}:stage-failure",
                "stage_result",
                attempt_id=attempt,
                status="failed",
                reason=reason,
                artifacts=artifacts,
                **fields,
            )
        self.journal.event(
            f"{attempt}:terminal",
            "attempt_finished",
            attempt_id=attempt,
            status=status,
            reason=reason,
            **fields,
        )

    def finish_selected(self, reason, versions, selected, **extra):
        """Publish the run result with the selected version and finish reason."""
        return self._finish_selected(reason, versions, selected, **extra)

    def _finish_selected(self, reason, versions, selected, **extra):
        self.coordinator.require_idle()
        return self.journal.put(
            "run:finished",
            dict(
                status="stopped",
                run_id=self.archive.run_id,
                reason=reason,
                attempts=[
                    dict(
                        attempt_id=r["event"]["attempt_id"],
                        terminal=self.archive.attempt(r["event"]["attempt_id"])["terminal"],
                    )
                    for r in self.archive.query(kind="attempt_started")
                ],
                versions=versions,
                selected_version=selected,
                usage=self.meter.summary() if self.meter else None,
                **extra,
            ),
        )
