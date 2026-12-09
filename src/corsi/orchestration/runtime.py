# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Managed operator execution, durable state and version capabilities."""

import json
import math
from dataclasses import asdict, dataclass, replace
from functools import partial

from corsi.compatibility import renamed_keywords
from corsi.contracts.models import ArtifactRef
from corsi.contracts.validation import InvalidEvaluationResult, InvalidOperatorOutput
from corsi.kernel.execution.supervisor import ExecutionFailed, decode, encode
from corsi.substrate.metering.llm_meter import BudgetExhausted
from corsi.substrate.storage.run_events import event_operation
from corsi.substrate.storage.snapshot_store import ScopeViolation


@dataclass(frozen=True)
class CallResult:
    key: str
    value: object = None
    error: Exception | None = None

    @property
    def failed(self):
        return self.error is not None


@dataclass(frozen=True)
class BoundOperator:
    """A stage with substrate-owned input adaptation and output validation."""

    stage: str
    prepare: object
    validate: object
    complete: object = None
    role: str | None = None
    managed_inputs: bool = False
    scope_spec: dict | None = None
    complete_steps: object = None


def _identity(value):
    """Normalize mapping order without erasing tuple or model type identity."""
    encoded = encode(value)

    def normalize(item):
        if isinstance(item, list):
            return [normalize(v) for v in item]
        if isinstance(item, dict):
            if "$map" in item:
                return {
                    "$map": sorted(
                        [[k, normalize(v)] for k, v in item["$map"]],
                        key=lambda pair: json.dumps(pair[0], sort_keys=True),
                    )
                }
            return {k: normalize(v) for k, v in item.items()}
        return item

    return normalize(encoded)


_BUSINESS_FAILURES = (
    ExecutionFailed,
    InvalidOperatorOutput,
    InvalidEvaluationResult,
    ScopeViolation,
)


def _restore_failure(saved):
    if saved["category"] == "ExecutionFailed":
        return ExecutionFailed(decode(saved["result"]))
    if saved["category"] in ("ScopeViolation", "SurfaceViolation"):
        from corsi.substrate.storage.scope_guard import RuleMatch, ScopeViolationDetail

        details = tuple(
            ScopeViolationDetail(**dict(item, matched_rules=tuple(RuleMatch(**rule) for rule in item["matched_rules"])))
            for item in saved["violations"]
        )
        return ScopeViolation(saved["paths"], violations=details, unmanaged_paths=tuple(saved["unmanaged_paths"]))
    classes = {cls.__name__: cls for cls in _BUSINESS_FAILURES}
    return classes[saved["category"]](saved["reason"])


def _check_submission_key(kernel, key):
    if not kernel.runtime_schema_version:
        raise ValueError("Asynchronous submissions require a current run schema")
    if not isinstance(key, str) or not key or key.startswith("runtime:"):
        raise ValueError("Expected a nonempty logical submission key")


def _check_search_split(split):
    if split not in ("train", "val"):
        raise InvalidEvaluationResult("Test is sealed during orchestration")


def _call_context(kernel, key):
    import hashlib

    return dict(
        call_id=key,
        trace_id=hashlib.sha256(kernel.archive.run_id.encode()).hexdigest()[:32],
        span_id=hashlib.sha256(key.encode()).hexdigest()[:16],
    )


def _submit_bound_call(
    kernel, result_steps, operator, *, stage_input, key, adapt_inputs=None, settle_cancelled=False, run_state=None
):
    _check_submission_key(kernel, key)
    if not isinstance(operator, BoundOperator):
        raise TypeError("Expected a bound operator")
    return kernel.coordinator.submit(
        key,
        lambda: result_steps(
            operator, stage_input, key, adapt_inputs=adapt_inputs, cooperative=True, run_state=run_state
        ),
        context=_call_context(kernel, key),
        settle_cancelled=settle_cancelled,
    )


def _submit_evaluation(
    kernel, key, snapshot_id, split, attempt=None, task_ids=None, *, settle_cancelled=False, **options
):
    _check_search_split(split)
    _check_submission_key(kernel, key)

    def steps():
        report = yield from kernel.submitted_evaluation_steps(key, snapshot_id, split, attempt, task_ids, **options)
        return CallResult(key, value=report)

    return kernel.coordinator.submit(key, steps, context=_call_context(kernel, key), settle_cancelled=settle_cancelled)


class OrchestrationRuntime:
    def __init__(self, kernel):
        self._kernel = kernel
        self._searches = set()
        from .operators import OperatorBindings

        self.operators = OperatorBindings(kernel)

    @property
    def run_id(self):
        return self._kernel.archive.run_id

    @property
    def scope_spec(self):
        """Return the run Scope from which composite stages derive narrower scopes."""
        return self._kernel.scope.spec

    @event_operation
    def call(self, operator, *, stage_input, key, adapt_inputs=None, run_state=None):
        """Execute a bound operator with the stage data supplied as ``stage_input``.

        On resume, reuse a committed result with the same logical ``key``,
        operator binding, input, and input adapter.

        ``run_state``, for Optimize and Diagnose, is a handler for run state the
        orchestrator owns: the operator sends it JSON requests as
        ``ctx.run_state(request)`` while the call runs, to read or update that
        state. Requests are not part of the call's identity and are not replayed
        (``corsi.kernel.execution.run_state``).
        """
        return self._kernel.coordinator.run_calls(
            [
                lambda: self._call_steps(
                    operator, call_input=stage_input, key=key, adapt_inputs=adapt_inputs, run_state=run_state
                )
            ],
            contexts=[_call_context(self._kernel, key)],
        )[0]

    @event_operation
    def submit_call(self, operator, *, stage_input, key, adapt_inputs=None, run_state=None):
        """Queue a bound operator and return its in-process handle. ``run_state`` is as for ``call``."""
        return self._submit_call(
            operator, stage_input=stage_input, key=key, adapt_inputs=adapt_inputs, run_state=run_state
        )

    def _submit_call(self, operator, *, stage_input, key, adapt_inputs=None, settle_cancelled=False, run_state=None):
        return _submit_bound_call(
            self._kernel,
            self._result_steps,
            operator,
            stage_input=stage_input,
            key=key,
            adapt_inputs=adapt_inputs,
            settle_cancelled=settle_cancelled,
            run_state=run_state,
        )

    @event_operation
    def submit_evaluation(self, key, snapshot_id, split, attempt=None, task_ids=None, **options):
        """Queue a managed evaluation whose handle returns a CallResult."""
        return _submit_evaluation(self._kernel, key, snapshot_id, split, attempt, task_ids, **options)

    @event_operation
    def search(self, name, initial, *, run_state=None):
        """Open or recover a durable managed search stream.

        ``run_state``, when given, maps a call request's logical key to that call's
        ``run_state`` handler (as for ``call``), or to None. Handlers are not part
        of the stream's journal: a recovered stream asks for them again.
        """
        from .search import Search

        return Search(
            self,
            name,
            initial,
            kernel=self._kernel,
            open_streams=self._searches,
            submit_call=self._submit_call,
            submit_evaluation=partial(_submit_evaluation, self._kernel),
            run_state=run_state,
        )

    @event_operation
    def wait_any(self, handles):
        """Drive managed work and return the first finished handle in the given set."""
        return self._kernel.coordinator.wait_any(handles)

    def cancel(self, handle):
        """Request cancellation. Wait for the handle to observe its terminal state."""
        return self._kernel.coordinator.cancel(handle)

    def _call_steps(self, operator, *, call_input, key, adapt_inputs=None, cooperative=False, run_state=None):
        if not isinstance(key, str) or not key or key.startswith("runtime:"):
            raise ValueError("Expected a nonempty logical call key")
        with self._kernel.coordinator.logical_call("operator", key):
            return (
                yield from self._bound_call_steps(
                    operator,
                    call_input=call_input,
                    key=key,
                    adapt_inputs=adapt_inputs,
                    cooperative=cooperative,
                    run_state=run_state,
                )
            )

    def _bound_call_steps(self, operator, *, call_input, key, adapt_inputs, cooperative, run_state=None):
        if not isinstance(operator, BoundOperator):
            raise TypeError("Expected a bound operator")
        if run_state is not None and (not callable(run_state) or operator.stage not in ("optimize", "diagnose")):
            raise ValueError("run_state is a callable for Optimize or Diagnose calls")
        role = operator.role or operator.stage
        if "ctx" in call_input:
            call_input = dict(call_input, ctx=self._kernel.round_configuration.context(role, call_input["ctx"]))
        prepared = None if operator.managed_inputs else operator.prepare(call_input)
        attempt = call_input["attempt"] if prepared is None else prepared[0]
        if not self.started(attempt):
            raise ValueError("Attempt must be started before operator execution")
        role = operator.role or operator.stage
        if role not in self._kernel.operators:
            raise InvalidOperatorOutput(f"Operator stage is not bound: {role}")
        identity = dict(
            stage=operator.stage,
            role=role,
            input=_identity(call_input),
            implementation=self._kernel.config["operators"][role],
            **self._kernel.round_configuration.call_identity(role),
        )
        if operator.scope_spec is not None:
            identity["scope"] = _identity(operator.scope_spec)
        if operator.stage == "optimize" and isinstance(call_input, dict):
            worker = self._kernel.round_configuration.worker(role)
            client_cfg = (worker.get("client") or {}).get("config") if isinstance(worker, dict) else None
            if isinstance(client_cfg, dict) and client_cfg.get("source") == "candidate_snapshot":
                if call_input.get("parent") is not None:
                    identity["worker_snapshot_id"] = call_input["parent"]
                if client_cfg.get("worker_entry") is not None:
                    identity["worker_entry"] = client_cfg["worker_entry"]
        if adapt_inputs is not None:
            if prepared is not None:
                raise ValueError("Input adapters require managed inputs")
            identity["input_adapter"] = f"{adapt_inputs.__module__}.{adapt_inputs.__qualname__}"
        # Compare before result reuse: a key cannot silently alias different input.
        self._kernel.journal.put(f"call:{key}:identity", identity)
        self._kernel.journal.put(f"call:{key}:attempt", dict(attempt_id=attempt))
        terminal_key = f"call:{key}:terminal"
        terminal = self._kernel.journal.get(terminal_key) if self._kernel.runtime_schema_version else None
        if terminal is not None:
            self._record_call(operator, attempt, key, terminal)
            self._kernel.journal.event(
                f"reused:{key}",
                "recovery_recorded",
                action="reused",
                call_id=key,
                attempt_id=attempt,
                artifacts=self._kernel.archive.get(f"runtime:call:{key}:terminal")["event"]["artifacts"],
            )
            if terminal["status"] == "failed":
                raise _restore_failure(terminal["error"])
            return decode(terminal["value"])
        stop = self.stop_reason()
        if stop and self._kernel.journal.get(key) is None:
            settling = (
                self._kernel.coordinator.cancellation_requested()
                and self._kernel.journal.get(f"{key}:start:0") is not None
            )
            if not settling:
                raise BudgetExhausted(stop)
        try:
            self._kernel.active_stage = operator.stage
            if prepared is None:
                recorded_parent = self.parent(attempt)
                if call_input.get("parent") not in (None, recorded_parent) and recorded_parent is not None:
                    raise InvalidOperatorOutput("Input parent differs from the recorded attempt parent")
                bound = self._bind_inputs(operator.stage, call_input, key)
                if adapt_inputs is not None:
                    bound = dict(bound, ctx=replace(bound["ctx"], inputs=adapt_inputs(bound["ctx"].inputs)))
                prepared = operator.prepare(bound)
            _, args, parent = prepared
            value = yield from self._kernel.operator_steps(
                attempt,
                operator.stage,
                args,
                lambda value: operator.validate(value, call_input),
                parent=parent,
                call_key=key,
                role=role,
                scope_spec=operator.scope_spec,
                **({"run_state": run_state} if run_state is not None else {}),
            )
            if cooperative and operator.complete_steps is not None:
                value = yield from operator.complete_steps(value, call_input, key)
            elif operator.complete is not None:
                value = operator.complete(value, call_input, key)
        except _BUSINESS_FAILURES as exc:
            error = dict(category=type(exc).__name__, reason=str(exc))
            if isinstance(exc, ScopeViolation):
                error.update(
                    paths=list(exc.paths),
                    violations=[asdict(v) for v in exc.violations],
                    unmanaged_paths=list(exc.unmanaged_paths),
                )
            if isinstance(exc, ExecutionFailed):
                error["result"] = encode(exc.result)
            if self._kernel.runtime_schema_version:
                terminal = self._kernel.journal.put(terminal_key, dict(status="failed", error=error))
                self._record_call(operator, attempt, key, terminal)
            raise
        self._kernel.checkpoint("call:completed")
        if self._kernel.runtime_schema_version:
            terminal = self._kernel.journal.put(terminal_key, dict(status="completed", value=encode(value)))
            self._record_call(operator, attempt, key, terminal)
            self._kernel.checkpoint("call:committed")
        return value

    def _bind_inputs(self, stage, item, key):
        refs = item.get("artifacts", {})
        values = item.get("inputs", {})
        if not refs and not values:
            return item
        if values.keys() & refs.keys():
            raise InvalidOperatorOutput("Explicit and artifact inputs must have distinct names")
        sources = {
            "diagnose": {"rollout", "optimize", "gate"},
            "optimize": {"diagnose"},
            "filter": {"optimize"},
            "gate": {"optimize"},
        }
        merged = dict(values)
        for argument, ref in refs.items():
            if not isinstance(ref, ArtifactRef) or ref.call_key == key:
                raise InvalidOperatorOutput(f"Invalid artifact source for {argument}")
            source = self._kernel.journal.get(f"call:{ref.call_key}:identity")
            if source is None and stage == "diagnose":
                inherited = self._checkpoint_artifact(ref.call_key, ref.name)
                if inherited and inherited["stage"] in ("optimize", "gate"):
                    if inherited["stage"] != "gate" or inherited["train_feedback"]:
                        merged[argument] = inherited["value"]
                        continue
            if source is None or source["stage"] not in sources.get(stage, ()):
                raise InvalidOperatorOutput(f"Artifact source {ref.call_key} is not visible to {stage}")
            if source["stage"] == "gate":
                gate_input = decode(source["input"])
                if not gate_input.get("full_feedback") or gate_input["child_report"]["split"] != "train":
                    raise InvalidOperatorOutput(f"Gate source {ref.call_key} is not based on Train feedback")
            terminal = self._kernel.journal.get(f"call:{ref.call_key}:terminal")
            if terminal is None or terminal["status"] != "completed":
                raise InvalidOperatorOutput(f"Artifact source {ref.call_key} is not a committed successful call")
            source_value = decode(terminal["value"])
            if stage in ("filter", "gate"):
                target = item["mutation"]["snapshot_id"] if stage == "filter" else item["child_report"]["snapshot_id"]
                if source_value.get("snapshot_id") != target:
                    raise InvalidOperatorOutput(f"Artifact source {ref.call_key} belongs to a different candidate")
            merged[argument] = self.artifact(ref.call_key, ref.name, required=True)
        return dict(item, ctx=replace(item["ctx"], inputs=merged))

    def _record_call(self, operator, attempt, key, terminal):
        if self._kernel.archive.get(f"{key}:call-result") is not None:
            return
        import hashlib

        record = self._kernel.archive.get(f"runtime:call:{key}:terminal")
        artifacts = list(record["event"]["artifacts"])
        if terminal["status"] == "completed":
            published = self._artifact_record(key)
            if published is not None:
                artifacts.extend(published["event"]["artifacts"])
        fields = dict(
            call_id=key,
            attempt_id=attempt,
            status=terminal["status"],
            metadata=dict(stage=operator.stage, role=operator.role or operator.stage),
            artifacts=artifacts,
            trace_id=hashlib.sha256(self._kernel.archive.run_id.encode()).hexdigest()[:32],
            span_id=hashlib.sha256(key.encode()).hexdigest()[:16],
        )
        if terminal["status"] == "failed":
            fields.update(failure_kind="operator", reason=terminal["error"]["reason"])
        self._kernel.journal.event(f"{key}:call-result", "call_result", **fields)

    @event_operation
    def map(self, operator, *, inputs, keys, batch_key=None, max_concurrency=None):
        inputs, keys = tuple(inputs), tuple(keys)
        if len(inputs) != len(keys) or any(not isinstance(k, str) or not k or k.startswith("runtime:") for k in keys):
            raise ValueError("Batch inputs require one nonempty key each")
        if len(set(keys)) != len(keys):
            raise ValueError("Batch call keys must be unique")
        if not isinstance(operator, BoundOperator):
            raise TypeError("Expected a bound operator")
        if not self._kernel.runtime_schema_version and (batch_key is not None or max_concurrency not in (None, 1)):
            raise ValueError("Legacy run uses the original serial map format")
        if max_concurrency is not None and (type(max_concurrency) is not int or max_concurrency < 1):
            raise ValueError("max_concurrency must be a positive integer")
        if batch_key is None and self._kernel.runtime_schema_version:
            import hashlib

            batch_key = "map:" + hashlib.sha256(json.dumps(keys).encode()).hexdigest()
        if batch_key is not None:
            if not isinstance(batch_key, str) or not batch_key or batch_key.startswith("runtime:"):
                raise ValueError("Expected a nonempty batch key")
            role = operator.role or operator.stage
            self._kernel.journal.put(
                f"batch:{batch_key}:plan",
                dict(
                    schema_version=1,
                    keys=list(keys),
                    inputs=[_identity(item) for item in inputs],
                    stage=operator.stage,
                    role=role,
                    implementation=self._kernel.config["operators"][role],
                    aggregation="input_order",
                    concurrency=min(
                        self._kernel.coordinator.call_limit,
                        max_concurrency or self._kernel.coordinator.call_limit,
                    ),
                ),
            )
        factories = [
            lambda item=item, key=key: self._result_steps(operator, item, key)
            for item, key in zip(inputs, keys, strict=True)
        ]
        results = self._kernel.coordinator.run_calls(
            factories, limit=max_concurrency, contexts=[_call_context(self._kernel, key) for key in keys]
        )
        if self._kernel.runtime_schema_version:
            value = dict(
                keys=list(keys),
                statuses=["failed" if item.failed else "completed" for item in results],
            )
            previous = self._kernel.journal.get(f"batch:{batch_key}:result")
            if previous is None:
                self._kernel.journal.put(f"batch:{batch_key}:result", value)
            elif any(previous.get(k) != v for k, v in value.items()):
                raise ValueError("Batch result identity conflict")
        return results

    def _result_steps(self, operator, item, key, *, adapt_inputs=None, cooperative=False, run_state=None):
        try:
            value = yield from self._call_steps(
                operator,
                call_input=item,
                key=key,
                adapt_inputs=adapt_inputs,
                cooperative=cooperative,
                run_state=run_state,
            )
        except (
            ExecutionFailed,
            InvalidOperatorOutput,
            InvalidEvaluationResult,
            ScopeViolation,
        ) as exc:
            request = self._kernel.journal.get(f"call:{key}:attempt")
            artifacts = []
            for ordinal in range(self._kernel.config["max_retries"] + 1):
                for suffix in ("start", "execution"):
                    saved = self._kernel.archive.get(f"runtime:{key}:{suffix}:{ordinal}")
                    if saved is not None:
                        artifacts.extend(saved["event"]["artifacts"])
            if request is not None:
                self._kernel.journal.event(
                    f"{key}:call-failure",
                    "stage_result",
                    attempt_id=request["attempt_id"],
                    stage=operator.stage,
                    status="failed",
                    failure_kind="operator",
                    reason=str(exc),
                    artifacts=artifacts,
                    metadata=dict(call_schema_version=1, step_id=key, role=operator.role or operator.stage),
                )
            return CallResult(key, error=exc)
        else:
            return CallResult(key, value=value)

    def load_state(self, key):
        saved = self._kernel.journal.get(f"orchestration:{key}")
        return None if saved is None else decode(saved["value"])

    def save_state(self, *, key, value):
        saved = self._kernel.journal.put(f"orchestration:{key}", dict(value=encode(value)))
        return decode(saved["value"])

    @property
    def max_attempts(self):
        return self._kernel.config["max_attempts"]

    def begin_round(self, method, index):
        """Fix this entire round's component revisions before stop checks or dispatch."""
        self._kernel.round_configuration.begin(method, index)

    def rounds(self, method, start=0, *, divisor=1, limit="run"):
        """Read limits at each boundary so a queued extension can add rounds."""
        index = start
        while True:
            if not self._kernel.round_configuration.begin(
                method, index, limit=limit, divisor=divisor, check_limit=True
            ):
                return
            yield index
            index += 1

    def terminal(self, attempt):
        record = self._kernel.archive.get(f"{attempt}:terminal")
        return None if record is None else record["event"]

    def started(self, attempt):
        return self._kernel.archive.get(f"{attempt}:start") is not None

    def start(self, attempt, *, parent=None, evolution_round=None, control=False, round_number=None):
        fields = {}
        if evolution_round is not None or control:
            fields["metadata"] = dict(evolution_round=evolution_round, control=control)
        if round_number is not None:
            saved = self._kernel.archive.get(f"{attempt}:start")
            if saved is None or "round" in saved["event"].get("metadata", {}):
                fields.setdefault("metadata", {})["round"] = round_number
        if parent is not None:
            self.snapshot(parent)
            fields["parent"] = self._kernel.snapshot_reference(parent)
        self._kernel.journal.event(f"{attempt}:start", "attempt_started", attempt_id=attempt, **fields)

    def parent(self, attempt):
        started = self._kernel.archive.get(f"{attempt}:start")
        if started is not None and "parent" in started["event"]:
            return started["event"]["parent"]["snapshot_id"]
        selected = self._kernel.journal.get(f"{attempt}:parent")
        if selected is not None:
            return selected["snapshot_id"]
        legacy = self._kernel.journal.get(f"{attempt}:select")
        return None if legacy is None else getattr(decode(legacy["value"]), "parent_id", None)

    def register_parent(self, attempt, parent):
        if not self.started(attempt):
            raise ValueError("Attempt must start before recording its parent")
        if self.parent(attempt) not in (None, parent):
            raise ValueError("Attempt parent differs from its recorded parent")
        self.snapshot(parent)
        self._kernel.journal.put(f"{attempt}:parent", dict(snapshot_id=parent))

    def stop_reason(self):
        return self._kernel.stop_reason()

    def context(self, attempt, *, baseline=None):
        import hashlib

        from corsi.contracts.models import OperatorContext
        from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder

        kernel = self._kernel
        metric = kernel.config["primary_metric"]
        config = {}
        if metric is not None:
            if baseline is None:
                baseline = EvaluationRecorder(kernel.archive).load("baseline")[-1]["report"]
            if metric not in baseline["conditions"]["metrics"]:
                raise ValueError("Primary metric is not declared by Benchmark")
            config = dict(
                primary_metric=metric,
                direction=baseline["conditions"]["metrics"][metric]["direction"],
            )
        seed = int.from_bytes(
            hashlib.sha256(json.dumps([kernel.config["run_seed"], attempt]).encode()).digest()[:8],
            "big",
        )
        holdouts = set()
        for task in kernel.tasks:
            task_seed = task.public_input.get("seed")
            if task.split in ("val", "test") and type(task_seed) is int:
                holdouts.add(task_seed)
        heldout_seeds = sorted(holdouts)
        if heldout_seeds:
            config["forbidden_practice_seeds"] = json.dumps(heldout_seeds)
        return OperatorContext(
            call_id=attempt,
            config=dict(config, run_id=kernel.archive.run_id, seed=seed, step=int(attempt.split("-")[1])),
        )

    def versions(self, ids):
        return self._kernel.version_summaries(ids)

    def rollout_input(self, attempt, parent, ctx, *, key=None):
        from corsi.contracts.models import TrainTask
        from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder

        kernel = self._kernel
        baseline = EvaluationRecorder(kernel.archive).load("baseline")[-1]["report"]
        cache_key = f"{attempt}:rollout-cache" if key is None else f"{key}:rollout-cache"
        saved = kernel.journal.get(cache_key)
        if saved is None:
            cached = kernel.cached_rollouts(parent, baseline)
            saved = kernel.journal.put(cache_key, dict(value=encode(cached)))
        return dict(
            attempt=attempt,
            parent=parent,
            ctx=ctx,
            cached=decode(saved["value"]),
            tasks=tuple(TrainTask(t.task_id, json.dumps(t.public_input)) for t in kernel.tasks if t.split == "train"),
        )

    def record_candidate(
        self,
        attempt,
        parent,
        mutation,
        report,
        *,
        additional_sources=(),
        reference_evaluations=(),
    ):
        """Record one candidate generation and its declared provenance."""
        from corsi.substrate.storage.change_summary import summarize_change

        kernel = self._kernel
        candidate = mutation["snapshot_id"]
        self._record_generation(
            f"{attempt}:candidate",
            attempt,
            parent,
            candidate,
            additional_sources,
            reference_evaluations,
        )
        summary = summarize_change(
            kernel.snapshots.view(kernel.snapshots.load(parent), kernel.scope),
            kernel.snapshots.view(kernel.snapshots.load(candidate), kernel.scope),
            decode(mutation["diff"]),
            report["conditions"],
        )
        kernel.journal.put(f"{attempt}:change-summary", dict(value=encode(summary)))

    def _record_generation(self, key, attempt, parent, candidate, additional_sources, reference_evaluations=()):
        kernel = self._kernel
        if not self.started(attempt):
            raise InvalidOperatorOutput("Attempt must start before recording a generation")
        if self.parent(attempt) not in (None, parent) or self.snapshot(candidate).parent_id != parent:
            raise InvalidOperatorOutput("Generation edit base differs from the recorded parent")
        sources = [self._generation_source(source) for source in additional_sources]
        evidence = [dict(run_id=self.run_id, evaluation_id=key) for key in reference_evaluations]
        saved = kernel.archive.get(key)
        previous = saved["event"] if saved is not None else kernel.journal.get(f"event:{key}")
        fields = {}
        include_generation = previous is None or "generation" in previous
        if include_generation or sources or evidence:
            fields["generation"] = dict(
                edit_base=kernel.snapshot_reference(parent),
                additional_sources=sources,
                reference_evaluations=evidence,
            )
        snapshot = kernel.snapshot_reference(candidate)
        if previous is not None and (
            previous["snapshot"] != snapshot or previous.get("generation") != fields.get("generation")
        ):
            raise InvalidOperatorOutput("Candidate generation differs from its frozen record")
        if "generation" in fields:
            kernel.archive.validate_generation(attempt_id=attempt, snapshot=snapshot, **fields)
        kernel.journal.event(
            key,
            "snapshot_recorded",
            attempt_id=attempt,
            snapshot=snapshot,
            **fields,
        )

    def _generation_source(self, attempt):
        records = self._kernel.archive.query(kind="snapshot_recorded", attempt_id=attempt)
        if len(records) != 1:
            raise InvalidOperatorOutput("Source requires one recorded generation")
        return dict(attempt_id=attempt, snapshot=records[0]["event"]["snapshot"])

    def commit_candidate_decision(
        self,
        attempt,
        *,
        candidate_id,
        status,
        reason,
        candidate_evaluations,
        reference_evaluations=(),
        attachments=None,
        optimize_key=None,
    ):
        """Commit an algorithm verdict and its managed search evidence for one generation."""
        kernel = self._kernel
        key = f"{attempt}:optimize" if optimize_key is None else optimize_key
        terminal = kernel.journal.get(f"call:{key}:terminal")
        if (
            not terminal
            or terminal["status"] != "completed"
            or (decode(terminal["value"]).get("snapshot_id") != candidate_id)
        ):
            raise InvalidOperatorOutput("Search candidate differs from its committed Optimize")
        parent = self.snapshot(candidate_id).parent_id
        if parent is None or self.parent(attempt) not in (None, parent):
            raise InvalidOperatorOutput("Search candidate differs from its edit base")
        if not isinstance(reason, str) or not reason.strip():
            raise InvalidOperatorOutput("Search decision requires a reason")
        decision = dict(
            status=status,
            optimize_call=key,
            attachments={name: self._generation_source(source) for name, source in (attachments or {}).items()},
            candidate_evaluations=[dict(run_id=self.run_id, evaluation_id=ref) for ref in candidate_evaluations],
            reference_evaluations=[dict(run_id=self.run_id, evaluation_id=ref) for ref in reference_evaluations],
        )
        references = dict(parent=kernel.snapshot_reference(parent), candidate=kernel.snapshot_reference(candidate_id))
        frozen = self.terminal(attempt) or kernel.journal.get(f"event:{attempt}:terminal")
        if frozen is not None:
            expected = dict(**references, status="search_decided", reason=reason, search_decision=decision)
            if any(frozen.get(field) != value for field, value in expected.items()):
                raise InvalidOperatorOutput("Search decision differs from its frozen record")
        reports = kernel.archive.validate_search_decision(
            attempt_id=attempt,
            **references,
            search_decision=decision,
        )
        from corsi.contracts.validation import validate_formal_evaluation

        for report in reports:
            split = report["split"]
            tasks = [task[0] for task in report["conditions"]["tasks"]] if split == "train" else None
            try:
                conditions = kernel.formal_evaluation_conditions(split, task_ids=tasks)
            except ValueError as exc:
                raise InvalidEvaluationResult("Search evidence is outside the frozen task suite") from exc
            validate_formal_evaluation(report, snapshot_id=report["snapshot_id"], split=split, conditions=conditions)
        kernel.record_terminal(
            attempt,
            "search_decided",
            reason,
            parent=parent,
            candidate=candidate_id,
            search_decision=decision,
        )
        return self.terminal(attempt)

    def finish_candidate_search(self, reason, *, retained_attempts, selected_attempt, evaluation_id):
        """Publish an explicit search selection with candidate-side evidence."""
        retained_attempts = tuple(retained_attempts)
        selected = self.terminal(selected_attempt)
        versions = []
        for attempt in retained_attempts:
            terminal = self.terminal(attempt)
            if terminal is None or terminal["status"] != "search_decided":
                raise InvalidOperatorOutput("Search output requires committed candidate decisions")
            versions.append(terminal["candidate"]["snapshot_id"])
        if selected is None or selected["status"] != "search_decided":
            raise InvalidOperatorOutput("Selected attempt requires a committed search decision")
        snapshot = selected["candidate"]["snapshot_id"]
        if selected_attempt not in retained_attempts:
            raise InvalidOperatorOutput("Selected attempt must belong to the search output")
        reference = dict(run_id=self.run_id, evaluation_id=evaluation_id)
        if reference not in selected["search_decision"]["candidate_evaluations"]:
            raise InvalidEvaluationResult("Search selection requires evidence for the selected attempt")
        self._kernel.archive.validate_search_decision(
            attempt_id=selected_attempt,
            parent=selected["parent"],
            candidate=selected["candidate"],
            search_decision=selected["search_decision"],
        )
        return self._kernel.finish_selected(
            reason,
            list(dict.fromkeys(versions)),
            snapshot,
            selected_search=dict(attempt_id=selected_attempt, evaluation=reference),
        )

    def gate_reports(self, attempt, parent, candidate, *, parent_report=None, score_train=True):
        from corsi.contracts.validation import validate_gate_inputs
        from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder

        kernel = self._kernel
        kernel.active_stage = "gate"
        if score_train and kernel.config.get("candidate_train", False):
            kernel.evaluate(f"{attempt}:candidate-train", candidate, "train", attempt)
        if parent_report is None:
            parent_report = kernel.evaluate(f"{attempt}:parent-val", parent, "val", attempt)
        child_report = kernel.evaluate(f"{attempt}:candidate-val", candidate, "val", attempt)
        baseline = EvaluationRecorder(kernel.archive).load("baseline")[-1]["report"]
        if parent_report["conditions"] != baseline["conditions"]:
            raise ValueError("Validation configuration differs from the fixed baseline")
        return validate_gate_inputs(
            child_report,
            parent_report,
            candidate_id=candidate,
            parent_id=parent,
            conditions=parent_report["conditions"],
        )

    def finish_attempt(self, attempt, status, reason, **fields):
        if status not in ("no_change", "rejected_filter", "rejected_gate", "failed"):
            raise ValueError("Retained versions require a dedicated evidence check")
        registered = self.parent(attempt)
        if registered is not None:
            if fields.get("parent") not in (None, registered):
                raise ValueError("Attempt result differs from the recorded parent")
            fields["parent"] = registered
        return self._kernel.record_terminal(attempt, status, reason, **fields)

    def file_access(self, path):
        return self._kernel.scope.resolve(path)

    def _train_score(self, report, snapshot_id, baseline):
        conditions = self._kernel.formal_evaluation_conditions("train")
        if baseline["split"] != "train" or baseline["conditions"] != conditions:
            raise InvalidEvaluationResult("Train baseline differs from the formal conditions")
        _require_formal_report(self, report, snapshot_id, "train", conditions)
        metric = self.config["primary_metric"]
        score = report["metrics"].get(metric)
        if not report["complete"] or type(score) not in (int, float) or not math.isfinite(score):
            raise InvalidEvaluationResult("Train selection requires a complete finite primary metric")
        return score

    def record_train_candidate(self, attempt, parent, candidate, report, baseline):
        """Publish a screened candidate's complete comparable Train evidence."""
        self._train_score(report, candidate, baseline)
        guard = self._kernel.journal.get(f"{attempt}:filter")
        identity = self._kernel.journal.get(f"call:{attempt}:filter:identity")
        if identity is None or guard is None or not decode(guard["value"]).accepted:
            raise InvalidOperatorOutput("Train candidate requires a recorded passing Filter")
        checked = decode(identity["input"])
        if checked["mutation"]["snapshot_id"] != candidate or checked["parent"] != parent:
            raise InvalidEvaluationResult("Train evaluation differs from the screened candidate")
        if (
            self.parent(attempt) != parent
            or self.snapshot(candidate).parent_id != parent
            or report["attempt_id"] != attempt
        ):
            raise InvalidEvaluationResult("Train evaluation differs from the screened candidate")
        self._kernel.record_terminal(
            attempt,
            "evaluated",
            "Complete comparable Train evaluation",
            parent=parent,
            candidate=candidate,
            evaluation_refs=self.evaluation_refs([report]),
        )

    def retain_update(self, attempt, parent, candidate, reason, *, reports=(), decision=None):
        mutation = self._kernel.journal.get(f"{attempt}:optimize")
        guard = self._kernel.journal.get(f"{attempt}:filter")
        retention_error = "Learning update requires the recorded mutation and passing Filter"
        if mutation is None or decode(mutation["value"])["snapshot_id"] != candidate:
            raise ValueError(retention_error)
        if guard is None or not decode(guard["value"]).accepted or self.snapshot(candidate).parent_id != parent:
            raise ValueError(retention_error)
        guard_identity = self._kernel.journal.get(f"call:{attempt}:filter:identity")
        if guard_identity is None:
            raise ValueError("Learning update requires the recorded Filter input")
        guard_input = decode(guard_identity["input"])
        if guard_input["parent"] != parent or guard_input["mutation"]["snapshot_id"] != candidate:
            raise ValueError("Learning update differs from the checked candidate")
        if decision is not None:
            saved = self._kernel.journal.get(f"{attempt}:gate")
            identity = self._kernel.journal.get(f"call:{attempt}:gate:identity")
            if saved is None or decode(saved["value"]) != decision:
                raise ValueError("Learning update requires its recorded evaluation decision")
            if not decision.accepted or not _is_formal_gate_identity(identity) or len(reports) != 2:
                raise ValueError("Learning update requires its recorded evaluation decision")
            original = decode(identity["input"])
            evidence_error = "Learning update evidence differs from the recorded Train decision"
            conditions = self._kernel.formal_evaluation_conditions("train")
            _require_formal_report(self, reports[0], parent, "train", conditions)
            _require_formal_report(self, reports[1], candidate, "train", conditions)
            if _identity(original["parent_report"]) != _identity(reports[0]) or _identity(
                original["child_report"]
            ) != _identity(reports[1]):
                raise ValueError(evidence_error)
        elif reports:
            raise ValueError("Evaluation evidence requires a recorded decision")
        fields = dict(parent=parent, candidate=candidate)
        if reports:
            fields["evaluation_refs"] = self.evaluation_refs(reports)
        return self._kernel.record_terminal(attempt, "updated", reason, **fields)

    def conclude_gate(
        self,
        attempt,
        parent,
        candidate,
        decision,
        reports,
        *,
        accept,
        admission=False,
        publish=True,
        evolution_round=None,
    ):
        return self._conclude_gate(
            attempt,
            parent,
            candidate,
            decision,
            reports,
            accept=accept,
            admission=admission,
            publish=publish,
            evolution_round=evolution_round,
        )

    def conclude_group_gate(self, attempt, parent, candidate, decision, reports, *, accept, group_tasks):
        """Record a role Gate decision against the group's frozen seating tasks."""
        return self._conclude_gate(
            attempt, parent, candidate, decision, reports, accept=accept, group_tasks=group_tasks
        )

    def _conclude_gate(
        self,
        attempt,
        parent,
        candidate,
        decision,
        reports,
        *,
        accept,
        admission=False,
        publish=True,
        evolution_round=None,
        group_tasks=None,
    ):
        saved = self._kernel.journal.get(f"{attempt}:gate")
        identity = self._kernel.journal.get(f"call:{attempt}:gate:identity")
        if not _is_formal_gate_identity(identity):
            raise ValueError("Version decision requires formal Gate evidence")
        if saved is None or decode(saved["value"]) != decision:
            raise ValueError("Version decision requires recorded Gate evidence")
        if accept and not decision.accepted:
            raise ValueError("Acceptance requires a passing Gate decision")
        parent_report, child_report = reports
        conditions = self._kernel.formal_evaluation_conditions("val", tasks_override=group_tasks)
        _require_formal_report(self, parent_report, parent, "val", conditions)
        _require_formal_report(self, child_report, candidate, "val", conditions)
        recorded = decode(identity["input"])
        if _identity(recorded["parent_report"]) != _identity(parent_report) or _identity(
            recorded["child_report"]
        ) != _identity(child_report):
            raise ValueError("Version decision evidence differs from formal Gate input")
        if evolution_round is not None and (
            self.snapshot(candidate).parent_id != parent or self.parent(attempt) != parent
        ):
            raise ValueError("Gate candidate ancestry differs from the recorded parent")
        fields = dict(
            parent=parent,
            candidate=candidate,
            evaluation_refs=[
                dict(run_id=self._kernel.archive.run_id, evaluation_id=r["evaluation_id"]) for r in reports
            ],
        )
        if evolution_round is not None:
            fields["metadata"] = dict(evolution_round=evolution_round)
        status = ("admitted" if admission else "promoted") if accept else "rejected_gate"
        if not publish:
            return dict(attempt=attempt, status=status, reason=decision.reason, fields=fields)
        self._kernel.record_terminal(attempt, status, decision.reason, **fields)
        self._kernel.checkpoint("promotion:committed")
        return None

    def evolution_tree(self, *, committed_only=True):
        """Read public archive-derived ancestry for either serial or branching runs."""
        from corsi.kernel.state.candidates import CandidateTree

        final = self.load_record("run:finished") or {}
        evidence = final.get("selected_evaluation")
        selected_report = self.evaluation_report(evidence["evaluation_id"]) if evidence else None
        train_search = (
            selected_report["split"] == "train" if selected_report else self.load_record("opro:plan") is not None
        )
        return CandidateTree(self._kernel.archive).summary(
            primary_metric=self.config["primary_metric"],
            eligible_ids=final["versions"]
            if "selected_search" in final or (train_search and "selected_evaluation" in final)
            else self.version_state()["population"],
            committed_only=committed_only,
            score_split="train" if train_search else "val",
            score_conditions=selected_report.get("conditions_id") if selected_report else None,
            selected_evaluation=evidence["evaluation_id"] if evidence else None,
        )

    def commit_evolution_round(self, round_id, entries, *, attempts, selected):
        """Validate all branch decisions before atomically publishing their frontier.

        Intermediate terminals are durable but provisional. Only the final journal
        marker changes version_state; recovery can safely finish an interrupted commit.
        """
        key = f"evolution-round:{round_id}:commit"
        prepared, retained = [], []
        if len(set(attempts)) != len(attempts):
            raise ValueError("Duplicate round attempts")
        for row in entries:
            attempt = row["attempt"]
            if attempt not in attempts or any(p["attempt"] == attempt for p in prepared):
                raise ValueError("Decision does not belong to this round")
            mutation = self._kernel.journal.get(f"{attempt}:optimize")
            guard = self._kernel.journal.get(f"{attempt}:filter")
            identity = self._kernel.journal.get(f"call:{attempt}:filter:identity")
            retention_error = "Round retention requires its recorded mutation and passing Filter"
            if mutation is None or decode(mutation["value"])["snapshot_id"] != row["candidate"]:
                raise ValueError(retention_error)
            if guard is None or not decode(guard["value"]).accepted or identity is None:
                raise ValueError(retention_error)
            checked = decode(identity["input"])
            if checked["parent"] != row["parent"] or checked["mutation"]["snapshot_id"] != row["candidate"]:
                raise ValueError("Round candidate differs from its Filter input")
            prepared.append(
                self.conclude_gate(
                    attempt,
                    row["parent"],
                    row["candidate"],
                    row["decision"],
                    row["reports"],
                    accept=row["decision"].accepted,
                    admission=True,
                    publish=False,
                    evolution_round=round_id,
                )
            )
            if row["decision"].accepted:
                retained.append(row["candidate"])
        for attempt in attempts:
            start = self._kernel.archive.get(f"{attempt}:start")
            if start is None or start["event"].get("metadata", {}).get("evolution_round") != round_id:
                raise ValueError("Attempt has no matching round identity")
            if attempt not in {p["attempt"] for p in prepared}:
                terminal = self.terminal(attempt)
                terminal_statuses = ("failed", "no_change", "rejected_filter", "rejected_gate")
                if terminal is None or terminal["status"] not in terminal_statuses:
                    raise ValueError("Round contains an unfinished or unverified branch")
        if selected not in set(self.version_state()["population"]) | set(retained):
            raise ValueError("Selected version must belong to the retained frontier")
        for row in prepared:
            self._kernel.record_terminal(row["attempt"], row["status"], row["reason"], **row["fields"])
        result = self.record(
            key,
            dict(
                schema_version=1,
                round_id=round_id,
                attempts=list(attempts),
                retained=list(dict.fromkeys(retained)),
                selected=selected,
            ),
        )
        self.checkpoint("evolution:round-committed")
        return result

    def fail(self, attempt, reason):
        optimized = self._kernel.journal.get(f"{attempt}:optimize")
        self._kernel.record_terminal(
            attempt,
            "failed",
            reason,
            parent=self.parent(attempt),
            candidate=decode(optimized["value"])["snapshot_id"] if optimized else None,
        )

    @renamed_keywords(parent_gate_evaluation="parent_val_evaluation")
    def record_experience(self, event, *, parent_val_evaluation=None, respect_run_stop=False):
        if self._kernel.experience is not None:
            from corsi.kernel.state.experience import project, record_terminal

            record_terminal(
                self._kernel,
                event,
                parent_val_evaluation=parent_val_evaluation,
                respect_run_stop=respect_run_stop,
            )
            project(self._kernel)

    def finish(self, reason, versions):
        metric = self.config["primary_metric"]
        if not versions or metric is None:
            return self.finish_selected(reason, versions, None)
        conditions = self._kernel.formal_evaluation_conditions("val")
        sign = -1 if conditions["metrics"][metric]["direction"] == "maximize" else 1
        selected = min(
            self.versions(versions),
            key=lambda v: (sign * v.val_score, -v.accepted_order, v.snapshot_id),
        ).snapshot_id
        report = self.validation_report(selected)
        return self.finish_selected(reason, versions, selected, selected_evaluation=report["evaluation_id"])

    @property
    def config(self):
        return self._kernel.config

    @property
    def tasks(self):
        return tuple(task for task in self._kernel.tasks if task.split != "test")

    def metric_calls(self):
        from corsi.kernel.evaluation.facts import metric_calls

        return metric_calls(self._kernel)

    def validation_report(self, snapshot_id):
        from corsi.kernel.evaluation.facts import validation_report

        return validation_report(self._kernel, snapshot_id)

    def snapshot(self, snapshot_id):
        return self._kernel.snapshots.load(snapshot_id)

    def record(self, key, value):
        return self._kernel.journal.put(key, value)

    def _require_retained(self, snapshot_id):
        initialized = self._kernel.journal.get("run")
        root = None if initialized is None else initialized["root_id"]
        retained = set(self.version_state()["population"])
        if snapshot_id != root and snapshot_id not in retained:
            raise ValueError("Version must have a recorded retention decision")

    def promote(self, snapshot_id, *, key):
        from corsi.kernel.state.versions import promote

        self._require_retained(snapshot_id)
        promote(self._kernel, snapshot_id, key)

    def load_record(self, key):
        return self._kernel.journal.get(key)

    def result(self, key):
        return decode(self._kernel.journal.get(key)["value"])

    def inherit(self, attempt, source, stages):
        for stage in stages:
            saved = self._kernel.journal.get(f"{source}:{stage}")
            self._kernel.journal.put(f"{attempt}:{stage}", saved)
            self._kernel.record_stage(attempt, stage, decode(saved["value"]))

    def view(self, snapshot_id):
        return self._kernel.snapshots.view(self.snapshot(snapshot_id), self._kernel.scope)

    @property
    def planning_run_id(self):
        saved = self._kernel.journal.get("branch:state")
        return saved["planning_run_id"] if saved else self.run_id

    def commit_round(self, method, index, state, snapshots, *, baseline="baseline"):
        from corsi.checkpoint.state import publish

        return publish(self._kernel, method, index, state, snapshots, baseline=baseline)

    def import_round(self, method, *, rescore=None):
        from corsi.checkpoint.state import imported

        start, state = imported(self._kernel, method)
        if state and rescore:
            plan = self._kernel.journal.get("branch:import")
            pending = set(plan["reevaluate"])
            baseline = self.evaluation_report("baseline")["snapshot_id"] if pending else None
            for snapshot_id in dict.fromkeys(state[rescore]):
                if snapshot_id not in pending or snapshot_id == baseline:
                    continue
                report = self.evaluate(f"branch:val:{snapshot_id}", snapshot_id, "val")
                if not report["complete"]:
                    raise InvalidEvaluationResult("Inherited version requires complete Validation")
        return start, state

    def inherited_metric_calls(self):
        saved = self._kernel.journal.get("branch:state")
        return saved["metric_calls"] if saved else 0

    def checkpoint(self, label):
        self._kernel.checkpoint(label)

    @event_operation
    def execute_showcase(self, key, snapshot_id, task):
        from corsi.run.game_showcase import execute_managed

        return execute_managed(self._kernel, key, snapshot_id, task)

    @event_operation
    def evaluate(self, key, snapshot_id, split, attempt=None, task_ids=None, **options):
        _check_search_split(split)
        return self._kernel.evaluate(key, snapshot_id, split, attempt, task_ids, **options)

    @event_operation
    def evaluate_many(self, requests, *, parallelism):
        """Evaluate independent snapshots under one shared rollout capacity.

        Each request uses evaluate's identity fields (evaluation_id, snapshot_id,
        split, optional attempt/tasks_override). Existing reports/items are reused.
        """
        requests = tuple(requests)
        for request in requests:
            _check_search_split(request["split"])
        return self._kernel.evaluate_many(requests, parallelism=parallelism)

    @event_operation
    def run_sandbox_hook(self, key, snapshot_id, entrypoint, payload, *, function_name="run", timeout=10.0):
        """Execute a snapshot pure-function hook inside an isolated sandbox."""
        return self._kernel.run_sandbox_hook(
            key,
            snapshot_id,
            entrypoint,
            payload,
            function_name=function_name,
            timeout=timeout,
        )

    @event_operation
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
    ):
        """Run second-order multi-snapshot ensemble evaluation on Train or Validation."""
        _check_search_split(split)
        return self._kernel.evaluate_ensemble(
            evaluation_id,
            aggregator_snapshot_id,
            member_eval_ids,
            split,
            attempt=attempt,
            task_ids=task_ids,
            entrypoint=entrypoint,
            function_name=function_name,
            timeout=timeout,
        )

    def accepted_versions(self):
        return [ref["snapshot_id"] for ref in self._kernel.archive.accepted_versions()]

    def require_recorded_report(self, report):
        from corsi.substrate.evaluation.evaluation_records import (
            EvaluationRecorder,
            manual_evaluation_key,
            verified_managed_report,
        )

        key = manual_evaluation_key(report["evaluation_id"])
        if self._kernel.archive.get(f"runtime:{key}") is not None:
            raise InvalidEvaluationResult("Manual evaluation is not evolution decision evidence")
        recorder = EvaluationRecorder(self._kernel.archive)
        records = recorder.load(report["evaluation_id"])
        event = self._kernel.archive.evaluation(report["evaluation_id"])
        if event is not None and event["event"].get("metadata", {}).get("invocation") == "manual":
            raise InvalidEvaluationResult("Manual evaluation is not evolution decision evidence")
        if not records or records[-1].get("kind") != "report" or _identity(records[-1]["report"]) != _identity(report):
            raise InvalidEvaluationResult("Decision evidence must match a recorded evaluation")
        if (
            event is None
            or recorder.artifacts[-1] not in event["event"]["artifacts"]
            or recorder.artifacts[-1]["path"] != event["event"].get("metadata", {}).get("report_path")
        ):
            raise InvalidEvaluationResult("Decision evidence must match a recorded evaluation")
        indexed = event["event"]
        if not indexed.get("metadata", {}).get("imported_from"):
            verified_managed_report(self._kernel.archive, indexed)

    def evaluation_report(self, evaluation_id):
        from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder

        records = EvaluationRecorder(self._kernel.archive).load(evaluation_id)
        if not records or records[-1]["kind"] != "report":
            raise InvalidEvaluationResult(f"No completed evaluation report: {evaluation_id}")
        report = records[-1]["report"]
        _check_search_split(report["split"])
        return report

    def _artifact_record(self, call_key):
        kernel = self._kernel
        for ordinal in reversed(range(kernel.config["max_retries"] + 1)):
            execution = kernel.journal.get(f"{call_key}:execution:{ordinal}")
            if execution is not None and execution["status"] == "completed":
                return kernel.archive.get(f"{call_key}:artifacts:{ordinal}")
        return None

    def _checkpoint_artifact(self, call_key, name):
        inherited = self._kernel.journal.get("branch:state")
        if inherited:
            evidence = decode(inherited["state"]).get("evidence", {})
            return evidence.get(f"{call_key}/{name}")
        return None

    def checkpoint_artifact(self, call_key, name):
        inherited = self._checkpoint_artifact(call_key, name)
        if inherited is not None:
            return inherited
        source = self._kernel.journal.get(f"call:{call_key}:identity")
        terminal = self._kernel.journal.get(f"call:{call_key}:terminal")
        if terminal is None or terminal["status"] != "completed":
            raise InvalidOperatorOutput(f"Artifact source {call_key} is not a committed successful call")
        inputs = decode(source["input"])
        return dict(
            stage=source["stage"],
            train_feedback=bool(inputs.get("full_feedback") and inputs["child_report"]["split"] == "train"),
            value=self.artifact(call_key, name, required=True),
        )

    def artifact(self, call_key, name, *, max_bytes=None, required=False, allow_rejected=False):
        import hashlib
        from pathlib import Path

        from corsi.substrate.storage._archive_storage import read_regular

        kernel = self._kernel
        inherited = self._checkpoint_artifact(call_key, name)
        if inherited is not None:
            artifact = inherited["value"]
            if max_bytes is not None and len(json.dumps(artifact).encode()) > max_bytes:
                raise InvalidOperatorOutput(f"Artifact exceeds size limit: {call_key}/{name}")
            return artifact
        if kernel.journal.get(call_key) is None:
            identity = kernel.journal.get(f"call:{call_key}:identity")
            terminal = kernel.journal.get(f"call:{call_key}:terminal")
            if not (
                allow_rejected
                and identity is not None
                and identity["stage"] == "diagnose"
                and terminal is not None
                and terminal["status"] == "failed"
                and terminal["error"]["category"] == "InvalidOperatorOutput"
            ):
                raise InvalidOperatorOutput(f"Artifact source {call_key} has not been committed")
        record = self._artifact_record(call_key)
        for ref in record["event"]["artifacts"] if record is not None else ():
            if Path(ref["path"]).name != name + ".json":
                continue
            try:
                content = read_regular(kernel.archive.directory, ref["path"])
            except (OSError, ValueError) as exc:
                raise InvalidOperatorOutput(f"Artifact cannot be read: {call_key}/{name}") from exc
            if hashlib.sha256(content).hexdigest() != ref["sha256"]:
                raise InvalidOperatorOutput(f"Artifact integrity mismatch: {call_key}/{name}")
            if max_bytes is not None and len(content) > max_bytes:
                raise InvalidOperatorOutput(f"Artifact exceeds size limit: {call_key}/{name}")
            return json.loads(content)
        if required:
            raise InvalidOperatorOutput(f"Required artifact missing: {call_key}/{name}")
        return None

    def activate(self, snapshot_id, *, key):
        from corsi.kernel.state.versions import activate

        self._require_retained(snapshot_id)
        activate(self._kernel, snapshot_id, key)

    def version_state(self):
        from corsi.kernel.state.versions import version_state

        return version_state(self._kernel.archive)

    def finish_selected(self, reason, versions, selected, *, selected_evaluation=None, **fields):
        """Publish a retained selection with optional full Validation evidence."""
        if "selected_search" in fields:
            raise ValueError("Search selection requires finish_candidate_search")
        if selected is not None and selected not in versions:
            raise ValueError("Final selection must belong to the retained output versions")
        for snapshot_id in versions:
            self._require_retained(snapshot_id)
        if selected_evaluation is not None:
            fields["selected_evaluation"] = _selection_evidence(self, self._kernel, selected, selected_evaluation)
        return self._kernel.finish_selected(reason, versions, selected, **fields)

    def finish_train_search(self, reason, evaluation_ids):
        "Select a version using the baseline and screened Train evaluations in submission order."
        baseline = self.evaluation_report(evaluation_ids[0])
        root = self._kernel.journal.get("run")["root_id"]
        metric = self.config["primary_metric"]
        direction = baseline["conditions"]["metrics"][metric]["direction"]
        sign = 1 if direction == "maximize" else -1
        versions = [root]
        best_score = self._train_score(baseline, root, baseline)
        selected, evidence = root, baseline
        for evaluation_id in evaluation_ids[1:]:
            report = self.evaluation_report(evaluation_id)
            candidate = report["snapshot_id"]
            score = self._train_score(report, candidate, baseline)
            attempt = report["attempt_id"]
            event = self.terminal(attempt)
            if event is None or self.evaluation_refs([report]) != event.get("evaluation_refs"):
                # Imported checkpoints preserve evaluations and the validated source round state.
                branch = self.load_record("branch:state")
                row = self._kernel.archive.evaluation(evaluation_id)
                imported = row["event"].get("metadata", {}).get("imported_from")
                if branch is None or not imported:
                    raise InvalidEvaluationResult("Final Train candidate requires recorded screening")
            elif event["status"] != "evaluated" or event["candidate"]["snapshot_id"] != candidate:
                raise InvalidEvaluationResult("Final Train evidence differs from screened candidate")
            versions.append(candidate)
            if sign * score > sign * best_score:
                best_score, selected, evidence = score, candidate, report
        return self._kernel.finish_selected(
            reason, versions, selected, selected_evaluation=self.evaluation_refs([evidence])[0]
        )

    def evaluation_refs(self, reports):
        return [dict(run_id=self._kernel.archive.run_id, evaluation_id=r["evaluation_id"]) for r in reports]

    def record_result(self, attempt, stage, result):
        self._kernel.journal.put(f"{attempt}:{stage}", dict(value=encode(result)))
        self._kernel.record_stage(attempt, stage, result)

    def validate_group_candidate(self, parent, candidate, role):
        from corsi.contracts.models import FileAccess, ScopeSpec
        from corsi.substrate.storage.scope_guard import ScopeGuard

        guard = ScopeGuard(ScopeSpec(editable_globs=tuple(role["editable"])))
        before, after = self.view(parent).files, self.view(candidate).files
        changed = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
        if any(guard.resolve(p) != FileAccess.EDITABLE for p in changed):
            raise InvalidOperatorOutput("Group candidate edited another role or task context")

    def commit_group(self, key, parent, roles, attempts):
        """Compose only formally retained role proposals, using the normal snapshot store."""
        kernel = self._kernel
        identity = dict(parent=parent, roles=roles, attempts=attempts)
        self.record(key + ":composition-input", identity)
        saved = self.load_record(key + ":composition")
        if saved is not None:
            return saved["snapshot_id"]
        chosen, sources, owners = [], [], {}
        before = self.view(parent).files
        for role, attempt in zip(roles, attempts, strict=True):
            event = self.terminal(attempt)
            if event is None:
                raise ValueError("Cannot commit an unfinished group round")
            if event["status"] != "promoted":
                continue
            if event["parent"]["snapshot_id"] != parent:
                raise ValueError("Group role decision has a different frozen parent")
            candidate = event["candidate"]["snapshot_id"]
            self._require_retained(candidate)
            self.validate_group_candidate(parent, candidate, role)
            after = self.view(candidate).files
            for path in before.keys() | after.keys():
                if before.get(path) == after.get(path):
                    continue
                if path in owners:
                    raise InvalidOperatorOutput("Accepted group roles have conflicting writes")
                owners[path] = role["id"]
            chosen.append(candidate)
            sources.append(attempt)
        snapshot = self.snapshot(parent)
        with kernel.snapshots.edit(snapshot, kernel.scope) as workspace:
            for candidate in chosen:
                after = self.view(candidate).files
                for path in before.keys() | after.keys():
                    if before.get(path) == after.get(path):
                        continue
                    if path in after:
                        workspace.write_bytes(path, after[path])
                    else:
                        workspace.delete(path)
            result = kernel.snapshots.create_candidate(
                snapshot,
                workspace,
                validate=kernel.validate_candidate_resources if kernel.validate_candidate else None,
            )
        composed = parent if result.snapshot is None else result.snapshot.snapshot_id
        if composed != parent:
            attempt = key + "-commit"
            self.start(attempt)
            snapshot_key = f"{attempt}:snapshot"
            saved_event = kernel.archive.get(snapshot_key)
            previous = saved_event["event"] if saved_event else kernel.journal.get(f"event:{snapshot_key}")
            if previous is not None and "generation" not in previous:
                sources = []
            self._record_generation(snapshot_key, attempt, parent, composed, sources)
            # A retained composition is not a newly scored global winner.
            kernel.record_terminal(
                attempt,
                "updated",
                "Composed independently accepted group roles",
                parent=parent,
                candidate=composed,
            )
        self.record(key + ":composition", dict(snapshot_id=composed, accepted=chosen, owners=owners))
        self.checkpoint("group:lineup-committed")
        return composed


def _require_formal_report(runtime, report, snapshot_id, split, conditions):
    from corsi.contracts.validation import validate_formal_evaluation

    validate_formal_evaluation(report, snapshot_id=snapshot_id, split=split, conditions=conditions)
    runtime.require_recorded_report(report)


def _selection_evidence(runtime, kernel, selected, evaluation_id):
    if selected is None:
        raise InvalidEvaluationResult("Selection evidence requires a selected candidate")
    report = runtime.evaluation_report(evaluation_id)
    conditions = kernel.formal_evaluation_conditions("val")
    _require_formal_report(runtime, report, selected, "val", conditions)
    return runtime.evaluation_refs([report])[0]


def _is_formal_gate_identity(identity: dict | None) -> bool:
    if identity is None or identity.get("stage") != "gate":
        return False
    role = identity.get("role")
    return role == "gate" or (isinstance(role, str) and role.startswith("stage.") and role.endswith(".gate"))


class ScopedRuntime:
    """Stage-isolated runtime view with narrowed Scope, stage OperatorBindings and namespaced keys."""

    def __init__(
        self,
        base_runtime: OrchestrationRuntime,
        *,
        stage_id: str,
        cycle_index: int,
        phase: str,
        base_attempt: int,
        stage_max_attempts: int,
        global_remaining_attempts: int | None = None,
        early_stop_stall: int | None = None,
        role_map: dict[str, str] | None = None,
        scope_spec=None,
        initial_run_root: str | None = None,
        coevolution_handoff: dict | None = None,
        step_index: int | None = None,
    ):
        from .operators import OperatorBindings

        self._base = base_runtime
        self._kernel = base_runtime.operators.kernel
        self.stage_id = stage_id
        self.cycle_index = cycle_index
        self.phase = phase
        self._base_attempt = base_attempt
        self._stage_max_attempts = stage_max_attempts
        self._global_remaining = global_remaining_attempts
        self._early_stop_stall = early_stop_stall
        self._initial_run_root = initial_run_root
        self._coevolution_handoff = dict(coevolution_handoff) if coevolution_handoff else None
        self.step_index = step_index
        self._prefix = (
            f"s{step_index}:c{cycle_index}:{stage_id}" if step_index is not None else f"c{cycle_index}:{stage_id}"
        )
        self._attempt_tag = f"-c{cycle_index}-{stage_id}"
        self.operators = OperatorBindings(self._kernel, role_map=role_map, scope_spec=scope_spec)

        self._observed_attempts: set[str] = set()
        self.executed_attempts = 0
        self.promoted_count = 0
        self.stall_rounds = 0
        self.filter_reject_count = 0
        self.gate_reject_count = 0
        self.qualified_attempts: list[str] = []
        self.last_diagnosis = None
        self.last_rollout_report = None

    @property
    def run_id(self):
        return self._base.run_id

    @property
    def config(self):
        return self._base.config

    @property
    def tasks(self):
        return self._base.tasks

    @property
    def max_attempts(self) -> int:
        if self._global_remaining is None:
            return self._stage_max_attempts
        return min(self._stage_max_attempts, max(0, self._global_remaining))

    def rounds(self, method, start=0, *, divisor=1, limit="run"):
        # Each sub-orchestrator owns its local iteration budget.
        ceiling = self.max_attempts // divisor
        if isinstance(limit, int):
            ceiling = min(ceiling, limit)
        yield from range(start, ceiling)

    def _qualify_attempt(self, attempt: str) -> str:
        if not isinstance(attempt, str) or not attempt.startswith("attempt-"):
            return attempt
        if attempt.endswith(self._attempt_tag):
            return attempt
        parts = attempt.split("-", 2)
        local_idx = int(parts[1])
        suffix = f"-{parts[2]}" if len(parts) > 2 else ""
        return f"attempt-{self._base_attempt + local_idx}{suffix}{self._attempt_tag}"

    def _qualify_key(self, key: str) -> str:
        if key.startswith("attempt-") and ":" in key:
            att, rest = key.split(":", 1)
            return f"{self._qualify_attempt(att)}:{rest}"
        if key.startswith(f"{self._prefix}:"):
            return key
        return f"{self._prefix}:{key}"

    def _qualify_input(self, item: dict) -> dict:
        out = dict(item)
        if "attempt" in out and isinstance(out["attempt"], str):
            out["attempt"] = self._qualify_attempt(out["attempt"])
        if "evaluation_attempt" in out and isinstance(out["evaluation_attempt"], str):
            out["evaluation_attempt"] = self._qualify_attempt(out["evaluation_attempt"])
        if "artifacts" in out and isinstance(out["artifacts"], dict):
            qualified_refs = {}
            for name, ref in out["artifacts"].items():
                if isinstance(ref, ArtifactRef):
                    qualified_refs[name] = ArtifactRef(self._qualify_key(ref.call_key), ref.name)
                else:
                    qualified_refs[name] = ref
            out["artifacts"] = qualified_refs
        return out

    def _observe_terminal(self, qualified_attempt: str, status: str) -> None:
        if qualified_attempt in self._observed_attempts:
            return
        self._observed_attempts.add(qualified_attempt)
        self.qualified_attempts.append(qualified_attempt)
        self.executed_attempts += 1
        if status in ("promoted", "admitted", "updated"):
            self.promoted_count += 1
            self.stall_rounds = 0
        else:
            self.stall_rounds += 1
            if status == "rejected_filter":
                self.filter_reject_count += 1
            elif status == "rejected_gate":
                self.gate_reject_count += 1

    def _prior_validation(self, key, snapshot_id):
        """Reuse only the run baseline or the child evidence of a committed promotion."""
        from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder

        reference_key = f"{key}-reference"
        saved = self._base.load_record(reference_key)
        baseline = self._base.evaluation_report("baseline")
        if saved is not None:
            report = self._base.evaluation_report(saved["evaluation_id"])
        else:
            # Resume an older independent evaluation, even if only its plan was written.
            if EvaluationRecorder(self._kernel.archive).load(key):
                return None
            report = self._promotion_report(snapshot_id, baseline)
        if report is None:
            return None
        if (report["snapshot_id"], report["split"], report["complete"], report["conditions"]) != (
            snapshot_id,
            "val",
            True,
            baseline["conditions"],
        ):
            if saved is not None:
                raise ValueError("Evaluation identity conflicts with its persisted reference")
            return None
        self._base.record(reference_key, dict(evaluation_id=report["evaluation_id"]))
        return report

    def _promotion_report(self, snapshot_id, baseline):
        if snapshot_id == baseline["snapshot_id"]:
            return baseline
        snapshot = self._kernel.snapshot_reference(snapshot_id)
        promotions = self._kernel.archive.query(
            kind="attempt_finished",
            status="promoted",
            snapshot=snapshot,
        )
        for row in promotions:
            event = row["event"]
            refs = event.get("evaluation_refs", ())
            if event.get("candidate") == snapshot and len(refs) == 2:
                return self._base.evaluation_report(refs[1]["evaluation_id"])
        return None

    def evaluate(self, key, snapshot_id, split, attempt=None, task_ids=None, **options):
        q_att = self._qualify_attempt(attempt) if isinstance(attempt, str) else attempt
        if key == "baseline" and self._initial_run_root is not None and snapshot_id == self._initial_run_root:
            return self._base.evaluate("baseline", snapshot_id, split, attempt=q_att, task_ids=task_ids, **options)
        qualified = self._qualify_key(key)
        if key == "baseline" and (split, attempt, task_ids, options) == ("val", None, None, {}):
            report = self._prior_validation(qualified, snapshot_id)
            if report is not None:
                return report
        elif key == "baseline" and self._base.load_record(f"{qualified}-reference") is not None:
            raise ValueError("Evaluation identity conflicts with its persisted reference")
        return self._base.evaluate(qualified, snapshot_id, split, attempt=q_att, task_ids=task_ids, **options)

    def _evaluation_key(self, key, snapshot_id):
        if key == "baseline" and self._initial_run_root is not None and snapshot_id == self._initial_run_root:
            return key
        return self._qualify_key(key)

    def run_sandbox_hook(self, key, snapshot_id, entrypoint, payload, *, function_name="run", timeout=10.0):
        return self._base.run_sandbox_hook(
            self._qualify_key(key),
            snapshot_id,
            entrypoint,
            payload,
            function_name=function_name,
            timeout=timeout,
        )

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
    ):
        from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder

        resolved_members = tuple(
            member_id if EvaluationRecorder(self._kernel.archive).load(member_id) else self._qualify_key(member_id)
            for member_id in member_eval_ids
        )
        qualified_attempt = self._qualify_attempt(attempt) if isinstance(attempt, str) else attempt
        return self._base.evaluate_ensemble(
            self._evaluation_key(evaluation_id, aggregator_snapshot_id),
            aggregator_snapshot_id,
            resolved_members,
            split,
            attempt=qualified_attempt,
            task_ids=task_ids,
            entrypoint=entrypoint,
            function_name=function_name,
            timeout=timeout,
        )

    def submit_evaluation(self, key, snapshot_id, split, attempt=None, task_ids=None, **options):
        return self._submit_evaluation(key, snapshot_id, split, attempt, task_ids, **options)

    def _submit_evaluation(self, key, snapshot_id, split, attempt=None, task_ids=None, **options):
        return _submit_evaluation(
            self._kernel,
            self._evaluation_key(key, snapshot_id),
            snapshot_id,
            split,
            attempt=self._qualify_attempt(attempt),
            task_ids=task_ids,
            **options,
        )

    def submit_call(self, operator, *, stage_input, key, adapt_inputs=None, run_state=None):
        return self._submit_call(
            operator, stage_input=stage_input, key=key, adapt_inputs=adapt_inputs, run_state=run_state
        )

    def _submit_call(self, operator, *, stage_input, key, **options):
        return _submit_bound_call(
            self._kernel,
            self._result_steps,
            operator,
            stage_input=self._qualify_input(stage_input),
            key=self._qualify_key(key),
            **options,
        )

    @event_operation
    def search(self, name, initial, *, run_state=None):
        from .search import Search

        return Search(
            self,
            name,
            initial,
            kernel=self._kernel,
            open_streams=self._searches,
            submit_call=self._submit_call,
            submit_evaluation=self._submit_evaluation,
            qualify_key=self._qualify_key,
            run_state=run_state,
        )

    def wait_any(self, handles):
        return self._base.wait_any(handles)

    def cancel(self, handle):
        return self._base.cancel(handle)

    def terminal(self, attempt):
        q_att = self._qualify_attempt(attempt)
        event = self._base.terminal(q_att)
        if event is not None:
            self._observe_terminal(q_att, event["status"])
        return event

    def started(self, attempt):
        return self._base.started(self._qualify_attempt(attempt))

    def start(self, attempt, *, parent=None):
        return self._base.start(self._qualify_attempt(attempt), parent=parent)

    def parent(self, attempt):
        return self._base.parent(self._qualify_attempt(attempt))

    def register_parent(self, attempt, parent):
        return self._base.register_parent(self._qualify_attempt(attempt), parent)

    def stop_reason(self):
        global_stop = self._base.stop_reason()
        if global_stop:
            return global_stop
        if self._early_stop_stall is not None and self.stall_rounds >= self._early_stop_stall:
            return "stage_stall"
        return None

    def context(self, attempt):
        base_ctx = self._base.context(self._qualify_attempt(attempt))
        extra_inputs = dict(
            base_ctx.inputs,
            composite_phase=self.phase,
            composite_stage=self.stage_id,
            composite_cycle=self.cycle_index,
        )
        if self._coevolution_handoff:
            extra_inputs["coevolution_handoff"] = dict(self._coevolution_handoff)
        return replace(base_ctx, inputs=extra_inputs)

    def versions(self, ids):
        return self._base.versions(ids)

    def rollout_input(self, attempt, parent, ctx, *, key=None):
        q_key = self._qualify_key(key) if key is not None else None
        return self._base.rollout_input(self._qualify_attempt(attempt), parent, ctx, key=q_key)

    def call(self, operator, *, stage_input, key, adapt_inputs=None, run_state=None):
        res = self._base.call(
            operator,
            stage_input=self._qualify_input(stage_input),
            key=self._qualify_key(key),
            adapt_inputs=adapt_inputs,
            run_state=run_state,
        )
        if operator.stage == "diagnose":
            self.last_diagnosis = res
        elif operator.stage == "rollout":
            self.last_rollout_report = res
        return res

    def map(self, operator, *, inputs, keys, batch_key=None, max_concurrency=None):
        q_inputs = [self._qualify_input(item) for item in inputs]
        q_keys = [self._qualify_key(k) for k in keys]
        q_batch = self._qualify_key(batch_key) if batch_key is not None else None
        return self._base.map(
            operator,
            inputs=q_inputs,
            keys=q_keys,
            batch_key=q_batch,
            max_concurrency=max_concurrency,
        )

    def record_candidate(
        self,
        attempt,
        parent,
        mutation,
        report,
        *,
        additional_sources=(),
        reference_evaluations=(),
    ):
        return self._base.record_candidate(
            self._qualify_attempt(attempt),
            parent,
            mutation,
            report,
            additional_sources=(self._qualify_attempt(source) for source in additional_sources),
            reference_evaluations=(self._qualify_key(key) for key in reference_evaluations),
        )

    def gate_reports(self, attempt, parent, candidate, **kwargs):
        qualified = self._qualify_attempt(attempt)
        if kwargs.get("parent_report") is None:
            kwargs["parent_report"] = self._prior_validation(f"{qualified}:parent-val", parent)
        return self._base.gate_reports(qualified, parent, candidate, **kwargs)

    def conclude_gate(self, attempt, parent, candidate, decision, reports, *, accept, admission=False):
        q_att = self._qualify_attempt(attempt)
        res = self._base.conclude_gate(q_att, parent, candidate, decision, reports, accept=accept, admission=admission)
        self._observe_terminal(q_att, ("admitted" if admission else "promoted") if accept else "rejected_gate")
        return res

    def finish_attempt(self, attempt, status, reason, **fields):
        q_att = self._qualify_attempt(attempt)
        res = self._base.finish_attempt(q_att, status, reason, **fields)
        self._observe_terminal(q_att, status)
        return res

    def retain_update(self, attempt, parent, candidate, reason, *, reports=(), decision=None):
        q_att = self._qualify_attempt(attempt)
        res = self._base.retain_update(q_att, parent, candidate, reason, reports=reports, decision=decision)
        self._observe_terminal(q_att, "updated")
        return res

    def fail(self, attempt, reason):
        q_att = self._qualify_attempt(attempt)
        self._base.fail(q_att, reason)
        self._observe_terminal(q_att, "failed")

    def record_experience(self, event, **kwargs):
        return self._base.record_experience(event, **kwargs)

    def load_state(self, key):
        return self._base.load_state(f"{self._prefix}:{key}")

    def save_state(self, *, key, value):
        return self._base.save_state(key=f"{self._prefix}:{key}", value=value)

    def record(self, key, value):
        return self._base.record(self._qualify_key(key), value)

    def load_record(self, key):
        return self._base.load_record(self._qualify_key(key))

    def result(self, key):
        return self._base.result(self._qualify_key(key))

    @staticmethod
    def commit_round(method, index, state, snapshots, *, baseline="baseline"):
        return None

    @staticmethod
    def import_round(method, *, rescore=None):
        return 0, None

    def view(self, snapshot_id):
        return self._kernel.snapshots.view(self._base.snapshot(snapshot_id), self.operators.scope_guard)

    def select_handoff_version(self, versions: list[str]) -> str:
        if not versions:
            raise ValueError("Stage versions cannot be empty")
        if self.config["primary_metric"] is not None:
            report = self._base.evaluation_report("baseline")
            direction = report["conditions"]["metrics"][self.config["primary_metric"]]["direction"]
            sign = -1 if direction == "maximize" else 1
            scored = [v for v in self._base.versions(versions) if v.val_score is not None]
            if scored:
                return min(
                    scored,
                    key=lambda v: (sign * v.val_score, -v.accepted_order, v.snapshot_id),
                ).snapshot_id
        return versions[-1]

    def finish(self, reason, versions):
        selected = self.select_handoff_version(versions) if versions else None
        return self.finish_selected(reason, versions, selected)

    def finish_selected(self, reason, versions, selected, *, selected_evaluation=None, **fields):
        if "selected_search" in fields:
            raise ValueError("Search selection requires a top-level Orchestrator")
        if selected_evaluation is not None:
            if selected not in versions:
                raise ValueError("Final selection must belong to the output versions")
            fields["selected_evaluation"] = _selection_evidence(
                self._base, self._kernel, selected, self._evaluation_key(selected_evaluation, selected)
            )
        return dict(
            status="stage_finished",
            reason=reason,
            versions=list(versions),
            selected_version=selected,
            stage_id=self.stage_id,
            cycle=self.cycle_index,
            phase=self.phase,
            executed_attempts=self.executed_attempts,
            promoted_count=self.promoted_count,
            stall_rounds=self.stall_rounds,
            filter_reject_count=self.filter_reject_count,
            gate_reject_count=self.gate_reject_count,
            qualified_attempts=list(self.qualified_attempts),
            **fields,
        )

    @staticmethod
    def commit_candidate_decision(*args, **kwargs):
        raise ValueError("Candidate decisions require a top-level Orchestrator")

    @staticmethod
    def finish_candidate_search(*args, **kwargs):
        raise ValueError("Candidate search requires a top-level Orchestrator")

    def __getattr__(self, name):
        return getattr(self._base, name)
