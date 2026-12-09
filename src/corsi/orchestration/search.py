# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Durable completion delivery and decision commits for managed search."""

from concurrent.futures import CancelledError
from dataclasses import replace

from corsi.kernel.execution.supervisor import decode
from corsi.substrate.storage.run_events import event_operation

from .runtime import BoundOperator, _check_search_split, _check_submission_key, _identity


class Search:
    """One numbered stream of decisions over a managed frontier."""

    def __init__(
        self,
        runtime,
        name,
        initial,
        *,
        kernel,
        open_streams,
        submit_call,
        submit_evaluation,
        qualify_key=None,
        run_state=None,
    ):
        self._runtime = runtime
        self._kernel = kernel
        self._submit_call = submit_call
        self._run_state = run_state
        self._submit_evaluation = submit_evaluation
        self._qualify_key = qualify_key
        _check_submission_key(kernel, name)
        namespace = name if qualify_key is None else qualify_key(name)
        domain = "run" if qualify_key is None else "stage"
        self._prefix = f"search:{domain}:{len(namespace)}:{namespace}"
        if self._prefix in open_streams:
            raise ValueError(f"Search stream is already open: {name}")
        self._journal = kernel.journal
        self._requests = {}
        self._pending = {}
        self._retiring = set()
        self._delivery = None
        self._index = 0
        self.state = None
        initial = self._validate_requests(initial)
        self._journal.put(f"{self._prefix}:initial", dict(requests=_identity(initial)))

        live = self._remember(initial)
        retired = []
        while True:
            decision = self._journal.get(self._decision_key())
            if decision is None:
                break
            for key in decision["consumed"]:
                del live[key]
            for key in decision["cancel"]:
                retired.append(key)
                del live[key]
            live.update(self._remember(decode(decision["successors"])))
            self.state = decode(decision["state"])
            self._index += 1

        # A cancelled episode can have a durable worker result but no evaluator
        # receipt yet. Settle such results before admitting recovered successors.
        for key in retired:
            if self._started(key):
                self._retiring.add(self._submit(key, settle_cancelled=True))
        self.drain_cancelled()
        self._pending = {key: self._submit(key) for key in live}
        open_streams.add(self._prefix)

    @property
    def index(self):
        """Ordinal of the next decision."""
        return self._index

    @property
    def pending(self):
        """Logical request keys eligible for the next decision."""
        return tuple(self._pending)

    def managed_key(self, key):
        """Return the managed call or evaluation ID used by this stream."""
        managed = self._work_key(key)
        if self._qualify_key is not None:
            return self._qualify_key(managed)
        return managed

    def _work_key(self, key):
        return f"{self._prefix}:work:{len(key)}:{key}"

    def _decision_key(self):
        return f"{self._prefix}:decision:{self._index}"

    def _bound_operator(self, request):
        name = request["operator"]
        operator = getattr(self._runtime.operators, name, None) if isinstance(name, str) else None
        if not isinstance(operator, BoundOperator):
            raise ValueError("Search calls require a named bound operator")
        return operator

    def _validate_requests(self, requests):
        rows = []
        known = set(self._requests)
        for request in requests:
            row = decode(_identity(request))
            key = row["key"]
            _check_submission_key(self._kernel, key)
            if key in known:
                raise ValueError(f"Search request key already used: {key}")
            known.add(key)
            if row["kind"] == "call":
                self._bound_operator(row)
                if set(row) != {"key", "kind", "operator", "stage_input"}:
                    raise ValueError("Search calls require operator and stage_input")
            elif row["kind"] == "evaluation":
                if not {"snapshot_id", "split"} <= row.keys():
                    raise ValueError("Search evaluations require snapshot_id and split")
                _check_search_split(row["split"])
                allowed = {
                    "key",
                    "kind",
                    "snapshot_id",
                    "split",
                    "attempt",
                    "task_ids",
                    "deadline",
                    "tasks_override",
                    "parallelism",
                    "dispatch_group",
                }
                if not row.keys() <= allowed:
                    raise ValueError("Search evaluations require public evaluation parameters")
            else:
                raise ValueError("Unknown search request kind")
            rows.append(row)
        return rows

    def _remember(self, requests):
        rows = {row["key"]: row for row in requests}
        self._requests.update(rows)
        return rows

    def _started(self, key):
        from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder

        managed = self.managed_key(key)
        if self._requests[key]["kind"] == "call":
            return self._journal.get(f"call:{managed}:identity") is not None
        return bool(EvaluationRecorder(self._kernel.archive).load(managed))

    def _submit(self, key, *, settle_cancelled=False):
        request = self._requests[key]
        managed = self._work_key(key)
        if request["kind"] == "call":
            handler = self._run_state(key) if self._run_state is not None else None
            return self._submit_call(
                self._bound_operator(request),
                key=managed,
                stage_input=request["stage_input"],
                settle_cancelled=settle_cancelled,
                **({"run_state": handler} if handler is not None else {}),
            )
        options = {k: v for k, v in request.items() if k not in {"kind", "key"}}
        return self._submit_evaluation(managed, settle_cancelled=settle_cancelled, **options)

    @event_operation
    def wait_completed(self):
        """Deliver the next committed completion set in its observed order."""
        if not self._pending:
            raise ValueError("Search has no pending work")
        key = f"{self._prefix}:delivery:{self._index}"
        delivery = self._journal.get(key)
        if delivery is None:
            handles = self._kernel.coordinator.wait_completed(self._pending.values())
            logical = {handle: name for name, handle in self._pending.items()}
            # Infrastructure failures are surfaced before delivery is committed.
            for handle in handles:
                handle.result()
            delivery = self._journal.put(key, dict(completed=[logical[h] for h in handles]))
        result = []
        for name in delivery["completed"]:
            handle = self._pending[name]
            if not handle.done():
                self._runtime.wait_any((handle,))
            result.append(replace(handle.result(), key=name))
        self._delivery = delivery["completed"]
        return tuple(result)

    def call_for_decision(self, child_key, operator, *, stage_input, run_state=None):
        """Run a bound operator, including its metered model, under a stable child key."""
        if self._delivery is None:
            raise ValueError("Deliver completions before computing a decision")
        _check_submission_key(self._kernel, child_key)
        key = f"{self._prefix}:compute:{self._index}:{len(child_key)}:{child_key}"
        options = {"run_state": run_state} if run_state is not None else {}
        return self._runtime.call(operator, key=key, stage_input=stage_input, **options)

    @event_operation
    def commit(self, *, state, successors=(), cancel=()):
        """Commit the delivered results, algorithm state and requests together."""
        if self._delivery is None:
            raise ValueError("Deliver completions before committing a decision")
        successors = self._validate_requests(successors)
        cancel = list(cancel)
        remaining = self._pending.keys() - set(self._delivery)
        if len(cancel) != len(set(cancel)) or not set(cancel) <= remaining:
            raise ValueError("Only unconsumed pending search requests may be cancelled")
        decision = self._journal.put(
            self._decision_key(),
            dict(consumed=self._delivery, state=_identity(state), successors=_identity(successors), cancel=cancel),
        )
        self._kernel.checkpoint("search:decision-committed")
        for key in decision["consumed"]:
            del self._pending[key]
        for key in decision["cancel"]:
            handle = self._pending.pop(key)
            self._runtime.cancel(handle)
            self._retiring.add(handle)
        self.state = decode(decision["state"])
        self._index += 1
        self._delivery = None
        for key in self._remember(decode(decision["successors"])):
            self._pending[key] = self._submit(key)

    def drain_cancelled(self):
        """Settle abandoned work and surface any execution-ownership failure."""
        while self._retiring:
            handle = self._runtime.wait_any(self._retiring)
            try:
                handle.result()
            except CancelledError:
                pass
            self._retiring.remove(handle)
