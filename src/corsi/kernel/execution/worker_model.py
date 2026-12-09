# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Rebuild a metered model capability and durable artifacts inside one execution."""

import hashlib
from pathlib import Path

from filelock import FileLock

from corsi.kernel.evaluation.managed import construct
from corsi.kernel.execution.supervisor import encode, publish, read
from corsi.substrate.metering.llm_meter import CallContext, UsageMeter, UsageRecorder
from corsi.substrate.storage._archive_storage import encode_json, ensure_directory


class ArtifactFailure(RuntimeError):
    fatal = True


class WorkerArtifacts:
    def __init__(self, directory):
        self.directory = Path(directory)
        ensure_directory(self.directory / "artifacts")

    def __call__(self, name, value):
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in name):
            raise ValueError("Invalid stage artifact name")
        try:
            publish(self.directory / "artifacts" / f"{name}.json", value)
        except OSError as exc:
            raise ArtifactFailure("Stage artifact persistence failed") from exc

    def allow_crash_retry(self):
        """Allow a retry-safe operator to recover an abrupt exit without a result."""
        publish(self.directory / "crash-retry.json", {})

    def previous_execution_result(self, execution_id):
        """Read an owned sibling execution through normal result admission."""
        from corsi.kernel.execution.supervisor import ProcessExecutor

        return ProcessExecutor(self.directory.parent).recover(execution_id)


def build_model(directory, configuration):
    return build_models(directory, configuration)[0]


def build_models(directory, configuration):
    """Return the Worker model and ``{name: model}`` for its named models (``worker.models``).

    Every model of one execution records into one UsageMeter, so the run budget
    counts them together; each call is attributed to its own provider and model.
    A named model must be a metered model client, not an external agent with its
    own usage protocol.
    """
    model = construct(configuration["model"]["client"])
    declared = configuration["model"].get("models") or {}
    if getattr(model, "usage_protocol", None) == "corsi.external-agent.v1":
        if declared:
            raise ValueError("Named Worker models require a metered model Worker, not an external agent")
        from corsi.substrate.metering.external_agent_meter import BoundExternalAgent

        return BoundExternalAgent(directory, configuration, model), {}
    from corsi.substrate.metering.agent_core_meter import BoundModel, MeteredModel

    directory = Path(directory)
    ensure_directory(directory / "usage")

    def save(fact):
        token = hashlib.sha256(fact["call_id"].encode()).hexdigest()
        publish(directory / "usage" / f"{token}.json", fact)

    meter = UsageMeter(configuration["context"]["run_id"], save, **configuration["meter"])
    meter.restore(configuration["facts"])

    def trace(call_id, name, value):
        import dataclasses
        import json

        from corsi.substrate.storage._archive_storage import artifact_digest, redact
        from corsi.substrate.telemetry.log_redaction import redact_text, secrets_from
        from corsi.substrate.telemetry.runtime_logging import _emergency, emit

        def serialize(item):
            if hasattr(item, "model_dump"):
                return item.model_dump(mode="json")
            if dataclasses.is_dataclass(item):
                return dataclasses.asdict(item)
            if hasattr(item, "__dict__"):
                return vars(item)
            return str(item)

        try:
            secrets = secrets_from(configuration)
            data = json.loads(json.dumps(value, default=serialize, ensure_ascii=False))
            data = json.loads(redact_text(encode_json(redact(data, secrets)).decode(), secrets))
            path = directory / "artifacts" / f"model-{call_id}-{name}.json"
            ensure_directory(path.parent)
            publish(path, data)
            relative = path.relative_to(directory.parent.parent).as_posix()
            emit(
                "model_trace_recorded",
                model_call_id=call_id,
                part=name,
                artifacts=[dict(path=relative, sha256=artifact_digest(directory.parent.parent, relative))],
            )
        except Exception:
            _emergency()

    def bound(client, declaration):
        wrapped = MeteredModel(
            client,
            meter,
            provider=declaration["provider"],
            model_name=declaration["model_name"],
            normalization=declaration.get("normalization"),
            metering=client.metering,
            trace=trace,
        )
        return BoundModel(wrapped, CallContext(**configuration["context"]))

    named = {}
    for name, declaration in declared.items():
        client = construct(declaration["client"])
        if getattr(client, "usage_protocol", None) == "corsi.external-agent.v1":
            raise ValueError(f"Worker model {name!r} must be a metered model client")
        named[name] = bound(client, declaration)
    return bound(model, configuration["model"]), named


def collect_usage(executor, archive, meter):
    if meter is None:
        return
    recorder = UsageRecorder(archive)
    coordinator = getattr(executor, "coordinator", None)
    active_tokens = {
        hashlib.sha256(work.request.args[0].encode()).hexdigest()
        for work in (coordinator.executions if coordinator is not None else ())
        if not work.done
    }

    from corsi.substrate.sandbox.audit import aggregate_usage, audit_records, role_usage, saved_audits

    for path in sorted(executor.directory.glob("*/artifacts/agentic-usage.json")):
        if path.parent.parent.name in active_tokens:
            continue
        receipt = read(path)
        directory = path.parent.parent
        request = read(directory / "request.json")
        execution_id = request["execution_id"]
        stage = "diagnose" if request.get("method") == "diagnose" else "optimize"
        gateway = path.parent / "agentic-gateway-usage.json"
        native = path.parent / "liteagent-usage.json"
        if receipt["backend"] == "liteagent" and native.exists():
            from corsi.substrate.metering.external_usage import collect_usage as validate_counters

            audit = read(native)
            calls = audit["model_calls"]
            for index, call in enumerate(calls):
                counters = validate_counters([call])
                raw = call.get("usage", {})
                detail = raw.get("prompt_tokens_details") or {}
                usage = dict(
                    input_tokens=raw.get("prompt_tokens"),
                    output_tokens=raw.get("completion_tokens"),
                    cache_read_tokens=detail.get("cached_tokens"),
                )
                meter.record(
                    execution_id + f":liteagent:{index}",
                    CallContext(
                        run_id=archive.run_id,
                        purpose="worker_usage",
                        stage=stage,
                        attempt_id=receipt["attempt_id"],
                        snapshot_id=receipt["parent_snapshot"],
                        scope_id=execution_id,
                    ),
                    usage,
                    provider=receipt["backend"],
                    model=call.get("model", receipt["model"]),
                    elapsed=call.get("latency_seconds"),
                    complete=not counters.usage_unknown and call.get("terminal_usage") is True,
                    scope_id=execution_id,
                )
            if calls and audit.get("trace_complete") is True:
                continue
            # Retain observed calls and an unknown receipt for an incomplete native trace.
        audits = saved_audits(directory / "sandbox-scopes")
        if audits:
            rows = list(audit_records(audits))
        elif gateway.exists():
            rows = read(gateway)["records"]
        else:
            meter.record(
                execution_id + ":external-agent",
                CallContext(
                    run_id=archive.run_id,
                    purpose="worker_usage",
                    stage=stage,
                    attempt_id=receipt["attempt_id"],
                    snapshot_id=receipt["parent_snapshot"],
                    scope_id=execution_id,
                ),
                None,
                provider=receipt["backend"],
                model=receipt["model"],
                complete=False,
                automatic=True,
                granularity="aggregate",
                call_count=None,
                scope_id=execution_id,
                metering="none",
            )
            continue
        for index, row in enumerate(rows):
            raw = row.get("usage") or {}
            roles = role_usage([row])
            meter.record(
                execution_id + f":gateway:{index}",
                CallContext(
                    run_id=archive.run_id,
                    purpose="worker_usage",
                    stage=stage,
                    attempt_id=receipt["attempt_id"],
                    snapshot_id=receipt["parent_snapshot"],
                    scope_id=execution_id,
                ),
                dict(
                    input_tokens=raw.get("prompt_tokens"),
                    output_tokens=raw.get("completion_tokens"),
                ),
                provider=receipt["backend"],
                model=row.get("model", receipt["model"]),
                metering="gateway",
                complete=row.get("usage") is not None,
                call_count=None if row.get("audit_missing") else 1,
                scope_id=execution_id,
                **({"role_usage": roles} if roles else {}),
            )
    for path in sorted(executor.directory.glob("*/usage-starts/*.json")):
        if path.parent.parent.name in active_tokens:
            continue
        if (path.parent.parent / "usage" / path.name).exists():
            continue
        receipt = read(path)
        scopes = []
        call_id = receipt["call_id"]
        for scope in saved_audits(path.parent.parent / "sandbox-scopes"):
            if scope["run_id"] != receipt["context"]["run_id"]:
                continue
            execution_id = scope["execution_id"]
            if execution_id == call_id or execution_id.startswith(f"{call_id}:worker:"):
                scopes.append(scope)
        recovered = aggregate_usage(scopes, provider=receipt["provider"], model=receipt["model"])
        roles = recovered.get("role_usage")
        meter.record(
            receipt["call_id"],
            CallContext(**receipt["context"]),
            recovered["usage"] if roles else None,
            provider=receipt["provider"],
            model=recovered["model"] if roles else receipt["model"],
            complete=recovered["complete"] if roles else False,
            automatic=True,
            granularity="aggregate",
            call_count=recovered["call_count"] if roles else None,
            scope_id=receipt["context"].get("scope_id"),
            metering=receipt.get("metering", "external"),
            **({"role_usage": roles} if roles else {}),
        )
    for path in sorted(executor.directory.glob("*/usage/*.json")):
        if path.parent.parent.name in active_tokens:
            continue
        fact = read(path)
        recorder(fact)
        meter.restore([fact])


class BoundTrainer:
    """Managed trainer capability enforcing decontamination, early-stop split isolation, and compute metering."""

    def __init__(
        self,
        *,
        directory: Path,
        adapter,
        catalog,
        guard,
        sealed_task_id_hashes: frozenset[str],
        meter: UsageMeter,
        context: CallContext,
        receipt_root: Path,
    ) -> None:
        self._directory = Path(directory)
        self._adapter = adapter
        self._catalog = catalog
        self._guard = guard
        self._sealed_hashes = sealed_task_id_hashes
        self._meter = meter
        self._context = context
        self._call_ordinal = 0
        self._receipt_root = receipt_root
        ensure_directory(receipt_root)

    def _check_no_sealed_task_ids(self, records: list[dict]) -> None:
        if not self._sealed_hashes:
            return
        for row in records:
            for key in ("task_id", "sample_id", "id"):
                val = row.get(key)
                if isinstance(val, str) and val:
                    digest = hashlib.sha256(val.encode("utf-8")).hexdigest()[:24]
                    if digest in self._sealed_hashes:
                        raise ValueError(
                            f"Sealed Validation/Test task identifier {val!r} is forbidden inside TrainerAdapter"
                        )

    def _record_compute(self, result, call_id) -> None:
        self._meter.record_training(
            call_id,
            self._context,
            result.compute_usage.to_dict(),
            provider=getattr(self._adapter, "backend_name", type(self._adapter).__name__),
            model=result.model_ref.model_id,
            scope_id=self._context.scope_id,
            job_fingerprint=result.job_fingerprint,
        )
        ensure_directory(self._directory / "artifacts")
        publish(
            self._directory / "artifacts" / f"trainer-receipt-{self._call_ordinal}.json",
            result.to_dict(),
        )

    def _execute_once(self, method, inputs):
        from corsi.contracts.model_rsi import TrainResult

        self._call_ordinal += 1
        call_id = f"{self._context.scope_id}:trainer:{self._call_ordinal}"
        key = hashlib.sha256(call_id.encode()).hexdigest()
        identity = hashlib.sha256(encode_json(encode((method, inputs)))).hexdigest()
        path = self._receipt_root / f"{key}.json"
        intent = path.with_suffix(".dispatch.json")
        with FileLock(str(path.with_suffix(".lock"))):
            if path.exists():
                saved = read(path)
                if saved["identity"] != identity:
                    raise ValueError("Trainer inputs changed during recovery")
                result = TrainResult.from_dict(saved["result"])
                if result.model_ref.blob_sha256:
                    self._catalog.blob_store.resolve(result.model_ref.blob_sha256, verify=True)
            else:
                if intent.exists():
                    raise ArtifactFailure(
                        f"Trainer dispatch outcome is unknown for {call_id}. "
                        f"Inspect its checkpoint and dispatch record {intent.name}."
                    )
                self._meter.check_budget()
                publish(intent, dict(identity=identity, method=method, call_id=call_id))

                def complete(result):
                    publish(path, dict(identity=identity, result=result.to_dict()))

                setter = getattr(self._adapter, "set_completion_sink", None)
                if setter is not None:
                    setter(complete)
                try:
                    result = getattr(self._adapter, method)(**inputs)
                    if not path.exists():
                        complete(result)
                finally:
                    if setter is not None:
                        setter(None)
            self._catalog.register(
                result.model_ref,
                attempt_id=self._context.attempt_id,
                promoted=False,
            )
            self._record_compute(result, call_id)
            return result

    def train(
        self,
        *,
        parent_ref,
        records,
        recipe_config,
        output_model_id,
        slice_scores_hint=None,
    ):
        self._check_no_sealed_task_ids(records)
        clean_records, receipt = self._guard.filter_records(records)
        if not clean_records:
            raise ValueError(f"All {receipt.checked_count} training records were empty or removed by decontamination")
        return self._execute_once(
            "train",
            dict(
                parent_ref=parent_ref,
                records=clean_records,
                recipe_config=recipe_config,
                output_model_id=output_model_id,
                decontamination_receipt=receipt,
                slice_scores_hint=slice_scores_hint,
            ),
        )

    def merge(self, *, parent_refs, recipe_config, output_model_id, slice_scores_hint=None):
        return self._execute_once(
            "merge",
            dict(
                parent_refs=parent_refs,
                recipe_config=recipe_config,
                output_model_id=output_model_id,
                slice_scores_hint=slice_scores_hint,
            ),
        )


def build_trainer_capabilities(directory, configuration):
    from corsi.substrate.storage.blob_store import BlobStore, ModelCatalog
    from corsi.substrate.storage.decontaminate import DecontaminationGuard

    directory = Path(directory)
    blob_store = BlobStore(configuration["blob_store_dir"])
    catalog = ModelCatalog(configuration["catalog_path"], blob_store=blob_store)
    catalog_view = catalog.read_view()
    if configuration.get("stage") != "optimize":
        return catalog_view, None

    ensure_directory(directory / "usage")

    def save(fact):
        token = hashlib.sha256(fact["call_id"].encode()).hexdigest()
        publish(directory / "usage" / f"{token}.json", fact)

    meter_kwargs = dict(configuration.get("meter") or {})
    meter = UsageMeter(configuration["context"]["run_id"], save, **meter_kwargs)
    meter.restore(configuration.get("facts") or [])
    guard = DecontaminationGuard.load(configuration["decontamination_index"])
    adapter = construct(configuration["trainer"])
    bound = BoundTrainer(
        directory=directory,
        adapter=adapter,
        catalog=catalog,
        guard=guard,
        sealed_task_id_hashes=frozenset(configuration.get("sealed_task_id_hashes") or ()),
        meter=meter,
        context=CallContext(**configuration["context"]),
        receipt_root=Path(configuration["receipt_root"]),
    )
    return catalog_view, bound
