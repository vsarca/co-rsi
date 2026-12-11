# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""POSIX supervised calls with durable results and parent-death cleanup.

Execution ownership is proven by held locks and supervisor completion, never by
PID existence alone. This manages process groups, not an OS filesystem sandbox.
"""

import base64
import dataclasses
import hashlib
import json
import math
import os
import select
import signal
import subprocess
import sys
import time
import traceback
import zlib
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path

from filelock import FileLock, lock_descriptor

from corsi.contracts import interfaces, model_rsi, models
from corsi.contracts.benchmark import Task
from corsi.kernel.execution.output_capture import OutputCapture
from corsi.kernel.execution.process_scope import (
    ProcessProbe,
    close_admission,
    confirm_empty,
    records,
    register,
)
from corsi.substrate.evaluation.evaluator import ExecutionUncertain as ExecutionUncertain
from corsi.substrate.storage._archive_storage import durable_publish, encode_json
from corsi.substrate.telemetry.log_redaction import secrets_from
from corsi.substrate.telemetry.runtime_logging import (
    AppendLog,
    emit,
    run_log_scope,
    worker_sdk_logging,
)


class ExecutionFailed(RuntimeError):
    def __init__(self, result):
        super().__init__(result.get("reason", result["status"]))
        self.result = result
        self.retryable = result.get("retryable", False)

    @property
    def timed_out(self):
        return self.result.get("status") == "timeout" or (
            self.result.get("failure_kind") == "SandboxError"
            and str(self) == "SandboxError: Sandbox execution deadline reached"
        )


class RecoverableExecutionError(RuntimeError):
    """Explicitly safe to retry after the old process group has ended."""


def encode(value):
    # One immutable byte buffer per content identity, shared by repeated views.
    # Keep the payload self-contained so archive relocation/recovery needs no cache.
    buffers = {}
    result = _encode(value, buffers)
    return {"$wire_buffers": buffers, "value": result} if buffers else result


def decode(value):
    if isinstance(value, dict) and "$wire_buffers" in value:
        return _decode(value["value"], value["$wire_buffers"], {})
    return _decode(value, {}, {})


def _encode(value, buffers):
    if dataclasses.is_dataclass(value):
        fields = {}
        for field in dataclasses.fields(value):
            if isinstance(value, interfaces.OptimizeContext) and field.name == "history_query":
                # This capability is supplied by the supervisor, outside the wire inputs.
                continue
            if isinstance(value, models.OperatorContext) and field.name == "inputs" and not value.inputs:
                continue
            if isinstance(value, Task) and field.name == "execution_input" and value.execution_input is None:
                continue
            fields[field.name] = _encode(getattr(value, field.name), buffers)
        return {"$type": type(value).__name__, "fields": fields}
    if isinstance(value, bytes):
        if len(value) >= 4096:
            digest = hashlib.sha256(value).hexdigest()
            if digest not in buffers:
                packed = zlib.compress(value, level=1)
                compressed = len(packed) < len(value)
                buffers[digest] = dict(
                    size=len(value),
                    codec="zlib" if compressed else "raw",
                    data=base64.b64encode(packed if compressed else value).decode(),
                )
            return {"$buffer": digest}
        return {"$bytes": base64.b64encode(value).decode()}
    if isinstance(value, tuple):
        return {"$tuple": [_encode(v, buffers) for v in value]}
    if isinstance(value, dict) or hasattr(value, "items"):
        return {"$map": [[key, _encode(v, buffers)] for key, v in value.items()]}
    if isinstance(value, list):
        return [_encode(v, buffers) for v in value]
    return value


def _decode(value, buffers, cache):
    if isinstance(value, list):
        return [_decode(v, buffers, cache) for v in value]
    if not isinstance(value, dict):
        return value
    if "$buffer" in value:
        digest = value["$buffer"]
        if digest not in cache:
            row = buffers[digest]
            size = row["size"]
            if type(size) is not int or size < 0:
                raise ValueError("Invalid wire buffer size")
            data = base64.b64decode(row["data"], validate=True)
            if row["codec"] == "zlib":
                stream = zlib.decompressobj()
                data = stream.decompress(data, size + 1)
                if not stream.eof or stream.unused_data or stream.unconsumed_tail:
                    raise ValueError("Invalid compressed wire buffer")
            elif row["codec"] != "raw":
                raise ValueError("Unknown wire buffer codec")
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Wire buffer identity mismatch")
            cache[digest] = data
        return cache[digest]
    if "$map" in value:
        return {key: _decode(v, buffers, cache) for key, v in value["$map"]}
    if "$bytes" in value:
        return base64.b64decode(value["$bytes"], validate=True)
    if "$tuple" in value:
        return tuple(_decode(v, buffers, cache) for v in value["$tuple"])
    if "$type" in value:
        cls = (
            getattr(models, value["$type"], None)
            or getattr(interfaces, value["$type"], None)
            or getattr(model_rsi, value["$type"], None)
        )
        if value["$type"] in ("Task", "Recovery"):
            from corsi.substrate.evaluation.evaluator import Recovery

            cls = {"Task": Task, "Recovery": Recovery}[value["$type"]]
        if cls is None or not dataclasses.is_dataclass(cls):
            raise ValueError("Unrecognized result type")
        fields = {k: _decode(v, buffers, cache) for k, v in value["fields"].items()}
        if cls is models.DiagnosisReport and "summary_markdown" in fields:
            if "summary" in fields:
                raise ValueError("Ambiguous diagnosis summary fields")
            fields["summary"] = fields.pop("summary_markdown")
        return cls(**fields)
    return {k: _decode(v, buffers, cache) for k, v in value.items()}


def publish(path, value, *, replace=False):
    durable_publish(Path(path), encode_json(value), replace=replace)


def read(path):
    return json.loads(Path(path).read_bytes())


def _kill_group(pid, identity=None):
    if identity is not None:
        current = ProcessProbe().identity(pid)
        if current is not None and current["start"] != identity["start"]:
            raise ExecutionUncertain("Refusing to signal a reused worker identity")
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # A group can become non-signalable as its last member exits. Only a
        # complete observation with no live member permits skipping this signal;
        # wait/reaping and two empty observations are still required afterwards.
        observation = ProcessProbe().observe({pid})
        if not observation.get("complete") or any(not row["zombie"] for row in observation["members"]):
            raise


def _close_process_scope(worker, worker_identity, scope_directory):
    # Admission persistence and registration reads may consume wall time on a
    # slow filesystem. They must not spend the subsequent observation window.
    close_admission(scope_directory, time.monotonic() + 5)
    _kill_group(worker.pid, worker_identity)
    worker.wait(timeout=5)
    owned = records(scope_directory)
    groups = {row["pgid"] for row in owned if not row.get("confirmed_empty")}
    proof = confirm_empty(
        groups,
        deadline=time.monotonic() + 5,
        terminate=True,
        identities={row["pid"]: row["start"] for row in owned},
    )
    proof.update(registrations=owned, admission_closed=True, in_flight=0)
    return proof


def _supervise(directory, owner_fd, parent_fd):
    directory = Path(directory)
    worker = None
    capture = None
    try:
        request = read(directory / "request.json")
        # The supervisor owns lifecycle only; workers read their own inputs.
        request = {key: request[key] for key in ("execution_id", "deadline")}
        scope_directory = directory / "child-scopes"
        scope_directory.mkdir(exist_ok=True)
        worker = subprocess.Popen(
            [sys.executable, "-m", "corsi.kernel.execution.supervisor", "worker", str(directory)],
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        worker_identity = register(scope_directory, worker.pid, source="worker")
        capture = OutputCapture(worker.stdout, directory / "worker.log", secrets_from(request)).start()
        publish(
            directory / "owner.json",
            dict(pid=worker.pid, execution_id=request["execution_id"], started_at=time.time()),
        )
        reason = None
        while worker.poll() is None:
            if (directory / "cancel").exists():
                reason = "cancelled"
                break
            if time.time() >= request["deadline"]:
                reason = "timeout"
                break
            ready, _, _ = select.select([parent_fd], [], [], 0.02)
            if ready and not os.read(parent_fd, 1):
                reason = "scheduler_exited"
                break
        proof = _close_process_scope(worker, worker_identity, scope_directory)
        capture.finish()
        # All surviving members belong to this newly created process group.
        # SIGKILL is sent even after the leader exits, to stop background children.
        publish(
            directory / "finished.json",
            dict(
                execution_id=request["execution_id"],
                status=reason or ("completed" if worker.returncode == 0 else "failed"),
                returncode=worker.returncode,
                ended_at=time.time(),
                termination=proof,
            ),
        )
    except Exception as exc:
        # Preserve uncertainty, but stop all ranges whose recorded ownership is
        # still identifiable. Never signal a group whose leader identity changed.
        try:
            for row in records(directory / "child-scopes"):
                if not row.get("confirmed_empty"):
                    _kill_group(row["pid"], row)
        except Exception as cleanup_error:
            exc.add_note("Additional scope cleanup failed: " + type(cleanup_error).__name__)
        publish(
            directory / "termination-error.json",
            dict(
                confirmed=False,
                error=type(exc).__name__,
                reason=str(exc),
                at=time.time(),
                evidence=getattr(exc, "evidence", {}),
            ),
        )
        raise
    finally:
        if worker is not None and worker.poll() is None:
            _kill_group(worker.pid)
            worker.wait()
        if capture is not None:
            capture.finish()
        os.close(parent_fd)
        os.close(owner_fd)


def _supervise_windows(directory):
    from threading import Event, Thread

    from corsi.substrate.process.supervision import _resume_suspended_process, _Scope

    directory = Path(directory)
    scheduler_exited = Event()

    def watch_scheduler():
        try:
            os.read(sys.stdin.fileno(), 1)
        finally:
            scheduler_exited.set()

    Thread(target=watch_scheduler, daemon=True).start()
    with FileLock(directory / "owner.lock", timeout=0, preserve_lock_file=True):
        request = read(directory / "request.json")
        # The supervisor owns this enclosing job until process exit. Even if
        # it dies before assigning a suspended worker to the inner job, Windows
        # will clean up that worker when the enclosing handle closes.
        lifetime = _Scope()
        try:
            lifetime.attach(os.getpid())
        except BaseException:
            lifetime.close()
            raise
        scope = _Scope()
        worker = capture = None
        try:
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "corsi.kernel.execution.supervisor",
                    "worker",
                    str(directory),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=0x00000004,  # CREATE_SUSPENDED
            )
            scope.attach(worker.pid)
            capture = OutputCapture(worker.stdout, directory / "worker.log", secrets_from(request)).start()
            publish(
                directory / "owner.json",
                dict(pid=worker.pid, execution_id=request["execution_id"], started_at=time.time()),
            )
            reason = None
            if scheduler_exited.is_set():
                reason = "scheduler_exited"
            elif (directory / "cancel").exists():
                reason = "cancelled"
            elif time.time() >= request["deadline"]:
                reason = "timeout"
            if reason is None:
                _resume_suspended_process(worker.pid)
            while reason is None and worker.poll() is None:
                if scheduler_exited.wait(0.02):
                    reason = "scheduler_exited"
                elif (directory / "cancel").exists():
                    reason = "cancelled"
                elif time.time() >= request["deadline"]:
                    reason = "timeout"
            returncode = worker.poll()
            observations, empty = scope.terminate_and_confirm()
            worker.wait(timeout=5)
            capture.finish()
            publish(
                directory / "finished.json",
                dict(
                    execution_id=request["execution_id"],
                    status=reason or ("completed" if returncode == 0 else "failed"),
                    returncode=worker.returncode,
                    ended_at=time.time(),
                    termination=dict(
                        schema_version=1,
                        backend="windows_job",
                        confirmed=True,
                        observations=observations,
                        empty_observations=empty,
                        last_observation=dict(complete=True, active_processes=0),
                        residual=[],
                        error=None,
                        admission_closed=True,
                        in_flight=0,
                        direct_children_reaped=True,
                        scope_ids=[worker.pid],
                    ),
                ),
            )
        finally:
            scope.close()
            if worker is not None and worker.poll() is None:
                worker.kill()
                worker.wait(timeout=5)
            if capture is not None:
                capture.finish()


def _work(directory):
    directory = Path(directory)
    request = read(directory / "request.json")
    if os.name != "nt":
        os.environ["CORSI_EXECUTION_SCOPES"] = str(directory / "child-scopes")
    os.environ["CORSI_SANDBOX_SCOPES"] = str(directory / "sandbox-scopes")
    os.environ["CORSI_EXECUTION_ID"] = request["execution_id"]
    os.environ["CORSI_EXECUTION_DEADLINE"] = str(request["deadline"])
    if request.get("model") is not None:
        model_context = request["model"]["context"]
        os.environ["CORSI_WORKER_RUN_ID"] = model_context["run_id"]
        if model_context.get("snapshot_id") is not None:
            os.environ["CORSI_WORKER_PARENT"] = model_context["snapshot_id"]
    if request.get("workspace"):
        os.environ["CORSI_WORKER_PARENT"] = request["workspace"]["parent_id"]
    spec = request["operator"]
    result = dict(execution_id=request["execution_id"], started_at=time.time())
    initialized = False
    try:
        from corsi.kernel.evaluation.managed import construct

        operator = construct(spec)
        args = decode(request.pop("args"))
        kwargs = decode(request.pop("kwargs", {}))
        if request.get("workspace"):
            from corsi.substrate.storage.scope_guard import ScopeGuard
            from corsi.substrate.storage.snapshot_store import CandidateDirectory

            workspace = request["workspace"]
            policy = workspace.get("policy", {})
            validator = None
            if policy.get("resource_validator"):
                from corsi.agents.registry import resource_validator

                validator = resource_validator(policy["resource_validator"])
            args[0] = CandidateDirectory(
                Path(workspace["path"]),
                workspace["parent_id"],
                ScopeGuard(models.ScopeSpec(**workspace["scope"])),
                max_operations=policy.get("max_operations"),
                resource_validator=validator,
            )
        if args and hasattr(args[-1], "record"):
            from corsi.kernel.execution.worker_model import WorkerArtifacts

            args[-1] = dataclasses.replace(args[-1], record=WorkerArtifacts(directory))
        if request.get("model") is not None:
            from corsi.kernel.execution.worker_model import build_models

            model, named = build_models(directory, request["model"])
            changes = dict(model=model)
            # Only Optimize and Diagnose contexts declare named models.
            if named and any(item.name == "models" for item in dataclasses.fields(args[-1])):
                changes["models"] = named
            args[-1] = dataclasses.replace(args[-1], **changes)
        if request.get("probe"):
            from corsi.kernel.evaluation.probe import WorkerProbe

            args[-1] = dataclasses.replace(args[-1], probe=WorkerProbe(directory, request["deadline"]))
        if request.get("run_state") and any(item.name == "run_state" for item in dataclasses.fields(args[-1])):
            from corsi.kernel.execution.run_state import WorkerRunState

            args[-1] = dataclasses.replace(args[-1], run_state=WorkerRunState(directory, request["deadline"]))
        if request.get("history"):
            from corsi.kernel.state.history import WorkerHistory

            field = "history_query" if isinstance(args[-1], interfaces.OptimizeContext) else "history"
            args[-1] = dataclasses.replace(args[-1], **{field: WorkerHistory(directory, request["deadline"])})
        if request.get("trainer") is not None:
            from corsi.kernel.execution.worker_model import build_trainer_capabilities

            catalog_view, bound_trainer = build_trainer_capabilities(directory, request["trainer"])
            if hasattr(args[-1], "model_catalog"):
                args[-1] = dataclasses.replace(args[-1], model_catalog=catalog_view)
            if bound_trainer is not None and hasattr(args[-1], "trainer"):
                args[-1] = dataclasses.replace(args[-1], trainer=bound_trainer)
        method = getattr(operator, request["method"])
        initialized = True
        value = method(*args, **kwargs)
        encoded = encode(value)
        if request["method"] == "grade":
            try:
                encode_json(encoded)
            except (ValueError, TypeError) as exc:
                from corsi.contracts.benchmark import AdapterError

                facts = {}
                if isinstance(value, dict) and isinstance(value.get("token_usage"), dict):
                    try:
                        encode_json(value["token_usage"])
                    except (ValueError, TypeError):
                        pass
                    else:
                        facts["token_usage"] = value["token_usage"]
                raise AdapterError(f"Invalid grade result: {exc}", facts=facts) from exc
        result.update(status="completed", value=encoded)
    except Exception as exc:
        from corsi.contracts.benchmark import AdapterError
        from corsi.kernel.execution.supervisor import (
            RecoverableExecutionError as WorkerRecoverableExecutionError,
        )
        from corsi.substrate.metering.llm_meter import BudgetExhausted, MeterPersistenceError

        result.update(
            status="failed",
            reason=f"{type(exc).__name__}: {exc}",
            retryable=isinstance(exc, WorkerRecoverableExecutionError)
            or (isinstance(exc, AdapterError) and exc.retryable),
            fatal=not initialized or getattr(exc, "fatal", False) or isinstance(exc, MeterPersistenceError),
            budget_exhausted=isinstance(exc, BudgetExhausted),
            failure_kind=type(exc).__name__,
            cancelled=getattr(exc, "cancelled", False),
            facts=getattr(exc, "facts", {}),
        )
        if isinstance(exc, AdapterError):
            result["wait"] = exc.wait
    result["ended_at"] = time.time()
    publish(directory / "result.json", result)


class ProcessExecutor:
    def __init__(self, directory, *, events=None):
        self.events = events
        self.run_id = events.archive.run_id if events is not None else None
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def execute(self, *args, **kwargs):
        coordinator = getattr(self, "coordinator", None)
        if coordinator is not None:
            return coordinator.execute(*args, **kwargs)
        iterator = self.iterate(*args, **kwargs)
        try:
            while True:
                next(iterator)
                time.sleep(0.02)
        except StopIteration as end:
            return end.value
        finally:
            iterator.close()

    def iterate(
        self,
        execution_id,
        operator,
        method,
        args,
        *,
        timeout,
        deadline=None,
        workspace=None,
        model=None,
        trainer=None,
        kwargs=None,
        probe_service=None,
        history_service=None,
        session_service=None,
        run_state_service=None,
        cancelled=lambda: False,
        event_context=None,
        environment=None,
    ):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Execution timeout must be finite and positive")
        token = hashlib.sha256(execution_id.encode()).hexdigest()
        directory = self.directory / token
        directory.mkdir(exist_ok=True)
        request_path = directory / "request.json"
        logical = dict(
            execution_id=execution_id,
            operator=operator,
            method=method,
            args=encode(args),
            kwargs=encode(kwargs or {}),
            workspace=workspace,
            model=model,
            probe=probe_service is not None,
        )
        if trainer is not None:
            logical["trainer"] = trainer
        capture_context = event_context is None and self.run_id
        if capture_context and (not request_path.exists() or read(request_path).get("event_context")):
            from corsi.substrate.storage.run_events import event_context as current_context

            inherited = current_context.get()
            event_context = dict(
                inherited,
                run_id=self.run_id,
                execution_id=execution_id,
                call_id=inherited.get("call_id", execution_id),
                span_id=hashlib.sha256(execution_id.encode()).hexdigest()[:16],
            )
            if inherited.get("span_id"):
                event_context["parent_span_id"] = inherited["span_id"]
        if event_context is not None:
            logical["event_context"] = event_context
        logical = json.loads(json.dumps(logical, allow_nan=False))
        if history_service is not None:
            logical["history"] = True
        if environment:
            logical["environment"] = environment
        if run_state_service is not None:
            logical["run_state"] = True
        if request_path.exists():
            saved = read(request_path)
            # Old execution requests may carry implementation digests. All dispatch
            # inputs, including workspace and model settings, still have to match.
            from corsi.kernel.component_identity import discard_digest

            discard_digest(saved.get("operator"))
            discard_digest((saved.get("model") or {}).get("client"))
            # Older requests used inline base64. Compare semantic inputs without
            # rewriting the immutable historical execution request.
            for field in ("args", "kwargs"):
                if field in saved and saved[field] != logical[field]:
                    saved[field] = encode(decode(saved[field]))
            if any(key not in saved or saved[key] != value for key, value in logical.items()):
                raise ExecutionUncertain("Execution identity conflict")
            emit("execution_reused", execution_id=execution_id)
            return self.recover(execution_id)
        emit("execution_dispatch", execution_id=execution_id, method=method)
        windows = os.name == "nt"
        dispatch = (
            FileLock(directory / "dispatch.lock", timeout=0, preserve_lock_file=True) if windows else nullcontext()
        )
        with dispatch:
            if windows and request_path.exists():
                saved = read(request_path)
                if any(saved[key] != value for key, value in logical.items()):
                    raise ExecutionUncertain("Execution identity conflict")
                return self.recover(execution_id)
            parent_read, parent_write = os.pipe()
            owner = supervisor = None
            try:
                if windows:
                    arguments = ["supervise-windows", str(directory)]
                    options = dict(stdin=parent_read, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                else:
                    owner = os.open(directory / "owner.lock", os.O_CREAT | os.O_RDWR, 0o600)
                    if not lock_descriptor(owner, blocking=False):
                        raise ExecutionUncertain("Another launcher owns the execution")
                    arguments = ["supervise", str(directory), str(owner), str(parent_read)]
                    options = dict(pass_fds=(owner, parent_read), start_new_session=True)
                publish(
                    request_path,
                    dict(logical, deadline=min(time.time() + timeout, deadline if deadline is not None else math.inf)),
                )
                # Dispatch owns the immutable request; release encoded duplicates.
                del logical, args, kwargs
                supervisor = subprocess.Popen(
                    [sys.executable, "-m", "corsi.kernel.execution.supervisor", *arguments],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=dict(
                        os.environ,
                        **(environment or {}),
                        PYTHONPATH=os.pathsep.join(filter(None, sys.path)),
                    ),
                    **options,
                )
                if owner is not None:
                    os.close(owner)
                    owner = None
                os.close(parent_read)
                parent_read = None
                while supervisor.poll() is None:
                    self._collect_observations(directory)
                    if cancelled():
                        (directory / "cancel").touch(exist_ok=True)
                    if probe_service is not None and not cancelled():
                        probe_service(directory)
                    if history_service is not None and not cancelled():
                        history_service(directory)
                    if session_service is not None and not cancelled():
                        session_service(directory)
                    if run_state_service is not None and not cancelled():
                        run_state_service(directory)
                    yield None
            finally:
                os.close(parent_write)
                if owner is not None:
                    os.close(owner)
                if parent_read is not None:
                    os.close(parent_read)
                if supervisor is not None:
                    try:
                        supervisor.wait(timeout=10)
                    finally:
                        self._collect_observations(directory)
        return self.recover(execution_id)

    def _collect_observations(self, directory):
        from corsi.kernel.execution.worker_events import collect_worker_events

        request = directory / "request.json"
        if request.exists():
            collect_worker_events(self.events, directory, read(request).get("event_context"))

    def reconcile(self):
        """Require positive termination evidence for every previously launched call."""
        for directory in self.directory.iterdir():
            request = directory / "request.json"
            if directory.is_dir() and request.exists():
                self.recover(read(request)["execution_id"])

    @staticmethod
    def _recheck_legacy(directory, execution_id):
        owner = read(directory / "owner.json") if (directory / "owner.json").exists() else {}
        if owner.get("execution_id") != execution_id or type(owner.get("pid")) is not int:
            raise ExecutionUncertain("Legacy execution ownership cannot be reconstructed")
        scope = directory / "child-scopes"
        groups = {owner["pid"]}
        if scope.exists():
            groups.update(int(p.name) for p in scope.iterdir() if p.name.isdigit())
        # Read-only observation first: no signal is sent to historical PID values.
        proof = confirm_empty(groups, deadline=time.monotonic() + 5, terminate=False)
        if ProcessProbe().identity(owner["pid"]) is not None:
            raise ExecutionUncertain("Legacy worker identity remains ambiguous")
        proof.update(
            execution_id=execution_id,
            checked_at=time.time(),
            source="finished.json",
            historical=False,
        )
        publish(directory / "termination-recheck.json", proof, replace=True)

    def recover(self, execution_id):
        directory = self.directory / hashlib.sha256(execution_id.encode()).hexdigest()
        if not directory.exists():
            return None
        self._collect_observations(directory)
        with (directory / "owner.lock").open("a+b") as lock:
            try:
                if not lock_descriptor(lock.fileno(), blocking=False):
                    raise BlockingIOError("Lock is held")
            except BlockingIOError as exc:
                raise ExecutionUncertain("Previous execution still owns its lock") from exc
            if not (directory / "finished.json").exists():
                raise ExecutionUncertain("Execution termination is not confirmed")
            finished = read(directory / "finished.json")
            if finished["execution_id"] != execution_id:
                raise ValueError("Mismatched execution completion")
            proof = finished.get("termination")
            if proof is None:
                self._recheck_legacy(directory, execution_id)
            else:
                proof_error = "Execution termination proof is incomplete"
                if (
                    proof.get("schema_version") != 1
                    or not proof.get("confirmed")
                    or proof.get("empty_observations", 0) < 2
                ):
                    raise ExecutionUncertain(proof_error)
                if (
                    not proof.get("admission_closed")
                    or proof.get("in_flight") != 0
                    or not proof.get("direct_children_reaped")
                ):
                    raise ExecutionUncertain(proof_error)
            owner_path = directory / "owner.json"
            owner_info = read(owner_path) if owner_path.exists() else {}
            execution = dict(
                execution_id=execution_id,
                started_at=owner_info.get("started_at"),
                ended_at=finished.get("ended_at"),
                returncode=finished.get("returncode"),
                termination_reason=finished["status"],
                method=read(directory / "request.json")["method"],
            )
            if finished["execution_id"] != execution_id:
                raise ValueError("Mismatched execution completion")
            try:
                from corsi.substrate.sandbox.client import reconcile_scopes

                execution_artifacts = []
                audits = reconcile_scopes(
                    directory / "sandbox-scopes",
                    archive=self.events.archive if self.events is not None else None,
                    execution_artifacts=execution_artifacts,
                )
            except Exception as exc:
                raise ExecutionUncertain("Sandbox resource cleanup or evidence recovery is not confirmed") from exc
            if (directory / "result.json").exists() and finished["status"] in (
                "completed",
                "scheduler_exited",
                "cancelled",
            ):
                result = read(directory / "result.json")
                if result["execution_id"] != execution_id:
                    raise ValueError("Mismatched execution result")
                # Result publication/cleanup can finish after the deadline. The
                # method must have returned in time, even if the supervisor was
                # delayed and observed an already-exited Worker.
                request = read(directory / "request.json")
                deadline = request.get("deadline")
                if type(deadline) not in (int, float) or not math.isfinite(deadline):
                    raise ExecutionUncertain("Saved execution deadline is invalid")
                returned_at = result.get("ended_at")
                returned_on_time = (
                    type(returned_at) in (int, float) and math.isfinite(returned_at) and returned_at <= deadline
                )
                if result["status"] == "completed" and not returned_on_time:
                    result = dict(
                        result,
                        status="failed",
                        reason="Adapter exceeded its time limit",
                        fatal=True,
                        retryable=False,
                    )
                emit(
                    "execution_observed",
                    execution_id=execution_id,
                    status=result["status"],
                    **{k: v for k, v in execution.items() if k != "execution_id"},
                )
                return dict(
                    result,
                    execution=execution,
                    **({"sandbox_audits": audits} if audits else {}),
                    **({"sandbox_artifacts": execution_artifacts} if execution_artifacts else {}),
                )
            emit(
                "execution_observed",
                execution_id=execution_id,
                status="failed",
                reason=finished["status"],
            )
            recoverable_exit = finished["status"] == "scheduler_exited" or (
                finished["status"] == "failed"
                and not (directory / "result.json").exists()
                and (directory / "crash-retry.json").is_file()
            )
            return dict(
                execution=execution,
                **({"sandbox_audits": audits} if audits else {}),
                **({"sandbox_artifacts": execution_artifacts} if execution_artifacts else {}),
                execution_id=execution_id,
                status="failed",
                reason=finished["status"],
                fatal=execution["method"] == "grade" and finished["status"] == "timeout",
                retryable=recoverable_exit and read(directory / "request.json")["operator"].get("retry_safe", False),
                cancelled=finished["status"] == "cancelled",
            )


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        with worker_sdk_logging(sys.argv[2], read(Path(sys.argv[2]) / "request.json")):
            request = read(Path(sys.argv[2]) / "request.json")
            context = request.get("event_context")
            if context:
                from types import SimpleNamespace

                from corsi.substrate.storage.run_events import RunEvents, event_scope

                events = RunEvents(
                    SimpleNamespace(directory=Path(sys.argv[2]), run_id=context["run_id"]),
                    observation_options=dict(batch_size=1),
                )
                try:
                    with (
                        event_scope(events, context),
                        run_log_scope(sys.argv[2], context["run_id"], config=request),
                    ):
                        _work(sys.argv[2])
                finally:
                    events.close()
            else:
                _work(sys.argv[2])
    else:
        sink = AppendLog(Path(sys.argv[2]) / "supervisor.log", secrets_from())
        try:
            with redirect_stdout(sink), redirect_stderr(sink):
                try:
                    if sys.argv[1] == "supervise-windows":
                        _supervise_windows(sys.argv[2])
                    else:
                        _supervise(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
                except BaseException:
                    sink.write(traceback.format_exc())
                    raise
        finally:
            sink.close()
