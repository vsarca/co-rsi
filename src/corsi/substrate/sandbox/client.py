# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Portable Broker client: no Docker transport or host process APIs."""

import base64
import hashlib
import hmac
import http.client
import json
import os
import posixpath
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

from corsi.contracts.records import ArtifactRef, ExecutionArtifactManifest

from .options import ROLE_UPSTREAM_CAPABILITY, effective_artifact_limit, uses_role_upstreams
from .payload import ARTIFACT_CHUNK, ARTIFACT_LIMIT, ARTIFACT_LIMIT_CAPABILITY, MAX_BYTES


class SandboxError(RuntimeError):
    pass


class _TransientBrokerError(SandboxError):
    pass


class _HealthUnsupported(SandboxError):
    pass


class BrokerClient:
    def __init__(self, url, secret):
        parsed = urlsplit(url)
        url_error = "Invalid Broker service URL"
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(url_error)
        if parsed.username or parsed.password:
            raise ValueError(url_error)
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise ValueError(url_error)
        if not isinstance(secret, str) or len(secret) < 32:
            raise ValueError("Broker authentication secret is required")
        self.url, self.secret = parsed, secret

    def health(self):
        """Return readiness metadata when the server supports the health operation."""
        try:
            return self.call("health", dict(run_id="cli-preflight", execution_id="health"))
        except _HealthUnsupported:
            return {}

    def call(self, operation, request):
        # Only idempotent recovery operations may be repeated after an ambiguous
        # transport failure. Each request has a 15s socket timeout; at most 3
        # attempts are made. Authentication/ownership errors are never retried.
        attempts = (
            3
            if operation
            in {
                "wait",
                "delete",
                "logs",
                "artifact",
                "release_artifacts",
                "worker_history",
            }
            else 1
        )
        attempt = 1
        while True:
            try:
                return self._call_once(operation, request)
            except (
                _TransientBrokerError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
            ) as exc:
                if attempt == attempts:
                    if isinstance(exc, _TransientBrokerError):
                        raise SandboxError(str(exc)) from exc
                    raise
                time.sleep(0.2 * attempt)
                attempt += 1

    def _call_once(self, operation, request):
        if operation not in {
            "create",
            "start",
            "wait",
            "logs",
            "delete",
            "health",
            "artifact",
            "release_artifacts",
            "worker_history",
        }:
            raise ValueError("Unsupported Broker operation")
        token = hmac.new(
            self.secret.encode(),
            json.dumps([request["run_id"], request["execution_id"]]).encode(),
            hashlib.sha256,
        ).hexdigest()
        connection_type = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        connection = connection_type(self.url.hostname, self.url.port, timeout=300)  # local: slow Docker host
        try:
            connection.request(
                "POST",
                posixpath.join("/v1", operation),
                json.dumps(request).encode(),
                {"Content-Type": "application/json", "Authorization": "Bearer " + token},
            )
            response = connection.getresponse()
            response_limit = (ARTIFACT_CHUNK * 4 // 3 + 128) if operation == "artifact" else MAX_BYTES * 4
            raw = response.read(response_limit + 1)
            if len(raw) > response_limit:
                raise SandboxError("Broker response exceeds limit")
            if response.status != 200:
                if operation == "health" and response.status in (400, 404, 405, 501):
                    raise _HealthUnsupported("Broker health operation is unavailable")
                error = _TransientBrokerError if response.status in (408, 429, 500, 502, 503, 504) else SandboxError
                raise error(f"Broker {operation} failed (HTTP {response.status}); retain execution identity")
            return json.loads(raw)
        finally:
            connection.close()

    def execute(self, request, *, cancelled=lambda: False, artifact_archive=None):
        artifacts = "execution_artifacts" in request
        role_upstreams = uses_role_upstreams(request.get("model_roles", {}))
        if artifacts or role_upstreams:
            health = self.health()
            capabilities = health.get("capabilities", ())
            if role_upstreams and ROLE_UPSTREAM_CAPABILITY not in capabilities:
                raise SandboxError(f"Broker lacks {ROLE_UPSTREAM_CAPABILITY}")
        if artifacts:
            if "execution_artifacts_v1" not in capabilities:
                raise SandboxError("Broker lacks execution_artifacts_v1")
            if "max_artifact_bytes" in request:
                if ARTIFACT_LIMIT_CAPABILITY not in capabilities:
                    raise SandboxError(f"Broker lacks {ARTIFACT_LIMIT_CAPABILITY}")
                effective_artifact_limit(request, health.get("max_artifact_bytes"))
        scope = {k: request[k] for k in ("run_id", "execution_id")}
        receipt = None
        record = dict(scope, url=self.url.geturl(), cleanup_confirmed=False)
        if artifact_archive is not None:
            if artifact_archive.run_id != request["run_id"] or "execution_artifacts" not in request:
                raise ValueError("Unexpected execution artifact archive")
            record["artifact_directory"] = str(artifact_archive.directory)
        scope_directory = os.environ.get("CORSI_SANDBOX_SCOPES")
        if scope_directory:
            directory = Path(scope_directory)
            directory.mkdir(parents=True, exist_ok=True)
            receipt = directory / (hashlib.sha256(json.dumps(scope).encode()).hexdigest() + ".json")
            save_scope(receipt, record)
        result = None
        try:
            self.call("create", request)
            self.call("start", scope)
            while True:
                if cancelled():
                    raise SandboxError("Sandbox execution cancelled")
                result = self.call("wait", scope)
                if "result" in result:
                    break
                if time.time() >= request["deadline"]:
                    raise SandboxError("Sandbox execution deadline reached")
                time.sleep(0.1)
        finally:
            cleanup = self.call("delete", scope)
            if not cleanup.get("cleanup_confirmed"):
                raise SandboxError("Sandbox cleanup is not confirmed")
            if receipt is not None:
                record["cleanup_confirmed"] = True
                save_scope(receipt, record)
                record = capture_audit(self, scope, receipt, record)
        result = dict(result, cleanup_confirmed=True)
        if artifact_archive is not None:
            if any(result.get(key) != request[key] for key in ("run_id", "execution_id", "task_id")):
                raise SandboxError("Execution artifact receipt belongs to another Task")
            manifest, references = self.collect_artifacts(result, artifact_archive, cancelled=cancelled)
            imported = dict(manifest=manifest, references=references)
            if receipt is not None:
                save_scope(receipt, dict(record, execution_artifacts=imported))
            result["archived_execution_artifacts"] = imported
        return result

    def collect_artifacts(
        self,
        receipt,
        archive,
        *,
        cancelled=lambda: False,
    ) -> tuple[ExecutionArtifactManifest, list[ArtifactRef]]:
        """Publish a durable manifest and bytes before acknowledging Broker retention."""
        from corsi.substrate.storage._archive_storage import read_regular

        scope = {key: receipt[key] for key in ("run_id", "execution_id")}
        if scope["run_id"] != archive.run_id or not receipt["cleanup_confirmed"]:
            raise ValueError("Artifact receipt does not belong to this archive")
        token = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
        prefix = posixpath.join("execution-artifacts", token)
        manifest_path = posixpath.join(prefix, "manifest.json")
        try:
            prior = read_regular(archive.directory, manifest_path)
        except FileNotFoundError:
            prior = None
        expired = receipt.get("artifacts_expired") and (
            prior is None or any(row["reason"] == "retention_expired" for row in json.loads(prior)["artifacts"])
        )
        rows = (receipt.get("result") or {}).get("execution_artifacts")
        if rows is None:
            rows = receipt["interrupted_artifacts"]
        if not isinstance(rows, list) or not 1 <= len(rows) <= 9:
            raise ValueError("Invalid execution artifact manifest")
        entries = []
        limit = effective_artifact_limit({}, receipt.get("max_artifact_bytes", ARTIFACT_LIMIT))
        for artifact_id, row in enumerate(rows):
            if expired and row["sha256"] is not None:
                row = dict(row, retained_bytes=0, sha256=None, complete=False, reason="retention_expired")
            length, digest = row["retained_bytes"], row["sha256"]
            if row["id"] != artifact_id or type(length) is not int or not 0 <= length <= limit:
                raise ValueError("Invalid execution artifact slot or length")
            ref = None
            if digest is not None:
                if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
                    raise ValueError("Invalid execution artifact digest")
                ref = dict(path=posixpath.join(prefix, str(artifact_id)), sha256=digest)
            entries.append(dict(row, reference=ref))
        manifest = dict(
            **scope,
            task_id=receipt["task_id"],
            visibility="private",
            complete=all(row["complete"] or not row["required"] for row in entries),
            artifacts=entries,
        )
        encoded = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
        references = [row["reference"] for row in entries if row["reference"] is not None]
        if prior is None:
            for row in entries:
                if row["reference"] is not None:
                    archive.write_artifact_stream(
                        row["reference"]["path"],
                        self._artifact_chunks(scope, row["id"], row["retained_bytes"], cancelled),
                        length=row["retained_bytes"],
                        sha256=row["sha256"],
                    )
        elif prior == encoded:
            archive.validate_artifacts(references)
        else:
            raise ValueError("Conflicting archived execution artifact manifest")
        reference = archive.write_artifact_stream(
            manifest_path, (encoded,), length=len(encoded), sha256=hashlib.sha256(encoded).hexdigest()
        )
        try:
            self.call("release_artifacts", scope)
        except (SandboxError, OSError, http.client.HTTPException):
            # The archive owns this result now. The Broker can expire its copy.
            pass
        return manifest, [reference, *references]

    def _artifact_chunks(self, scope, artifact_id, length, cancelled):
        for offset in range(0, length, ARTIFACT_CHUNK):
            if cancelled():
                raise SandboxError("Execution artifact download cancelled")
            limit = min(ARTIFACT_CHUNK, length - offset)
            result = self.call("artifact", dict(scope, artifact_id=artifact_id, offset=offset, limit=limit))
            block = base64.b64decode(result["data"], validate=True)
            if len(block) != limit:
                raise ValueError("Incomplete execution artifact range")
            yield block


def save_scope(path, record):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(record, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    if os.name == "posix":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def capture_audit(client, scope, path, record, *, observation=None):
    from .audit import decode_audit

    if observation is None:
        observation = client.call("logs", scope)
    deleted_before_create = (
        observation.get("task_id") == "cancelled-before-create"
        and observation.get("status") == "deleted"
        and observation.get("cleanup_confirmed") is True
    )
    if deleted_before_create and observation.get("resources") == {} and observation.get("image_id") is None:
        # The broker's tombstone prevents a delayed create from admitting this scope.
        record = dict(record, not_admitted=True)
        audit = {"records": []}
    else:
        audit = decode_audit(observation)
    captured = dict(record, audit=audit, audit_saved=True)
    save_scope(path, captured)
    return captured


def reconcile_scopes(directory, *, archive=None, execution_artifacts=None):
    """Called only after the owning Worker has positively terminated."""
    for path in sorted(Path(directory).glob("*.json")):
        record = json.loads(path.read_text())
        has_artifact_receipt = "artifact_directory" in record
        if has_artifact_receipt:
            if (
                archive is None
                or archive.run_id != record["run_id"]
                or Path(record["artifact_directory"]).resolve() != archive.directory.resolve()
            ):
                raise ValueError("Recovered artifact receipt is outside the run archive")
        pending = has_artifact_receipt and "execution_artifacts" not in record
        if pending or not record["cleanup_confirmed"] or not record.get("audit_saved"):
            client = client_from_environment()
            if client.url.geturl() != record["url"]:
                raise SandboxError("Broker endpoint changed during execution recovery")
            scope = {key: record[key] for key in ("run_id", "execution_id")}
            if not record["cleanup_confirmed"]:
                result = client.call("delete", scope)
                if not result.get("cleanup_confirmed"):
                    raise SandboxError("Sandbox cleanup is not confirmed")
                record = dict(record, cleanup_confirmed=True)
                save_scope(path, record)
            observation = client.call("logs", scope)
            if not record.get("audit_saved"):
                record = capture_audit(client, scope, path, record, observation=observation)
            if pending:
                rows = (observation.get("result") or {}).get("execution_artifacts")
                imported = None
                if rows is not None or observation.get("interrupted_artifacts") is not None:
                    manifest, references = client.collect_artifacts(observation, archive)
                    imported = dict(manifest=manifest, references=references)
                record = dict(record, execution_artifacts=imported)
                save_scope(path, record)
        if execution_artifacts is not None and record.get("execution_artifacts"):
            execution_artifacts.append(record["execution_artifacts"])
    from .audit import saved_audits

    return saved_audits(directory)


def client_from_environment():
    return BrokerClient(
        os.environ["CORSI_BROKER_URL"],
        Path(os.environ["CORSI_BROKER_SECRET_FILE"]).read_text().strip(),
    )
