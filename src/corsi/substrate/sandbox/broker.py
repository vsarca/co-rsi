# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Finite Docker lifecycle operations with persistent execution ownership.

Run this trusted service inside a Linux container. Its clients use HTTP on all
host platforms; only this service is permitted to mount the Docker socket.
"""

import base64
import hashlib
import hmac
import json
import math
import os
import shutil
import threading
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlencode

from .docker_api import DockerAPI, DockerError
from .execution_artifacts import collect, start_log_capture
from .options import (
    RESOURCE_DEFAULTS,
    broker_options,
    deployment_artifact_limit,
    deployment_resources,
    docker_resources,
    effective_artifact_limit,
    effective_resources,
    resource_options,
)
from .payload import (
    ARTIFACT_CHUNK,
    ARTIFACT_LIMIT,
    ARTIFACT_LIMIT_CAPABILITY,
    ARTIFACT_RETENTION,
    HISTORY_REQUEST_BYTES,
    HISTORY_RESPONSE_BYTES,
    audit_from_logs,
    decode_files,
    pack_files,
    relative_path,
    unpack_files,
    validate_call_budget,
)


class BrokerUncertain(RuntimeError):
    """Ownership or termination cannot be established; do not replace execution."""


def scope_token(secret, run_id, execution_id):
    return hmac.new(secret.encode(), json.dumps([run_id, execution_id]).encode(), hashlib.sha256).hexdigest()


def validate_request(request):
    required = {
        "run_id",
        "execution_id",
        "task_id",
        "profile",
        "deadline",
        "image",
        "argv",
        "files",
        "result_paths",
        "gateway_ref",
    }
    optional = {
        "container_resources",
        "model_request_timeout",
        "model_roles",
        "execution_artifacts",
        "worker_history",
        "max_artifact_bytes",
        "max_calls",
        "sandbox_hook",
    }
    if not isinstance(request, dict) or not required <= request.keys() <= required | optional:
        raise ValueError("Invalid sandbox request fields")
    if "sandbox_hook" in request and not isinstance(request["sandbox_hook"], bool):
        raise ValueError("Invalid sandbox_hook flag")
    for key in ("run_id", "execution_id", "task_id", "image", "gateway_ref"):
        if not isinstance(request[key], str) or not request[key] or len(request[key]) > 512:
            raise ValueError("Invalid sandbox identity")
    if request["profile"] != "container":
        raise ValueError("Broker only accepts the container profile")
    if type(request["deadline"]) not in (int, float) or not math.isfinite(request["deadline"]):
        raise ValueError("Invalid fixed sandbox deadline")
    argv = request["argv"]
    if not isinstance(argv, list) or not 0 < len(argv) <= 256:
        raise ValueError("Invalid sandbox argv")
    if any(not isinstance(value, str) or "\x00" in value or len(value) > 65536 for value in argv):
        raise ValueError("Invalid sandbox argv")
    files = decode_files(request["files"])
    if "worker_history" in request:
        task = json.loads(files.get("corsi-task-request.json", "{}"))
        history_enabled = (
            request["worker_history"] is True and isinstance(task, dict) and task.get("worker_history") is True
        )
        if not history_enabled or task.get("backend") != "liteagent" or task.get("worker_operation") != "edit":
            raise ValueError("Worker history is only available to the bound LiteAgent edit")
    if not isinstance(request["result_paths"], list) or len(request["result_paths"]) > 64:
        raise ValueError("Invalid sandbox result manifest")
    for path in request["result_paths"]:
        relative_path(path)
    if "max_calls" in request and (type(request["max_calls"]) is not int or request["max_calls"] < 1):
        raise ValueError("Invalid Task model call limit")
    broker_options(request)
    return request


def _mark_interrupted_files(artifacts):
    for row in artifacts:
        if row["required"] and row["complete"]:
            row.update(complete=False, reason="task_interrupted")


class Broker:
    def __init__(
        self, directory, secret, gateways, images, *, engine=None, resource_limits=None, max_artifact_bytes=None
    ):
        if not isinstance(secret, str) or len(secret) < 32:
            raise ValueError("Broker requires a random authentication secret")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.directory / "runs").mkdir(exist_ok=True, mode=0o700)
        self.secret, self.gateways = secret, gateways
        self.resource_limits = (
            deployment_resources()
            if resource_limits is None
            else resource_options(dict(RESOURCE_DEFAULTS, **resource_limits))
        )
        self.max_artifact_bytes = (
            deployment_artifact_limit()
            if max_artifact_bytes is None
            else effective_artifact_limit({}, max_artifact_bytes)
        )
        self.images = dict(images) if isinstance(images, dict) else dict.fromkeys(images)
        self.engine = engine if engine is not None else DockerAPI()
        self.lock = threading.RLock()
        self.execution_locks = {}
        self.log_captures = {}

    def health(self):
        return dict(
            capabilities=["execution_artifacts_v1", ARTIFACT_LIMIT_CAPABILITY],
            max_artifact_bytes=self.max_artifact_bytes,
        )

    def _lock(self, run_id, execution_id):
        with self.lock:
            return self.execution_locks.setdefault(self._key(run_id, execution_id), threading.RLock())

    @staticmethod
    def _key(run_id, execution_id):
        return hashlib.sha256(json.dumps([run_id, execution_id]).encode()).hexdigest()

    def _save(self, key, record):
        record["updated_at"] = time.time()
        target = self.directory / (key + ".json")
        temporary = target.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(record, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
        descriptor = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _bind_run_policy(self, request, image_id):
        key = "runs/" + hashlib.sha256(request["run_id"].encode()).hexdigest()
        path = self.directory / (key + ".json")
        checks = [("images", request["image"], image_id)]
        if request.get("sandbox_hook") is not True:
            gateway = self.gateways[request["gateway_ref"]]
            public_gateway = dict(gateway, llm={k: v for k, v in gateway["llm"].items() if k != "api_key"})
            fingerprint = hashlib.sha256(json.dumps(public_gateway, sort_keys=True).encode()).hexdigest()
            checks.append(("gateways", request["gateway_ref"], fingerprint))
        with self.lock:
            policy = json.loads(path.read_text()) if path.exists() else dict(images={}, gateways={})
            for section, identity, value in checks:
                previous = policy[section].get(identity)
                if previous is not None and previous != value:
                    raise ValueError("Sandbox run policy changed; start a new run")
                policy[section][identity] = value
            self._save(key, policy)

    def _load(self, run_id, execution_id):
        key = self._key(run_id, execution_id)
        path = self.directory / (key + ".json")
        if not path.exists():
            raise ValueError("Unknown sandbox execution")
        return key, json.loads(path.read_text())

    def _owned(self, record, role, *, absent=False):
        if role not in record["resources"]:
            if absent:
                return None
            raise BrokerUncertain("Managed Docker resource is not recorded")
        name = record["resources"][role]
        kind = "networks" if role == "network" else "containers"
        suffix = "" if role == "network" else "/json"
        try:
            info = self.engine.json("GET", f"/{kind}/{name}{suffix}")
        except DockerError as error:
            if error.status == 404 and absent:
                return None
            raise BrokerUncertain("Managed Docker resource cannot be inspected") from error
        labels = info.get("Labels", {}) if role == "network" else info.get("Config", {}).get("Labels", {})
        expected = dict(record["labels"], **{"corsi.role": role})
        if any(labels.get(k) != v for k, v in expected.items()):
            raise BrokerUncertain("Docker resource ownership does not match")
        saved_id = record.get("resource_ids", {}).get(role)
        if saved_id is not None and info.get("Id") != saved_id:
            raise BrokerUncertain("Managed Docker resource identity changed")
        return info

    @staticmethod
    def _view(record):
        fields = (
            "run_id",
            "execution_id",
            "task_id",
            "profile",
            "status",
            "resources",
            "image_id",
            "cleanup_confirmed",
        )
        optional = ("container_resources", "max_artifact_bytes")
        return {key: record[key] for key in fields} | {key: record[key] for key in optional if key in record}

    @staticmethod
    def task_mounts(request):
        return []

    def create(self, request):
        request = validate_request(request)
        resources_config = effective_resources(request.get("container_resources", {}), self.resource_limits)
        with self._lock(request["run_id"], request["execution_id"]):
            key = self._key(request["run_id"], request["execution_id"])
            digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            if (self.directory / (key + ".json")).exists():
                _, previous = self._load(request["run_id"], request["execution_id"])
                if previous["digest"] != digest:
                    raise ValueError("Conflicting sandbox execution payload")
                # A crashed create never restarts from scratch under the same identity.
                if previous["status"] == "creating":
                    raise BrokerUncertain("Interrupted creation requires owned-resource cleanup")
                return self._view(previous)
            if "execution_artifacts" in request:
                artifact_limit = effective_artifact_limit(request, self.max_artifact_bytes)
            sandbox_hook = request.get("sandbox_hook") is True
            allowed_gateway = sandbox_hook or request["gateway_ref"] in self.gateways
            if request["image"] not in self.images or not allowed_gateway:
                raise ValueError("Sandbox image or gateway is not allowed")
            gateway = None
            if not sandbox_hook:
                gateway = dict(self.gateways[request["gateway_ref"]], warn_unknown_usage=True)
                if "max_calls" in request:
                    validate_call_budget(None, request["max_calls"], gateway["max_calls"])
                    gateway["max_calls"] = request["max_calls"]
            if time.time() >= request["deadline"]:
                raise TimeoutError("Sandbox deadline reached before creation")
            image_ref = self.images[request["image"]] or request["image"]
            image_path = quote(image_ref, safe="")
            image = self.engine.json("GET", f"/images/{image_path}/json")["Id"]
            mounts = self.task_mounts(request)
            self._bind_run_policy(request, image)
            name = "corsi-sb-" + key[:32]
            labels = {
                "corsi.run": request["run_id"],
                "corsi.execution": request["execution_id"],
                "corsi.task": request["task_id"],
            }
            fields = ("run_id", "execution_id", "task_id", "profile", "deadline", "result_paths", "gateway_ref")
            record = {key: request[key] for key in fields}
            if "execution_artifacts" in request:
                record["execution_artifacts"] = request["execution_artifacts"]
                record["max_artifact_bytes"] = artifact_limit
            if request.get("worker_history"):
                record["worker_history"] = True
            if sandbox_hook:
                record["sandbox_hook"] = True
            resources_map = (
                dict(task=name)
                if sandbox_hook
                else dict(task=name, gateway=name + "-gateway", network=name + "-network")
            )
            record.update(
                digest=digest,
                image_id=image,
                status="creating",
                labels=labels,
                created_at=time.time(),
                resources=resources_map,
                cleanup_confirmed=False,
                container_resources=resources_config,
            )
            self._save(key, record)
            resources = record["resources"]

            def created(role, path, body):
                value = self.engine.json("POST", path, body)
                record.setdefault("resource_ids", {})[role] = value["Id"]
                self._save(key, record)

            try:
                if not sandbox_hook:
                    created(
                        "network",
                        "/networks/create",
                        dict(
                            Name=resources["network"],
                            Internal=True,
                            Driver="bridge",
                            Labels=dict(labels, **{"corsi.role": "network"}),
                        ),
                    )
                    from .gateways import chat

                    code = Path(chat.__file__).read_text()
                    base = dict(
                        Image=image,
                        Cmd=[],
                        HostConfig=dict(
                            CapDrop=["ALL"],
                            SecurityOpt=["no-new-privileges"],
                            Memory=128 * 1024**2,
                            PidsLimit=128,
                            LogConfig={
                                "Type": "json-file",
                                "Config": {"max-size": "16m", "max-file": "1"},
                            },
                            ReadonlyRootfs=True,
                            Tmpfs={"/tmp": "rw,noexec,nosuid,nodev,size=16m"},
                            NetworkMode="bridge",
                            Sysctls={"net.ipv4.ip_forward": "0", "net.ipv6.conf.all.forwarding": "0"},
                        ),
                    )
                    gateway_query = urlencode({"name": resources["gateway"]})
                    created(
                        "gateway",
                        f"/containers/create?{gateway_query}",
                        dict(
                            base,
                            Entrypoint=["/opt/corsi-env/bin/python", "-B", "-u", "-c", code],
                            Env=[
                                "PYTHONDONTWRITEBYTECODE=1",
                                "CORSI_GATEWAY_AUDIT_STDOUT=1",
                                "CORSI_GATEWAY_CONFIG=" + json.dumps(gateway),
                            ],
                            Labels=dict(labels, **{"corsi.role": "gateway"}),
                            Healthcheck=dict(
                                Test=[
                                    "CMD",
                                    "/opt/corsi-env/bin/python",
                                    "-c",
                                    "import socket; socket.create_connection(('model-egress',8080),1).close()",
                                ],
                                Interval=200000000,
                                Timeout=1000000000,
                                Retries=10,
                            ),
                        ),
                    )
                    self.engine.json(
                        "POST",
                        f"/networks/{resources['network']}/connect",
                        dict(Container=resources["gateway"], EndpointConfig={"Aliases": ["model-egress"]}),
                    )
                    self.engine.json("POST", f"/containers/{resources['gateway']}/start")
                    until = min(request["deadline"], time.time() + 120)  # local: slow Docker host
                    while time.time() < until:
                        state = self._owned(record, "gateway")["State"]
                        if state.get("Health", {}).get("Status") == "healthy":
                            break
                        time.sleep(0.1)
                    else:
                        raise TimeoutError("Sandbox gateway did not become ready")
                task_query = urlencode({"name": resources["task"]})
                task_env = [
                    "HOME=/tmp/home",
                    "PYTHONDONTWRITEBYTECODE=1",
                    *(
                        []
                        if sandbox_hook
                        else [
                            "OPENAI_API_KEY=task-local-placeholder",
                            "OPENAI_BASE_URL=http://model-egress:8080/v1",
                        ]
                    ),
                    "CORSI_TASK_REQUEST=/tmp/task/corsi-task-request.json",
                ]
                created(
                    "task",
                    f"/containers/create?{task_query}",
                    dict(
                        Image=image,
                        Entrypoint=request["argv"],
                        Cmd=[],
                        WorkingDir="/tmp/task",
                        Env=task_env,
                        HostConfig=dict(
                            NetworkMode="none" if sandbox_hook else resources["network"],
                            CapDrop=["ALL"],
                            SecurityOpt=["no-new-privileges"],
                            **(
                                {"ReadonlyRootfs": True, "Tmpfs": {"/tmp": "rw,noexec,nosuid,nodev,size=16m"}}
                                if sandbox_hook
                                else {}
                            ),
                            **docker_resources(resources_config),
                            Init=True,
                            **({"Mounts": mounts} if mounts else {}),
                            LogConfig={
                                "Type": "json-file",
                                "Config": {"max-size": "16m", "max-file": "1"},
                            },
                        ),
                        Labels=dict(labels, **{"corsi.role": "task"}),
                    ),
                )
                self.engine.request(
                    "PUT",
                    f"/containers/{resources['task']}/archive?path=/tmp",
                    pack_files(request["files"]),
                    archive=True,
                )
                record["status"] = "ready"
                self._save(key, record)
            except Exception:
                record["status"] = "setup_failed"
                self._save(key, record)
                raise
            return self._view(record)

    def start(self, run_id, execution_id):
        with self._lock(run_id, execution_id):
            key, record = self._load(run_id, execution_id)
            if record["status"] in ("running", "finished", "deleted"):
                return self._view(record)
            if record["status"] != "ready":
                raise BrokerUncertain("Sandbox cannot start from its recorded state")
            if time.time() >= record["deadline"]:
                raise TimeoutError("Sandbox deadline reached before start")
            self._owned(record, "task")
            if "gateway" in record["resources"]:
                if self._owned(record, "gateway")["State"].get("Health", {}).get("Status") != "healthy":
                    raise BrokerUncertain("Sandbox gateway is not healthy")
            record["status"] = "starting"
            self._save(key, record)
            if "execution_artifacts" in record:
                self.log_captures[key] = start_log_capture(
                    self.engine,
                    record["resources"]["task"],
                    self._artifact_directory(key),
                    timeout=max(30, record["deadline"] - time.time() + 5),
                    limit=record.get("max_artifact_bytes", ARTIFACT_LIMIT),
                )
            self.engine.json("POST", f"/containers/{record['resources']['task']}/start")
            record["status"] = "running"
            self._save(key, record)
            return self._view(record)

    def wait(self, run_id, execution_id):
        with self._lock(run_id, execution_id):
            key, record = self._load(run_id, execution_id)
            if "result" in record:
                return dict(self._view(record), result=record["result"])
            if record["status"] not in ("running", "starting"):
                raise BrokerUncertain("Sandbox has no running execution")
            info = self._owned(record, "task")
            state = info["State"]
            if state.get("Running") and time.time() >= record["deadline"]:
                record["timed_out"] = True
                self._save(key, record)
                self.engine.json("POST", f"/containers/{record['resources']['task']}/kill")
                return dict(self._view(record), timed_out=True)
            if state.get("Running"):
                if "gateway" in record["resources"]:
                    gateway_state = self._owned(record, "gateway")["State"]
                    if not gateway_state.get("Running") or gateway_state.get("Health", {}).get("Status") != "healthy":
                        record["gateway_failed"] = True
                        self._save(key, record)
                        self.engine.json("POST", f"/containers/{record['resources']['task']}/kill")
                return self._view(record)
            if record["status"] == "starting" and state.get("Status") == "created":
                raise BrokerUncertain("Task start was not confirmed")
            self._finish_log_capture(key)
            from datetime import datetime

            from .payload import MAX_BYTES

            finished_at = state.get("FinishedAt")
            if finished_at:
                finished = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
                if finished.timestamp() > record["deadline"]:
                    record["timed_out"] = True

            artifacts = None
            if "execution_artifacts" in record:
                logs, artifacts = collect(
                    self.engine,
                    record["resources"]["task"],
                    self._artifact_directory(key),
                    record["execution_artifacts"],
                    limit=record.get("max_artifact_bytes", ARTIFACT_LIMIT),
                )
            else:
                logs = self.engine.request(
                    "GET",
                    f"/containers/{record['resources']['task']}/logs?stdout=1&stderr=1&tail=10000",
                )
            if len(logs) > MAX_BYTES:
                raise ValueError("Sandbox logs exceed limit")

            files = {}
            for path in record["result_paths"]:
                archive_path = quote(PurePosixPath("/tmp/task", relative_path(path)).as_posix(), safe="")
                raw = self.engine.request(
                    "GET",
                    f"/containers/{record['resources']['task']}/archive?path={archive_path}",
                )
                basename = path.rsplit("/", 1)[-1]
                values = unpack_files(raw, basename)
                for name, value in values.items():
                    target = path + name.removeprefix(basename)
                    if target in files:
                        raise ValueError("Overlapping sandbox result paths")
                    files[target] = value
                    if sum(len(v) for v in files.values()) > MAX_BYTES * 2:
                        raise ValueError("Combined sandbox result payload exceeds limit")
            decode_files(files)
            if "gateway" in record["resources"]:
                audit = self._gateway_audit(record)
            else:
                audit = {
                    "corsi-gateway-audit.json": base64.b64encode(
                        b'{"records":[],"violations":[],"stopped":false}'
                    ).decode()
                }
            if record.get("gateway_failed"):
                raise BrokerUncertain("Model gateway failed during execution")
            record.update(
                status="finished",
                result=dict(
                    exit_code=state["ExitCode"],
                    logs=base64.b64encode(logs).decode(),
                    files=files,
                    audit=audit,
                    timed_out=record.get("timed_out", False),
                ),
            )
            if state.get("OOMKilled"):
                record["result"]["failure_kind"] = "container_oom"
            elif record.get("timed_out"):
                record["result"]["failure_kind"] = "execution_timeout"
            elif state["ExitCode"] != 0:
                record["result"]["failure_kind"] = "task_exit"
            if artifacts is not None:
                record["result"]["execution_artifacts"] = artifacts
                if record.get("timed_out") or record.get("task_interrupted"):
                    _mark_interrupted_files(artifacts)
                if any(row["required"] and not row["complete"] for row in artifacts):
                    record["result"].setdefault("failure_kind", "evidence_incomplete")
            self._save(key, record)
            return dict(self._view(record), result=record["result"])

    def _artifact_directory(self, key):
        return self.directory / (key + ".artifacts")

    def worker_history(self, run_id, execution_id, *, sequence, response=None):
        """Relay only the fixed mailbox of the owned editing Task."""
        if type(sequence) is not int or not 1 <= sequence <= 9999:
            raise ValueError("Invalid Worker history sequence")
        with self._lock(run_id, execution_id):
            _, record = self._load(run_id, execution_id)
            if not record.get("worker_history"):
                raise ValueError("Worker history was not bound to this execution")
            if record["status"] != "running" or time.time() >= record["deadline"]:
                return {}
            if not self._owned(record, "task")["State"].get("Running"):
                return {}
            root = f"/containers/{record['resources']['task']}/archive"
            stem = f"{sequence:04d}"
            mailbox = root + "?path=/tmp/task/history/"
            name = stem + ".request.json"
            if response is not None:
                if not isinstance(response, dict):
                    raise ValueError("Expected Worker history result")
                data = json.dumps(response, ensure_ascii=False, allow_nan=False).encode()
                if len(data) > HISTORY_RESPONSE_BYTES:
                    raise ValueError("Worker history reply exceeds limit")
                for path in ("/tmp/task", "/tmp/task/history"):
                    with self.engine.stream(root + "?path=" + path, method="HEAD") as stat:
                        info = json.loads(base64.b64decode(stat.headers["X-Docker-Container-Path-Stat"]))
                        if info["linkTarget"] or not info["mode"] & (1 << 31):
                            raise ValueError("Invalid Worker history mailbox")
                try:
                    with self.engine.stream(mailbox + name, method="HEAD") as stat:
                        info = json.loads(base64.b64decode(stat.headers["X-Docker-Container-Path-Stat"]))
                        if info["linkTarget"] or not 0 < info["size"] <= HISTORY_REQUEST_BYTES:
                            raise ValueError("Invalid pending Worker history request")
                    if sequence > 1:
                        previous = f"{sequence - 1:04d}.response.ready"
                        with self.engine.stream(mailbox + previous, method="HEAD"):
                            pass
                except DockerError as error:
                    if error.status == 404:
                        raise ValueError("No matching Worker history request") from error
                    raise
                ready = stem + ".response.ready"
                try:
                    with self.engine.stream(mailbox + ready, method="HEAD"):
                        return {}  # A retry can follow a completed PUT whose HTTP reply was lost.
                except DockerError as error:
                    if error.status != 404:
                        raise
                # Docker extracts the complete reply before publishing the last tar member.
                files = {stem + ".response.json": base64.b64encode(data).decode(), ready: ""}
                self.engine.request(
                    "PUT",
                    root + "?path=/tmp/task",
                    pack_files(files, directory_name="history"),
                    archive=True,
                )
                return {}
            try:
                with self.engine.stream(mailbox + name) as stream:
                    raw = stream.read(HISTORY_REQUEST_BYTES + 10240 + 1)
            except DockerError as error:
                if error.status == 404:
                    return {}
                raise
            if len(raw) > HISTORY_REQUEST_BYTES + 10240:
                raise ValueError("Worker history request archive exceeds limit")
            value = base64.b64decode(unpack_files(raw, name)[name], validate=True)
            if len(value) > HISTORY_REQUEST_BYTES:
                raise ValueError("Worker history request exceeds limit")
            return {"query": json.loads(value)}

    def _finish_log_capture(self, key):
        active = self.log_captures.get(key)
        if active is None:
            return
        thread, cancel = active
        thread.join(timeout=5)
        if thread.is_alive():
            cancel()
            thread.join(timeout=1)
            if thread.is_alive():
                raise BrokerUncertain("Task output capture has not closed")
        self.log_captures.pop(key)

    def artifact(self, run_id, execution_id, *, artifact_id, offset, limit):
        if any(type(value) is not int for value in (artifact_id, offset, limit)):
            raise ValueError("Invalid artifact range")
        if artifact_id < 0 or offset < 0 or not 1 <= limit <= ARTIFACT_CHUNK:
            raise ValueError("Invalid artifact range")
        with self._lock(run_id, execution_id):
            key, record = self._load(run_id, execution_id)
            rows = record.get("result", {}).get("execution_artifacts", record.get("interrupted_artifacts", ()))
            if not record["cleanup_confirmed"] or record.get("artifacts_released"):
                raise ValueError("Execution artifacts are unavailable")
            if artifact_id >= len(rows) or rows[artifact_id]["sha256"] is None:
                raise ValueError("Unknown execution artifact")
            size = rows[artifact_id]["retained_bytes"]
            if offset > size:
                raise ValueError("Invalid artifact offset")
            with (self._artifact_directory(key) / str(artifact_id)).open("rb") as stream:
                stream.seek(offset)
                return dict(data=base64.b64encode(stream.read(min(limit, size - offset))).decode())

    def release_artifacts(self, run_id, execution_id, *, expired=False):
        with self._lock(run_id, execution_id):
            key, record = self._load(run_id, execution_id)
            if not record["cleanup_confirmed"] or "execution_artifacts" not in record:
                raise ValueError("Execution artifacts cannot be released")
            if expired and time.time() - record.get("artifacts_retained_at", time.time()) < ARTIFACT_RETENTION:
                return {}
            if not record.get("artifacts_released"):
                record["artifacts_released"] = True
                record["artifacts_expired"] = expired
                self._save(key, record)
            directory = self._artifact_directory(key)
            if directory.exists():
                shutil.rmtree(directory)
            return dict(artifacts_released=True)

    def expire_artifacts(self, record):
        retained_at = record.get("artifacts_retained_at")
        if retained_at is not None and time.time() - retained_at >= ARTIFACT_RETENTION:
            scope = record["run_id"], record["execution_id"]
            if not record.get("artifacts_released") or self._artifact_directory(self._key(*scope)).exists():
                self.release_artifacts(*scope, expired=True)

    def logs(self, run_id, execution_id):
        with self._lock(run_id, execution_id):
            _, record = self._load(run_id, execution_id)
            return dict(
                self._view(record),
                result=record.get("result"),
                **(
                    {"interrupted_artifacts": record["interrupted_artifacts"]}
                    if "interrupted_artifacts" in record
                    else {}
                ),
                **({"artifacts_expired": True} if record.get("artifacts_expired") else {}),
                interrupted_audit=record.get("interrupted_audit"),
                audit_missing=record.get("audit_missing", False),
            )

    def _gateway_audit(self, record):
        """Read the newest audit even when Docker split it into log fragments."""
        self._owned(record, "gateway")
        name = record["resources"]["gateway"]
        for tail in (1, 8, 64, 512):
            raw = self.engine.request("GET", f"/containers/{name}/logs?stdout=1&stderr=0&tail={tail}")
            try:
                return audit_from_logs(raw, require_latest=True)
            except ValueError:
                continue
        raise ValueError("Latest gateway audit is unavailable")

    def _interrupted_gateway_audit(self, record):
        return self._gateway_audit(record)

    def _capture_interrupted_gateway_audit(self, record):
        if "result" in record or "interrupted_audit" in record:
            return False
        if "gateway" not in record["resources"]:
            record["audit_missing"] = True
            return True
        try:
            record["interrupted_audit"] = self._interrupted_gateway_audit(record)
        except (DockerError, BrokerUncertain, ValueError):
            record["audit_missing"] = True
        return True

    def delete(self, run_id, execution_id):
        with self._lock(run_id, execution_id):
            key = self._key(run_id, execution_id)
            if not (self.directory / (key + ".json")).exists():
                # Tombstone closes the race with a delayed create request.
                record = dict(
                    run_id=run_id,
                    execution_id=execution_id,
                    task_id="cancelled-before-create",
                    profile="container",
                    digest=None,
                    image_id=None,
                    status="deleted",
                    resources={},
                    cleanup_confirmed=True,
                    audit_missing=True,
                )
                self._save(key, record)
                return self._view(record)
            key, record = self._load(run_id, execution_id)
            if record["cleanup_confirmed"]:
                return self._view(record)
            task = self._owned(record, "task", absent=True)
            interrupted = task is not None and task["State"].get("Running")
            if interrupted:
                if "execution_artifacts" in record:
                    record["task_interrupted"] = True
                    self._save(key, record)
                self.engine.json("POST", f"/containers/{record['resources']['task']}/kill")
                cleanup_deadline = time.monotonic() + 60  # local: slow Docker host
                while self._owned(record, "task")["State"].get("Running"):
                    if time.monotonic() >= cleanup_deadline:
                        raise BrokerUncertain("Task termination was not confirmed")
                    time.sleep(0.05)
            task_started = task is not None and task["State"].get("Status") != "created"
            if (
                task_started
                and "execution_artifacts" in record
                and not any(field in record for field in ("result", "interrupted_artifacts"))
            ):
                self._finish_log_capture(key)
                _, rows = collect(
                    self.engine,
                    record["resources"]["task"],
                    self._artifact_directory(key),
                    record["execution_artifacts"],
                    limit=record.get("max_artifact_bytes", ARTIFACT_LIMIT),
                    inline=False,
                )
                if any(record.get(reason) for reason in ("task_interrupted", "timed_out", "gateway_failed")):
                    _mark_interrupted_files(rows)
                record["interrupted_artifacts"] = rows
                self._save(key, record)
            if self._capture_interrupted_gateway_audit(record):
                self._save(key, record)
            for role in ("task", "gateway", "network"):
                if self._owned(record, role, absent=True) is None:
                    continue
                kind = "networks" if role == "network" else "containers"
                suffix = "" if role == "network" else "?force=1&v=1"
                self.engine.request("DELETE", f"/{kind}/{record['resources'][role]}{suffix}")
                if self._owned(record, role, absent=True) is not None:
                    raise BrokerUncertain("Sandbox deletion was not confirmed")
            record.update(status="deleted", cleanup_confirmed=True)
            self.log_captures.pop(key, None)
            if "execution_artifacts" in record:
                record["artifacts_retained_at"] = time.time()
            self._save(key, record)
            return self._view(record)
