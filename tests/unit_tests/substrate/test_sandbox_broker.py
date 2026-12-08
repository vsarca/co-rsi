# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Broker protocol, ownership and crash windows; does not prove Docker isolation."""

import base64
import io
import json
import tarfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from corsi.substrate.sandbox.broker import BrokerUncertain, scope_token
from corsi.substrate.sandbox.client import BrokerClient, SandboxError
from corsi.substrate.sandbox.docker_api import DockerError
from corsi.substrate.sandbox.service import expire
from tests.support.sandbox_broker import SECRET, Broker, Engine, request, service


def test_expiry_retries_failed_cleanup_without_blocking_peers(tmp_path, monkeypatch, caplog):
    sensitive = "private-lease-token"
    monkeypatch.setenv("TEST_API_KEY", sensitive)
    record = dict(deadline=time.time() - 1, cleanup_confirmed=False, status="created", run_id="run")
    (tmp_path / "a-malformed.json").write_text("null")
    (tmp_path / "broken.json").write_text(json.dumps(dict(record, execution_id=f"failed-{sensitive}")))
    healthy = tmp_path / "healthy.json"
    healthy.write_text(json.dumps(dict(record, execution_id="healthy")))
    seen = []

    def delete(run_id, execution_id):
        seen.append(execution_id)
        if execution_id != "healthy":
            raise OSError("diagnostics must not echo the failure body")
        healthy.unlink()

    ticks = iter((False, False, False, True))
    directory = SimpleNamespace(glob=lambda pattern: sorted(tmp_path.glob(pattern)))
    expire(
        SimpleNamespace(directory=directory, delete=delete),
        SimpleNamespace(wait=lambda seconds: next(ticks)),
    )

    assert seen[:3] == [f"failed-{sensitive}", f"failed-{sensitive}", "healthy"]
    assert seen.count(f"failed-{sensitive}") == 6
    assert seen.count("healthy") == 1 and not healthy.exists()
    assert caplog.text.count("Expired sandbox cleanup failed") == 1
    assert "run_id='run'" in caplog.text and "failed-[REDACTED]" in caplog.text
    assert sensitive not in caplog.text and "failure body" not in caplog.text


@pytest.fixture
def broker(tmp_path):
    return Broker(
        tmp_path,
        SECRET,
        {"model": dict(llm=dict(api_key="gateway-only-secret"))},
        ["local:test"],
        engine=Engine(),
    )


def test_roundtrip_keeps_socket_and_key_out_of_task_and_cleans(broker):
    broker.images["local:test"] = "registry.example/team/task:v1"
    with service(broker) as url:
        result = BrokerClient(url, SECRET).execute(request())
    assert result["cleanup_confirmed"] and result["result"]["exit_code"] == 0
    assert not broker.engine.resources
    assert ("GET", "/images/registry.example%2Fteam%2Ftask%3Av1/json", None) in broker.engine.calls
    created = [(urlsplit(path), body) for _, path, body in broker.engine.calls if path.startswith("/containers/create")]
    (gateway_path, gateway), (task_path, task) = created
    assert gateway_path.path == task_path.path == "/containers/create"
    task_name = task["HostConfig"]["NetworkMode"].removesuffix("-network")
    assert parse_qs(task_path.query) == {"name": [task_name]}
    assert parse_qs(gateway_path.query) == {"name": [f"{task_name}-gateway"]}
    assert gateway["HostConfig"]["ReadonlyRootfs"] is True
    assert "/tmp" in gateway["HostConfig"]["Tmpfs"]
    assert "gateway-only-secret" in json.dumps(gateway["Env"])
    assert "gateway-only-secret" not in json.dumps(task)
    assert not task["HostConfig"].get("Binds") and not task.get("Volumes")
    assert task["HostConfig"]["NetworkMode"].endswith("-network")
    assert "gateway-only-secret" not in "".join(p.read_text() for p in broker.directory.glob("*.json"))


def test_repeated_create_reuses_resource_and_conflicting_body_fails(broker):
    payload = request()
    first = broker.create(payload)
    count = len(broker.engine.calls)
    assert broker.create(payload) == first
    assert len(broker.engine.calls) == count
    with pytest.raises(ValueError, match="Conflicting"):
        broker.create(dict(payload, argv=["different"]))


def test_worker_history_replies_require_matching_ordered_requests(broker, monkeypatch):
    task = dict(backend="liteagent", worker_operation="edit", worker_history=True)
    payload = dict(
        request(),
        worker_history=True,
        files={
            "corsi-task-request.json": base64.b64encode(json.dumps(task).encode()).decode(),
        },
    )
    state = broker.create(payload)
    scope = (payload["run_id"], payload["execution_id"])
    broker.start(*scope)
    broker.engine.resources[state["resources"]["task"]]["State"]["Running"] = True
    mailbox = {"/tmp/task", "/tmp/task/history", "/tmp/task/history/0002.request.json"}

    @contextmanager
    def stream(url, *, method):
        assert method == "HEAD"
        path = url.split("?path=", 1)[1]
        if path not in mailbox:
            raise DockerError(404)
        meta = dict(linkTarget="", mode=1 << 31 if path.endswith(("task", "history")) else 0, size=2)
        yield SimpleNamespace(
            headers={
                "X-Docker-Container-Path-Stat": base64.b64encode(json.dumps(meta).encode()).decode(),
            }
        )

    monkeypatch.setattr(broker.engine, "stream", stream, raising=False)
    with pytest.raises(ValueError, match="No matching"):
        broker.worker_history(*scope, sequence=1, response={})
    with pytest.raises(ValueError, match="No matching"):
        broker.worker_history(*scope, sequence=2, response={})
    mailbox.add("/tmp/task/history/0001.response.ready")
    before = len([call for call in broker.engine.calls if call[0] == "PUT"])
    broker.worker_history(*scope, sequence=2, response={"content": "public Train"})
    (_, _, encoded) = [call for call in broker.engine.calls if call[0] == "PUT"][before]
    with tarfile.open(fileobj=io.BytesIO(encoded), mode="r:") as archive:
        assert archive.getnames() == ["history", "history/0002.response.json", "history/0002.response.ready"]
    mailbox.add("/tmp/task/history/0002.response.ready")
    broker.worker_history(*scope, sequence=2, response={"content": "public Train"})
    assert len([call for call in broker.engine.calls if call[0] == "PUT"]) == before + 1


def test_foreign_labels_prevent_resource_deletion(broker):
    state = broker.create(request())
    task = broker.engine.resources[state["resources"]["task"]]
    task["Config"]["Labels"]["corsi.run"] = "foreign"
    with pytest.raises(BrokerUncertain, match="ownership"):
        broker.delete("run", "execution")
    assert state["resources"]["task"] in broker.engine.resources


def test_creation_intent_survives_response_loss_without_recreation(broker):
    payload = request()
    original = broker.engine.request

    def fail(method, path, body=None, **kwargs):
        result = original(method, path, body, **kwargs)
        if path.startswith("/containers/create"):
            raise ConnectionError("response lost")
        return result

    broker.engine.request = fail
    with pytest.raises(ConnectionError):
        broker.create(payload)
    count = len(broker.engine.calls)
    assert broker.create(payload)["status"] == "setup_failed"
    assert len(broker.engine.calls) == count
    broker.engine.request = original
    assert broker.delete("run", "execution")["cleanup_confirmed"]
    assert not broker.engine.resources


def test_cleanup_failure_never_reports_success(broker):
    broker.create(request())
    broker.engine.conflict = True
    with pytest.raises(DockerError):
        broker.delete("run", "execution")
    assert not broker.logs("run", "execution")["cleanup_confirmed"]


def test_authentication_and_whitelist_block_without_docker_calls(broker):
    with service(broker) as url:
        client = BrokerClient(url, "wrong-secret" * 4)
        with pytest.raises(SandboxError, match="403"):
            client.call("create", request())
        with pytest.raises(ValueError):
            client.call("exec", request())
    assert not broker.engine.calls


@pytest.mark.parametrize("path", ["/create", "/v1/create?extra=1", "/v1/exec"])
def test_service_rejects_operations_outside_exact_routes(broker, path):
    payload = request()
    token = scope_token(SECRET, payload["run_id"], payload["execution_id"])
    with service(broker) as url:
        call = urllib.request.Request(
            f"{url}{path}",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {token}"},
        )
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(call, timeout=2)
    assert error.value.code == 400
    assert not broker.engine.calls


@pytest.mark.parametrize(
    "extra",
    [dict(privileged=True), dict(mounts=["/"]), dict(profile="restricted"), dict(deadline=0)],
)
def test_denied_setup_never_starts_task(broker, extra):
    with pytest.raises((ValueError, TimeoutError)):
        broker.create(dict(request(), **extra))
    assert not broker.engine.calls


def test_gateway_failure_terminates_running_task(broker):
    state = broker.create(request())
    broker.start("run", "execution")
    task = broker.engine.resources[state["resources"]["task"]]
    task["State"].update(Running=True, Status="running")
    broker.engine.resources[state["resources"]["gateway"]]["State"]["Running"] = False
    broker.wait("run", "execution")
    assert task["State"]["Running"] is False
    with pytest.raises(BrokerUncertain, match="gateway failed"):
        broker.wait("run", "execution")
    assert broker.delete("run", "execution")["cleanup_confirmed"]


def test_run_policy_cannot_change_between_executions(broker):
    payload = request()
    broker.create(payload)
    broker.delete("run", "execution")
    broker.gateways["model"]["llm"]["model_name"] = "changed"
    with pytest.raises(ValueError, match="policy changed"):
        broker.create(dict(payload, execution_id="next"))
    assert not broker.engine.resources


def test_cancelled_client_confirms_owned_cleanup(broker):
    with service(broker) as url:
        with pytest.raises(SandboxError, match="cancelled"):
            BrokerClient(url, SECRET).execute(request(), cancelled=lambda: True)
    assert not broker.engine.resources
    assert broker.logs("run", "execution")["cleanup_confirmed"]


def test_delete_before_create_prevents_late_orphan(broker):
    payload = request()
    assert broker.delete("run", "execution")["cleanup_confirmed"]
    with pytest.raises(ValueError, match="Conflicting"):
        broker.create(payload)
    assert not broker.engine.calls


def test_executor_blocks_until_broker_cleanup_is_confirmed(broker, tmp_path, monkeypatch):
    from corsi.kernel.execution.supervisor import ExecutionUncertain, ProcessExecutor

    auth = tmp_path / "auth"
    auth.write_text(SECRET)
    monkeypatch.setenv("CORSI_BROKER_SECRET_FILE", str(auth))
    broker.engine.conflict = True
    with service(broker) as url:
        monkeypatch.setenv("CORSI_BROKER_URL", url)
        executor = ProcessExecutor(tmp_path / "executions")
        with pytest.raises(ExecutionUncertain, match="Sandbox resource cleanup"):
            executor.execute(
                "outer",
                dict(module="tests.support.container_timeout", name="ContainerWorker"),
                "run",
                [request()],
                timeout=5,
            )
        assert broker.engine.resources
        broker.engine.conflict = False
        assert executor.recover("outer")["status"] == "failed"
        assert not broker.engine.resources


def test_a_failed_broker_operation_is_logged_with_its_cause(broker, monkeypatch, caplog):
    """The client sees only a generic 503; the Broker's log keeps the cause, without secrets."""

    def delete(run_id, execution_id):
        raise DockerError(409, f"network has active endpoints ({SECRET})")

    monkeypatch.setattr(broker, "delete", delete)
    with service(broker) as url:
        client = BrokerClient(url, SECRET)
        with pytest.raises(SandboxError, match="503"):
            client.call("delete", dict(run_id="run", execution_id="execution"))
    assert "Broker /v1/delete failed" in caplog.text and "network has active endpoints" in caplog.text
    assert "DockerError" in caplog.text and SECRET not in caplog.text


def test_a_docker_error_keeps_dockers_reason():
    from corsi.substrate.sandbox.docker_api import _reason

    error = DockerError(409, _reason(b'{"message": "error while removing network: has active endpoints"}'))
    assert error.status == 409 and "has active endpoints" in str(error)
    assert _reason(b"not json") == "" and str(DockerError(404)) == "Docker operation failed (HTTP 404)"
