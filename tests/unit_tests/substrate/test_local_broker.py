# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side Docker endpoint selection and diagnostic behavior."""

import csv
import json

import pytest

from corsi.substrate.sandbox import local_broker


@pytest.fixture
def docker_source(tmp_path):
    required = {
        ".dockerignore",
        "LICENSE",
        "Third_Party_Open_Source_Software_Notice.txt",
        "config/official_cases.json",
        "containers/agents/Dockerfile",
        "examples/hello_world/recipe.yaml",
        "examples/paper_refinement/recipe.yaml",
        "library/__init__.py",
        "adapters/benchmarks/searchqa/assets/source.json",
        "adapters/benchmarks/registry.py",
        "apps/rsi_lab/__init__.py",
        "pyproject.toml",
        "src/corsi/__init__.py",
        "src/corsi/reports/verify_experiment_pair.py",
        "src/corsi/reports/reference_scores.py",
        "uv.lock",
    }
    for name in required:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    return tmp_path, required


@pytest.mark.parametrize(
    ("target", "use_cache"),
    [
        ("framework", True),
        ("jiuwenswarm", False),
        ("jiuwenswarm", True),
    ],
)
def test_automatic_docker_build_receives_only_runtime_sources(
    docker_source,
    monkeypatch,
    target,
    use_cache,
):
    root, required = docker_source
    cache = root / "local source cache"
    monkeypatch.delenv("CORSI_JIUWENSWARM_SOURCE_CACHE", raising=False)
    if use_cache:
        (cache / "jiuwenswarm").mkdir(parents=True)
        monkeypatch.setenv("CORSI_JIUWENSWARM_SOURCE_CACHE", str(cache))
    public_example = "examples/.env.example"
    for name in (
        public_example,
        "docs/zh/how-to/tree-exploration.md",
        "experiments/experiment.yaml",
        "plugins/rsi-lab/frontend/dist/fonts/jetbrainsmono-OFL.txt",
        "tests/test_corsi.py",
        "tools/unrelated.py",
        "examples/.env",
        "examples/nested/.env.production",
        "examples/recipe.local.yaml",
        "examples/cannbench/grading.ssh.yaml",
        "examples/paper_refinement/.paper_cache/paper.pdf",
        "examples/.cache/data.json",
        "src/corsi/__pycache__/code.pyc",
        "src/corsi/code.pyc",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    digest = local_broker.source_digest(root)
    architecture = "amd64" if target == "jiuwenswarm" else "arm64"
    ref = f"corsi-runtime/{target}:{digest[:32]}-linux-{architecture}"
    ready = {
        "Id": "image-id",
        "Os": "linux",
        "Architecture": architecture,
        "Config": {"Labels": {"org.corsi.source": digest, "org.opencontainers.image.version": "0.0.1"}},
    }
    inspections = iter([None, ready])

    def inspect_image(image):
        assert image == ref
        return next(inspections)

    def build(command, **_kwargs):
        context = command[-1]
        assert context != root
        assert command[command.index("--file") + 1] == context / "containers/agents/Dockerfile"
        if target == "jiuwenswarm" and use_cache:
            assert command[command.index("--build-context") + 1] == f"jiuwenswarm-source-cache={cache}"
        else:
            assert "--build-context" not in command
        sent = {path.relative_to(context).as_posix() for path in context.rglob("*") if path.is_file()}
        assert sent == required | {public_example}
        for name in sent:
            assert (context / name).read_bytes() == (root / name).read_bytes()

    monkeypatch.setattr(local_broker, "inspect_image", inspect_image)
    monkeypatch.setattr(local_broker, "version", lambda _: "0.0.1")
    monkeypatch.setattr(local_broker, "docker", lambda *args: None)
    monkeypatch.setattr(local_broker, "run_supervised", build)
    assert local_broker.image(target, "linux/arm64", root, digest, lambda: False, False, probe=False) == "image-id"


@pytest.mark.parametrize(
    "name",
    [
        "LICENSE",
        "Third_Party_Open_Source_Software_Notice.txt",
        "adapters/benchmarks/searchqa/assets/source.json",
        "adapters/benchmarks/registry.py",
    ],
)
def test_docker_build_digest_includes_benchmark_inputs_and_licenses(docker_source, name):
    root, _ = docker_source
    original = local_broker.source_digest(root)
    (root / name).write_text("changed build input", encoding="utf-8")
    assert local_broker.source_digest(root) != original


@pytest.mark.parametrize("missing", ["LICENSE", "uv.lock", "containers/agents/Dockerfile", "config"])
def test_broker_reports_missing_source_input_before_preparing_image(docker_source, monkeypatch, missing):
    root, _ = docker_source
    path = root / missing
    if path.is_dir():
        (path / "official_cases.json").unlink()
        path.rmdir()
    else:
        path.unlink()
    monkeypatch.setattr(local_broker, "SOURCE", root)
    monkeypatch.setattr(local_broker, "engine", lambda: ("engine", "linux/arm64", "/dev/socket"))
    monkeypatch.setenv("CORSI_RUNTIME_DIR", str(root / "broker"))
    monkeypatch.setattr(local_broker, "image", lambda *_, **__: pytest.fail("Image preparation started"))

    with pytest.raises(RuntimeError, match="Required CO-RSI Docker build input") as error:
        local_broker.prepare([], set(), {}, probe=True)
    assert str(error.value).endswith(f": {missing}")


def test_broker_distinguishes_installed_wheel_from_source_checkout(tmp_path, monkeypatch):
    installed = tmp_path / "site-packages/corsi/substrate/sandbox"
    installed.mkdir(parents=True)
    (installed / "local_broker.py").touch()
    monkeypatch.setattr(local_broker, "SOURCE", tmp_path)
    assert local_broker.source_root() is None


@pytest.mark.parametrize(
    "platform,endpoint,operating_system,mount",
    [
        ("win32", "npipe:////./pipe/dockerDesktopLinuxEngine", "Docker Desktop", "/var/run/docker.sock"),
        ("darwin", "unix:///Users/person/.docker/run/docker.sock", "Docker Desktop", "/var/run/docker.sock"),
        ("linux", "unix:///home/person/.docker/desktop/docker.sock", "Docker Desktop", "/var/run/docker.sock"),
        ("linux", "unix:///run/user/1000/docker.sock", "Ubuntu", "/run/user/1000/docker.sock"),
    ],
)
def test_broker_socket_depends_on_daemon_not_host_transport(monkeypatch, platform, endpoint, operating_system, mount):
    monkeypatch.setattr(local_broker.sys, "platform", platform)
    monkeypatch.setenv("DOCKER_HOST", "ssh://unused")
    monkeypatch.setenv("DOCKER_CONTEXT", "selected")
    calls = []

    def docker(*args):
        calls.append(args[0])
        if args[0] == "context":
            return endpoint
        return json.dumps(
            dict(
                ID="same-engine",
                OSType="linux",
                Architecture="aarch64",
                OperatingSystem=operating_system,
            )
        )

    monkeypatch.setattr(local_broker, "docker", docker)
    assert local_broker.engine() == ("same-engine", "linux/arm64", mount)
    assert calls == ["context", "info"]


def test_remote_and_windows_engine_are_diagnosed_separately(monkeypatch):
    monkeypatch.setattr(local_broker.sys, "platform", "win32")
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_HOST", "ssh://engine")
    monkeypatch.setattr(local_broker, "docker", lambda *_: pytest.fail("must not contact remote Engine"))
    with pytest.raises(RuntimeError, match="remote Engine"):
        local_broker.engine()

    monkeypatch.setenv("DOCKER_HOST", "npipe:////./pipe/docker_engine")
    monkeypatch.setattr(
        local_broker,
        "docker",
        lambda *_: json.dumps(
            dict(
                ID="windows-engine",
                OSType="windows",
                Architecture="x86_64",
            )
        ),
    )
    with pytest.raises(RuntimeError, match="Switch Docker Desktop to Linux containers"):
        local_broker.engine()


def test_broker_mount_preserves_native_path_and_readonly():
    path = r"C:\Users\本地 用户\路径,含逗号"
    mount = local_broker.bind_mount(path, "/run/corsi-broker", readonly=True)
    assert next(csv.reader([mount])) == [
        "type=bind",
        "source=" + path,
        "target=/run/corsi-broker",
        "readonly",
    ]


def test_artifact_store_uses_the_engine_path_and_readonly_mount(tmp_path):
    directory = tmp_path.resolve()
    name = "CORSI_FIXTURE_ARTIFACTS"
    mount, spec, env, entry = local_broker.artifact_mount_args({name: str(directory)})
    assert (mount, env, entry) == ("--mount", "-e", f"{name}={directory}")
    assert next(csv.reader([spec])) == [
        "type=bind",
        f"source={directory}",
        f"target={directory}",
        "readonly",
    ]


def test_waiting_broker_lock_can_cancel_without_affecting_owner(tmp_path):
    with local_broker.locked(tmp_path, lambda: False):
        waiting = iter([False, True])
        with pytest.raises(InterruptedError, match="cancelled"):
            with local_broker.locked(tmp_path, lambda: next(waiting)):
                pytest.fail("contender obtained held lock")
    with local_broker.locked(tmp_path, lambda: False):
        assert (tmp_path / "prepare.lock").exists()


def test_broker_prepare_lock_is_released_on_process_exit(tmp_path):
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys; from filelock import lock_descriptor;"
            "f = open(sys.argv[1], 'ab');"
            "os._exit(0 if lock_descriptor(f.fileno(), blocking=False) else 1)",
            str(tmp_path / "prepare.lock"),
        ],
        check=True,
        timeout=10,
    )
    with local_broker.locked(tmp_path, lambda: False):
        assert (tmp_path / "prepare.lock").is_file()


@pytest.mark.parametrize("probe", [True, False])
@pytest.mark.parametrize("unsafe", ["directory", "auth", "policy.json", "link"])
def test_existing_broker_rejects_unsafe_credentials(tmp_path, monkeypatch, unsafe, probe):
    import hashlib
    import hmac
    import os

    if os.name != "posix":
        pytest.skip("POSIX credential modes and links")
    root = tmp_path / "broker 私有目录"
    root.mkdir(mode=0o700)
    monkeypatch.setenv("CORSI_RUNTIME_DIR", str(root))
    key = "test-identity"
    (root / "identity.key").write_text(key, encoding="utf-8")
    (root / "identity.key").chmod(0o600)
    identity = hmac.new(key.encode(), json.dumps(["engine", "image", {}, {}]).encode(), hashlib.sha256).hexdigest()
    credentials = root / identity
    credentials.mkdir(mode=0o700)
    for name in ("auth", "policy.json"):
        (credentials / name).touch(mode=0o600)
    if unsafe == "directory":
        credentials.chmod(0o755)
    elif unsafe == "link":
        (credentials / "auth").unlink()
        (credentials / "auth").symlink_to(root / "identity.key")
    else:
        (credentials / unsafe).chmod(0o644)
    monkeypatch.setattr(local_broker, "engine", lambda: ("engine", "linux/arm64", "/dev/socket"))
    monkeypatch.setattr(local_broker, "source_root", lambda: None)
    monkeypatch.setattr(local_broker, "image", lambda *_args, **_kwargs: "image")
    monkeypatch.setattr(
        local_broker,
        "owned_container",
        lambda *_: {
            "Image": "image",
            "State": {"Status": "running" if probe else "created", "Running": probe},
            "NetworkSettings": {"Ports": {"8081/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8080"}]}},
        },
    )
    monkeypatch.setattr(local_broker, "BrokerClient", lambda *_: pytest.fail("Unsafe credential read"))
    monkeypatch.setattr(local_broker, "docker", lambda *_: pytest.fail("Unsafe Broker start"))
    pinned = None if probe else dict(engine="engine", broker_image="image", images={}, source=None, identity=identity)
    with pytest.raises(RuntimeError, match="must be private"):
        local_broker.prepare([], set(), {}, pinned=pinned, probe=probe)
    assert (root / "prepare.lock").exists() is not probe


def test_probe_rejects_dangling_identity_key(tmp_path, monkeypatch):
    if local_broker.sys.platform == "win32":
        pytest.skip("POSIX credential links")
    root = tmp_path / "broker"
    root.mkdir(mode=0o700)
    (root / "identity.key").symlink_to(root / "missing")
    monkeypatch.setenv("CORSI_RUNTIME_DIR", str(root))
    monkeypatch.setattr(local_broker, "engine", lambda: ("engine", "linux/arm64", "/dev/socket"))
    monkeypatch.setattr(local_broker, "source_root", lambda: None)
    monkeypatch.setattr(local_broker, "image", lambda *_args, **_kwargs: "image")
    with pytest.raises(RuntimeError, match="must be private"):
        local_broker.prepare([], set(), {}, probe=True)
    assert not (root / "prepare.lock").exists()


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_a_new_broker_can_read_its_credentials_on_a_rootful_linux_engine(tmp_path, monkeypatch, platform):
    """Root without capabilities cannot read a non-root caller's 0600 credentials on rootful Linux Docker."""
    import os

    if os.name != "posix" or os.getuid() == 0:
        pytest.skip("A non-root POSIX caller")
    root = tmp_path / "broker"
    root.mkdir(mode=0o700)
    monkeypatch.setenv("CORSI_RUNTIME_DIR", str(root))
    monkeypatch.setattr(local_broker.sys, "platform", platform)
    monkeypatch.setattr(local_broker, "engine", lambda: ("engine", "linux/amd64", "/var/run/docker.sock"))
    monkeypatch.setattr(local_broker, "source_root", lambda: None)
    monkeypatch.setattr(local_broker, "image", lambda *_args, **_kwargs: "image")
    monkeypatch.setattr(local_broker, "owned_container", lambda *_: None)
    created = []

    def docker(*args, **_kwargs):
        if args[0] == "create":
            created.append(args)
            return "container"
        if args[0] == "start":
            raise RuntimeError("stop after create")
        return ""

    monkeypatch.setattr(local_broker, "docker", docker)
    with pytest.raises(RuntimeError, match="stop after create"):
        local_broker.prepare([], set(), {}, pinned=None, probe=False)
    (command,) = created
    added = [command[index + 1] for index, value in enumerate(command) if value == "--cap-add"]
    assert added == (["DAC_READ_SEARCH"] if platform == "linux" else [])
    assert "ALL" in command and "no-new-privileges" in command, "Every other capability stays dropped"
