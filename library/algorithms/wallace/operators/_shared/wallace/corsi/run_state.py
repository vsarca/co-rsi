# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's run state from inside a CO-RSI operator call.

Wallace's draws share state while they run: the tree (a proposer reads it at the start and its research subagents
at each call), the node harnesses, the research database (one draw's digesters write it while another draw's
subagents read it), the digesters' limit on model calls over every draw, and the content hashes that make a
repeated candidate a duplicate.  On CO-RSI the orchestrator holds all of it (``library.algorithms.wallace``) and
an operator call reaches it through ``ctx.run_state`` (``corsi.kernel.execution.run_state``): this module is that
call's side.  Every request is answered at once, so an update is visible to every call as soon as it is made, as in
Wallace.

Nothing here reads a path outside the call's own temporary folder: node harnesses and the tree come as data and are
written into a local mirror in Wallace's own file layout (``Mirror``), so Wallace's code reads them as it reads them
in its own runs.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

#: The pause between two tries of a lease another call holds.
_LEASE_POLL = 0.2


class RunStateError(RuntimeError):
    """The orchestrator refused a run-state request, or failed to answer it."""


class RunState:
    """``ctx.run_state``, with the request kinds of ``library.algorithms.wallace.host``.  Thread-safe."""

    def __init__(self, send: Callable[[dict], dict]) -> None:
        if send is None:
            raise RunStateError("Wallace's operators need ctx.run_state: run them with the wallace orchestrator")
        self._send = send

    def ask(self, op: str, **fields: Any) -> dict[str, Any]:
        answer = self._send(dict(op=op, **fields))
        if "error" in answer:
            raise RunStateError(f"{op}: {answer['error']}")
        return answer

    async def aask(self, op: str, **fields: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.ask, op, **fields)


class RemoteTaskDatabase:
    """``TaskDatabase``'s methods that Wallace's digesters, proposer and research subagents call, answered by the
    orchestrator's database.

    ``rows`` are the digests and summaries this call saved, in order: the call returns them in its result, so a
    resumed run, which rebuilds the database from committed results, saves them again.
    """

    def __init__(self, state: RunState) -> None:
        self.state = state
        self.layouts: str = state.ask("db", method="layouts")["value"]
        self.rows: list[dict[str, Any]] = []

    async def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return (await self.state.aask("db", method=method, args=list(args), kwargs=kwargs))["value"]

    async def get(self, node_id: str, task_id: str, *, episode_id: str = "") -> str | None:
        return await self._call("get", node_id, task_id, episode_id=episode_id)

    async def get_summary(self, node_id: str, task_id: str) -> str | None:
        return await self._call("get_summary", node_id, task_id)

    async def put(
        self,
        node_id: str,
        task_id: str,
        digest: str,
        *,
        digest_summary: str,
        digest_type: str = "failed",
        episode_id: str = "",
    ) -> None:
        row = dict(
            method="put",
            args=[node_id, task_id, digest],
            kwargs=dict(digest_summary=digest_summary, digest_type=digest_type, episode_id=episode_id),
        )
        await self._call(row["method"], *row["args"], **row["kwargs"])
        self.rows.append(row)

    async def update_summary(self, node_id: str, task_id: str, digest_summary: str, *, episode_id: str = "") -> None:
        row = dict(method="update_summary", args=[node_id, task_id, digest_summary], kwargs=dict(episode_id=episode_id))
        await self._call(row["method"], *row["args"], **row["kwargs"])
        self.rows.append(row)

    async def passed_episodes(self, node_id: str) -> dict[str, list[str]]:
        return await self._call("passed_episodes", node_id)

    async def query(self, sql_cmd: str) -> str:
        return await self._call("query", sql_cmd)

    async def overview(self, node_id: str, task_ids: Sequence[str], ancestors: Sequence[str] = ()) -> str:
        return await self._call("overview", node_id, list(task_ids), list(ancestors))

    async def surface_history(self, surfaces: Sequence[str], last_nodes: int) -> str:
        return await self._call("surface_history", list(surfaces), last_nodes)

    def close(self) -> None:
        """The orchestrator owns the database: nothing to close here."""


class Lease:
    """One of ``limit`` slots of the run-wide limit ``name``, held across every operator call of the run: Wallace's
    ``asyncio.Lock`` and ``asyncio.Semaphore`` objects that one engine process shares between its draws.

    The orchestrator releases a call's leases when the call ends, also when it fails or is stopped.
    """

    def __init__(self, state: RunState, name: str, limit: int = 1) -> None:
        self.state, self.name, self.limit = state, name, limit

    async def __aenter__(self) -> Lease:
        while not (await self.state.aask("lease", name=self.name, limit=self.limit))["granted"]:
            await asyncio.sleep(_LEASE_POLL)
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.state.aask("release", name=self.name)


class LeaseLocks(dict):
    """``DigesterSwarm._locks``: the lock of each digest key is a run-wide ``Lease``, so two draws' digesters never
    make the same digest at once, as in one Wallace process."""

    def __init__(self, state: RunState) -> None:
        super().__init__()
        self.state = state

    def setdefault(self, key: Any, default: Any = None) -> Lease:  # noqa: ARG002 - the lock is always a lease
        if key not in self:
            self[key] = Lease(self.state, "digest:" + json.dumps(list(key)))
        return self[key]


class RemoteSeenHarnesses:
    """``ProposerBase._seen``: the content hashes of every derived-from node and candidate the run's proposers were
    given or wrote, kept by the orchestrator, so a candidate that repeats one written by another draw is a
    duplicate, as in one Wallace process.  The candidates root Wallace passes is not used."""

    def __init__(self, state: RunState) -> None:
        self.state = state

    async def note(self, candidates_root: Path, content_sha256: str, owner: str) -> None:  # noqa: ARG002
        await self.state.aask("seen_note", sha=content_sha256, owner=owner)

    async def claim(self, candidates_root: Path, content_sha256: str, owner: str) -> str:  # noqa: ARG002
        return (await self.state.aask("seen_claim", sha=content_sha256, owner=owner))["earlier"]


class Mirror:
    """A local copy, in Wallace's file layout, of what the orchestrator holds: node harnesses and the tree state.

    Each node harness is ``<root>/harness/<snapshot>/package/`` with a harness refs file beside it, as Wallace's
    runs keep a node; the tree state is ``<root>/tree_state.yaml``, its harness refs and diff paths pointing into the
    mirror.  Snapshots never change, so each is copied once.  Safe to use from several threads (research subagents
    run at once): copies and refreshes take turns, and ``tree_state.yaml`` is replaced whole.
    """

    def __init__(self, state: RunState, root: Path, *, role: str = "solver") -> None:
        self.state, self.root, self.role = state, Path(root), role
        self._copied: set[str] = set()
        self._lock = threading.RLock()
        #: Node id -> snapshot id, from the last tree state.
        self.snapshots: dict[str, str] = {}

    @property
    def tree_state_path(self) -> Path:
        return self.root / "tree_state.yaml"

    def refs_path(self, snapshot_id: str) -> Path:
        return self.root / "harness" / snapshot_id / "harness_refs.yaml"

    def package(self, snapshot_id: str) -> Path:
        return self.refs_path(snapshot_id).parent / "package"

    def harness(self, snapshot_id: str) -> str:
        """The refs path of ``snapshot_id``'s harness, copied here first if it is not yet."""
        refs = self.refs_path(snapshot_id)
        with self._lock:
            if snapshot_id not in self._copied:
                files = self.state.ask("files", snapshot=snapshot_id)["files"]
                write_package(self.package(snapshot_id), files)
                refs.write_text(
                    yaml.safe_dump({"version": 1, "harness_refs": {self.role: "package"}}, sort_keys=False),
                    encoding="utf-8",
                )
                self._copied.add(snapshot_id)
        return str(refs)

    def node_harness(self, node_id: str) -> str:
        """The refs path of the harness of tree node ``node_id``, as the tree state now has it."""
        with self._lock:
            self.refresh()
            return self.harness(self.snapshots[node_id])

    def refresh(self, *, with_diffs_of: Sequence[str] = ()) -> dict[str, Any]:
        """Read the tree state, rewrite its harness refs into the mirror, and save it as ``tree_state.yaml``.

        The nodes' harnesses are copied when first read (``harness``, ``node_harness``); the change diffs of
        ``with_diffs_of`` are written beside their harnesses, where their commits then point.
        """
        with self._lock:
            answer = self.state.ask("tree", diffs=list(with_diffs_of))
            self.snapshots = dict(answer["snapshots"])
            refs_of = {node_id: str(self.refs_path(snapshot)) for node_id, snapshot in self.snapshots.items()}
            diff_of = {}
            for node_id, text in answer["diffs"].items():
                path = self.refs_path(self.snapshots[node_id]).parent / "change.diff"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                diff_of[node_id] = str(path)
            state = _rewrite(answer["state"], refs_of, diff_of)
            self.root.mkdir(parents=True, exist_ok=True)
            staged = self.tree_state_path.with_suffix(".yaml.tmp")
            staged.write_text(yaml.safe_dump(state, sort_keys=False, allow_unicode=True), encoding="utf-8")
            os.replace(staged, self.tree_state_path)
            return state


def write_package(package: Path, files: dict[str, str]) -> None:
    """Write a snapshot's files (path -> base64 bytes) as a package folder, replacing any earlier copy."""
    if package.exists():
        shutil.rmtree(package)
    for relative, encoded in files.items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(encoded))
    package.mkdir(parents=True, exist_ok=True)


def _rewrite(value: Any, refs_of: dict[str, str], diff_of: dict[str, str]) -> Any:
    """``value`` with each node's or commit's ``harness_refs_path`` (and ``diff_path``, when its diff was written)
    pointing into the mirror, found by the ``node_id`` beside it."""
    if isinstance(value, list):
        return [_rewrite(item, refs_of, diff_of) for item in value]
    if not isinstance(value, dict):
        return value
    value = {key: _rewrite(item, refs_of, diff_of) for key, item in value.items()}
    node_id = value.get("node_id")
    if isinstance(node_id, str):
        if "harness_refs_path" in value and node_id in refs_of:
            value["harness_refs_path"] = refs_of[node_id]
        if value.get("diff_path") and node_id in diff_of:
            value["diff_path"] = diff_of[node_id]
    return value
