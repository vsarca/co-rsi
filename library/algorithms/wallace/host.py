# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The run state a Wallace run's draws share, held by the orchestrator and served to its operator calls.

Wallace's draws read and update shared state while they run (the operators' side is
``library.algorithms.wallace.operators._shared.wallace.corsi.run_state``).  The orchestrator owns it here, and answers
each call's requests through the ``run_state`` handler its search gives the call (``corsi.kernel.execution.run_state``):

- ``settings``: Wallace's settings (the orchestrator's config, ``config.py``);
- ``tree``: Wallace's tree state, as it saves it in ``tree_state.yaml``, with the snapshot of each node and, on
  request, the change diffs of some nodes;
- ``files``: a snapshot's files, as Scope shows them to operators;
- ``reports``: Train episode reports, as operators may see Train feedback (``operator_feedback``);
- ``tasks``: the training task ids and the task wrapper (``cleaner.find_wrapper``);
- ``db``: the research database's methods (``TaskDatabase``);
- ``lease``/``release``: run-wide locks and limits (``corsi.run_state.Lease``);
- ``seen_note``/``seen_claim``: the content hashes behind Wallace's duplicate rule;
- ``candidate``: the measured candidate a placement call places.

Nothing here is journaled.  The orchestrator commits what rebuilds it (the tree, the snapshots, the database rows each
Diagnose result returned, each Optimize result's proposal record) and rebuilds it on resume (``apply_diagnosis``,
``apply_proposal``).  Without an interruption every update is visible to every call at once, as in one Wallace
process.
"""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import tempfile
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from corsi.substrate.evaluation.evaluator import operator_feedback
from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import Wrapper
from library.algorithms.wallace.operators._shared.wallace.digester_core.database import TaskDatabase

#: The research database's methods an operator may call, and ``layouts``.
_DB_METHODS = frozenset(
    {"get", "get_summary", "put", "update_summary", "passed_episodes", "query", "overview", "surface_history"}
)


class WallaceHost:
    """The orchestrator's side of a Wallace run's shared state, in a temporary folder of its own.

    ``<root>/harness/<snapshot>/`` holds node harnesses in Wallace's layout (placement writes its diffs there);
    ``<root>/run/`` holds what Wallace's database reads to fill its node tables (``tree_state.yaml`` and each
    candidate's ``proposer/record.json``); ``<root>/db/`` is the database.
    """

    def __init__(self, runtime: Any, *, role: str = "solver") -> None:
        self.runtime = runtime
        self.role = role
        #: Wallace's settings, as operators read them (``WallaceCall``).
        self.settings: dict[str, Any] = {}
        self.root = Path(tempfile.mkdtemp(prefix="corsi-wallace-"))
        (self.root / "run").mkdir()
        self.db = TaskDatabase(self.root / "db")
        #: Wallace's tree state, as ``tree_state.yaml`` holds it (``WallaceOrchestrator`` keeps it current).
        self.state: dict[str, Any] = {}
        #: Node id -> snapshot id.
        self.snapshots: dict[str, str] = {}
        self.task_ids: tuple[str, ...] = ()
        self.wrapper = Wrapper()
        #: Candidate id -> the measured candidate awaiting placement (``CandidateResult`` state).
        self.candidates: dict[str, dict[str, Any]] = {}
        #: Content hash -> the node or candidate that has it (``_SeenHarnesses``).
        self.owners: dict[str, str] = {}
        #: Lease name -> the call keys holding it.
        self.leases: dict[str, list[str]] = {}
        #: An episode's key, as operators name it (``ep:<node>:<task>:r<n>``) -> its evaluation id.
        self.evaluation_id: Callable[[str], str] = str
        self._copied: set[str] = set()

    def close(self) -> None:
        self.db.close()
        shutil.rmtree(self.root, ignore_errors=True)

    # -- node harnesses ---------------------------------------------------------------------------------------------

    def harness(self, snapshot_id: str) -> str:
        """The refs path of ``snapshot_id``'s harness, copied into ``<root>/harness`` first if it is not yet."""
        refs = self.root / "harness" / snapshot_id / "harness_refs.yaml"
        if snapshot_id not in self._copied:
            package = refs.parent / "package"
            if package.exists():
                shutil.rmtree(package)
            for relative, content in self.runtime.view(snapshot_id).files.items():
                path = package / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            package.mkdir(parents=True, exist_ok=True)
            refs.write_text(yaml.safe_dump({"version": 1, "harness_refs": {self.role: "package"}}), encoding="utf-8")
            self._copied.add(snapshot_id)
        return str(refs)

    # -- the state a resumed run rebuilds ---------------------------------------------------------------------------

    def apply_diagnosis(self, rows: list[dict[str, Any]]) -> None:
        """Save a Diagnose call's database rows again; a row already saved is not saved twice (``TaskDatabase``)."""
        for row in rows:
            if row.get("method") in ("put", "update_summary"):
                _run(getattr(self.db, row["method"])(*row["args"], **row["kwargs"]))

    def apply_proposal(
        self, candidate_id: str, derived_from_id: str, outcome: Mapping[str, Any], record: Mapping[str, Any]
    ) -> None:
        """Note an Optimize call's content hashes, and keep its record where the database reads a node's changes."""
        if outcome.get("parent_content_sha256"):
            self.owners.setdefault(outcome["parent_content_sha256"], derived_from_id)
        if outcome.get("status") == "success" and outcome.get("content_sha256"):
            self.owners.setdefault(outcome["content_sha256"], candidate_id)
        path = self.root / "run" / "candidates" / candidate_id / "proposer" / "record.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(record), ensure_ascii=False), encoding="utf-8")

    def sync_nodes(self) -> None:
        """Refill the database's node tables from the tree state, as Wallace does after each saved tree."""
        (self.root / "run" / "tree_state.yaml").write_text(
            yaml.safe_dump(self.state, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        self.db._upload_nodes(self.root / "run")  # noqa: SLF001 - what Wallace's sync_on_progress runs

    def release(self, key: str) -> None:
        """Release every lease the call ``key`` holds: it ended, finished, failed or stopped."""
        for holders in self.leases.values():
            while key in holders:
                holders.remove(key)

    # -- requests ---------------------------------------------------------------------------------------------------

    def handler(self, key: str) -> Callable[[dict], dict]:
        """The ``run_state`` handler of the call ``key``."""
        return lambda request: self.answer(key, request)

    def answer(self, key: str, request: Mapping[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op == "settings":
            return dict(self.settings)
        if op == "tree":
            return self._tree(request.get("diffs") or [])
        if op == "files":
            files = self.runtime.view(str(request["snapshot"])).files
            return dict(files={path: base64.b64encode(content).decode("ascii") for path, content in files.items()})
        if op == "reports":
            ids = [str(item) for item in request["ids"]]
            if any(not item.startswith("ep:") for item in ids):
                raise ValueError("Only Wallace's Train episodes are served")
            reports = [operator_feedback(self.runtime.evaluation_report(self.evaluation_id(item))) for item in ids]
            return dict(reports=reports)
        if op == "tasks":
            return dict(
                task_ids=list(self.task_ids),
                wrapper=dict(prefix=list(self.wrapper.prefix), suffix=list(self.wrapper.suffix)),
            )
        if op == "db":
            method = request.get("method")
            if method == "layouts":
                return dict(value=self.db.layouts)
            if method not in _DB_METHODS:
                raise ValueError(f"Unknown database method: {method}")
            return dict(value=_run(getattr(self.db, method)(*request.get("args", []), **request.get("kwargs", {}))))
        if op == "lease":
            holders = self.leases.setdefault(str(request["name"]), [])
            granted = len(holders) < int(request.get("limit", 1))
            if granted:
                holders.append(key)
            return dict(granted=granted)
        if op == "release":
            holders = self.leases.get(str(request["name"]), [])
            if key in holders:
                holders.remove(key)
            return {}
        if op == "seen_note":
            self.owners.setdefault(str(request["sha"]), str(request["owner"]))
            return {}
        if op == "seen_claim":
            earlier = self.owners.get(str(request["sha"]), "")
            if earlier and earlier != request["owner"]:
                return dict(earlier=earlier)
            self.owners[str(request["sha"])] = str(request["owner"])
            return dict(earlier="")
        if op == "candidate":
            return dict(candidate=self.candidates[str(request["candidate_id"])])
        raise ValueError(f"Unknown run-state request: {op}")

    def _tree(self, diffs: list[str]) -> dict[str, Any]:
        texts = {}
        nodes = {node["node_id"]: node for node in self.state.get("tree", {}).get("nodes", [])}
        for node_id in diffs:
            path = (nodes.get(node_id, {}).get("commit") or {}).get("diff_path") or ""
            if path and Path(path).is_file():
                texts[node_id] = Path(path).read_text(encoding="utf-8")
        return dict(state=self.state, snapshots=dict(self.snapshots), diffs=texts)


def _run(coroutine: Any) -> Any:
    """Run one of the database's coroutines to its end, from the coordinator (which may itself run in an event
    loop): in a thread of its own."""
    result: dict[str, Any] = {}

    def target() -> None:
        try:
            result["value"] = asyncio.run(coroutine)
        except BaseException as exc:  # noqa: BLE001 - raised again in the caller's thread
            result["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")
