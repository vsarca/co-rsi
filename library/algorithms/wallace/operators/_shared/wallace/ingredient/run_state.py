# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""One engine run, apart from the tree: what it is asked, what it saves, and what it returns.

- ``BranchEngineRequest`` and ``BranchEngineResult``: a run's inputs and outputs.
- The state file and the fingerprint a resume must match.
- Publishing the result harness, and the closing report.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from openjiuwen.harness.resources import load_plugin_package
from openjiuwen.rsi.harness_rsi.schema import DatasetArtifact

from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import (
    _file_sha256,
    _number,
    _read_yaml,
    _validate_single_harness_refs,
    _write_yaml_atomic,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import HarnessTree

# 2: own pass sets, plain d, Blank root never compared; 3: focus draws and triage; 4: WRS; 5: draws, no waves;
# 6: the Blank-root gate nets pass sets, not episodes passed
_STATE_VERSION = 6


@dataclass(frozen=True, slots=True)
class BranchEngineRequest:
    """Inputs for stage 1 run.

    ``held_out_dataset_files`` are tasks the tree never grows on: no proposer
    sees them, and only the closing held-out check runs them.  Their ids must
    not repeat a task of ``dataset_files``.  Without them the result is picked
    from the nodes' own counts alone.
    """

    dataset_files: list[str]
    harness_refs_path: str
    output_dir: str
    dataset_id: str = "single_harness_benchmark"
    resume: bool = False
    baseline_eval_ref_path: str = ""
    auto_full_baseline: bool = False
    rsi_task_id: str = ""
    max_draws: int | None = None
    held_out_dataset_files: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """One public iteration is one draw: a candidate placed or rejected."""
        if self.max_draws is None:
            return
        if isinstance(self.max_draws, bool) or not isinstance(self.max_draws, int):
            raise ValueError("max_draws must be an integer greater than or equal to 1")
        if self.max_draws < 1:
            raise ValueError("max_draws must be an integer greater than or equal to 1")


@dataclass(frozen=True, slots=True)
class BranchEngineResult:
    """Final artifacts from stage 1.

    ``leaf_harness_refs_paths`` are the live leaves, stage 2's planned input.
    """

    state_path: str
    report_path: str
    current_harness_refs_path: str
    best_harness_refs_path: str
    published_harness_refs_path: str
    best_score: float | None
    result_node_id: str = ""
    node_count: int = 0
    leaf_harness_refs_paths: tuple[str, ...] = ()
    episodes_spent: int = 0
    draws_made: int = 0


def _dataset_artifact(request: BranchEngineRequest, tasks: list[dict[str, Any]]) -> DatasetArtifact:
    files = [str(Path(path).expanduser().resolve()) for path in request.dataset_files]
    dirs = {str(Path(path).parent) for path in files}
    if len(dirs) != 1:
        raise ValueError("single-harness dataset files must share one directory")
    return DatasetArtifact(
        dataset_id=request.dataset_id,
        dataset_dir=next(iter(dirs)),
        dataset_files=files,
        cases=len(tasks),
    )


def _request_fingerprint(
    request: BranchEngineRequest,
    source_harness_refs_path: str,
    *,
    branching: BranchingConfig,
    task_backend: str,
) -> dict[str, Any]:
    """What a resume must match.  The gap rule is part of it: a different k or

    run count judges candidates differently, and a different threshold gives
    different pass sets, so a tree grown under one cannot be continued under
    another.  So are the focus split and ``max_focus_tasks``, which decide which
    tasks a candidate is run on in full.  So is the re-run limit, which decides
    how many measured episodes a task ends with.  So is the task backend: counts
    measured in two different arenas are not comparable.  The WRS settings are
    not: priorities are never saved, so a resume can change how the tree grows
    from then on.
    """
    return {
        "engine": "wallace_branch_tree",
        "engine_version": _STATE_VERSION,
        "task_backend": task_backend,
        "dataset_files": [str(Path(path).expanduser().resolve()) for path in request.dataset_files],
        "dataset_sha256": [_file_sha256(path) for path in request.dataset_files],
        "source_harness_refs_path": source_harness_refs_path,
        "gap_rule": asdict(branching.gap_rule),
        "require_gain": branching.require_gain,
        "enforce_loss_limit": branching.enforce_loss_limit,
        "blank_root_loss_budget": branching.blank_root_loss_budget,
        "blank_root_net_passes": branching.blank_root_net_passes,
        "focus_split": branching.focus_split,
        "max_focus_tasks": branching.max_focus_tasks,
        "rerun_limit": branching.rerun_limit,
        "random_seed": branching.random_seed,
    }


def _load_or_create_state(
    *,
    state_path: Path,
    resume: bool,
    fingerprint: dict[str, Any],
    source_harness_refs_path: str,
    dataset: DatasetArtifact,
) -> dict[str, Any]:
    if resume and state_path.is_file():
        state = _read_yaml(state_path)
        if state.get("version") != _STATE_VERSION:
            raise ValueError(
                f"{state_path} was saved by engine version {state.get('version')}, and this engine is version "
                f"{_STATE_VERSION}: finish that run with the code that started it, or start a fresh --output"
            )
        if state.get("fingerprint") != fingerprint:
            raise ValueError("resume inputs do not match wallace tree state")
        state.setdefault("placements", [])
        state.setdefault("rejected_candidates", [])
        state.setdefault("episode_ledger", {})
        return state
    if state_path.is_file():
        # A fresh run here would take back the old run's candidates by id, and read its database.
        raise ValueError(
            f"{state_path.parent} already holds a run: add --resume to continue it, or choose a fresh --output"
        )
    return {
        "version": _STATE_VERSION,
        "status": "running",
        "mode": "wallace_branch_tree",
        "fingerprint": fingerprint,
        "dataset": asdict(dataset),
        "source_harness_refs_path": source_harness_refs_path,
        "current_harness_refs_path": source_harness_refs_path,
        "best_harness_refs_path": source_harness_refs_path,
        "published_harness_refs_path": "",
        "publication_status": "not_published",
        "best_score": None,
        # The number of the last draw made; ``open_draws`` are the draws not resolved yet.
        "draws_made": 0,
        "stalled_draws": 0,
        "open_draws": [],
        "tree": {},
        "episode_ledger": {},
        "placements": [],
        "rejected_candidates": [],
        "held_out_check": {},
    }


def _result_from_state(
    state: dict[str, Any],
    tree: HarnessTree,
    *,
    state_path: Path,
    report_path: Path,
) -> BranchEngineResult:
    return BranchEngineResult(
        state_path=str(state_path),
        report_path=str(report_path),
        current_harness_refs_path=str(state.get("current_harness_refs_path", "") or ""),
        best_harness_refs_path=str(state.get("best_harness_refs_path", "") or ""),
        published_harness_refs_path=str(state.get("published_harness_refs_path", "") or ""),
        best_score=_number(state.get("best_score")),
        result_node_id=str(state.get("result_node_id", "") or ""),
        node_count=len(tree.nodes_by_id) - 1,
        leaf_harness_refs_paths=tuple(leaf.harness_refs_path for leaf in tree.live_leaves),
        episodes_spent=int((state.get("episode_ledger") or {}).get("episode_count", 0) or 0),
        draws_made=int(state.get("draws_made", 0) or 0),
    )


def _current_harness_dir(published_root: Path, role: str) -> Path:
    """A role's short published directory (``MemberOptimizerPathLayout.current_harness_dir``)."""
    return published_root / "current" / f"r{hashlib.sha1(str(role or 'default').encode('utf-8')).hexdigest()[:8]}"


def _write_role_mapping(published_root: Path, role: str) -> None:
    """Record the readable role -> short directory in ``roles.yaml`` (``MemberOptimizerPathLayout``'s format)."""
    roles_map_path = published_root / "roles.yaml"
    payload: dict[str, Any] = {"roles": {}}
    if roles_map_path.is_file():
        loaded = yaml.safe_load(roles_map_path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            payload = loaded
    roles = payload.setdefault("roles", {})
    if not isinstance(roles, dict):
        roles = {}
        payload["roles"] = roles
    current = _current_harness_dir(published_root, role)
    roles[role] = {"role_key": current.name, "current_harness_dir": str(current)}
    roles_map_path.parent.mkdir(parents=True, exist_ok=True)
    roles_map_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=True), encoding="utf-8")


def _publish_harness(*, state: dict[str, Any], output_dir: Path) -> None:
    """Copy stage 1's result into the stable standalone publish location.

    Same boundary rule as the single-harness publication: everything the run
    produces stays under its own episode directory.
    """
    output_dir = output_dir.expanduser().resolve()
    best_refs_path = Path(str(state.get("best_harness_refs_path", "") or "")).expanduser()
    source_refs_path = Path(str(state.get("source_harness_refs_path", "") or "")).expanduser()
    if not best_refs_path.is_file() or best_refs_path.resolve() == source_refs_path.resolve():
        state["published_harness_refs_path"] = ""
        state["publication_status"] = "not_published_no_improvement"
        return
    best_payload = _read_yaml(best_refs_path)
    harness_refs = best_payload.get("harness_refs", {})
    if not isinstance(harness_refs, dict) or not harness_refs:
        raise RuntimeError("Cannot publish the stage 1 result: best refs contain no harness_refs")
    member_output_root = output_dir / "member_optimizations"
    published_root = output_dir / "published"
    published_refs: dict[str, str] = {}
    for role, raw_source in sorted(harness_refs.items()):
        source = Path(str(raw_source)).expanduser().resolve()
        if not source.is_dir():
            raise RuntimeError(f"Cannot publish stage 1 role '{role}': source package does not exist: {source}")
        destination = _current_harness_dir(published_root, str(role))
        staging = destination.with_name(f"{destination.name}.publish_tmp")
        if not all(path.resolve().is_relative_to(output_dir) for path in (destination, staging)):
            raise RuntimeError("Cannot publish the stage 1 result outside its run directory")
        _write_role_mapping(published_root, str(role))
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(source, staging)
        if (staging / "manifest.json").is_file():
            load_plugin_package(staging / "manifest.json")
        if destination.exists():
            shutil.rmtree(destination)
        staging.replace(destination)
        published_refs[str(role)] = str(destination)
    published_payload = {
        **best_payload,
        "source_harness_refs_path": str(best_refs_path),
        "harness_refs": published_refs,
        "published_roles": sorted(published_refs),
        "promotion_status": "published",
        "published_from_harness_refs_path": str(best_refs_path),
        "published_best_score": state.get("best_score"),
    }
    published_ref_path = member_output_root / "current_harness_refs.yaml"
    _write_yaml_atomic(published_ref_path, published_payload)
    _validate_single_harness_refs(str(published_ref_path))
    state["published_harness_refs_path"] = str(published_ref_path)
    state["publication_status"] = "published"


def _build_report(state: dict[str, Any], dataset: DatasetArtifact, tree: HarnessTree) -> dict[str, Any]:
    nodes = tree.to_state()["nodes"]
    return {
        "task_id": state.get("task_id", ""),
        "mode": "wallace_branch_tree",
        "status": state["status"],
        "max_iteration": state.get("max_iteration"),
        "iteration": int(state.get("draws_made", 0) or 0),
        "usage": state.get("usage"),
        "model_calls_path": state.get("model_calls_path", ""),
        "dataset_id": dataset.dataset_id,
        "dataset_tasks": dataset.cases,
        "branching": state.get("branching", {}),
        "node_count": len(nodes),
        "live_node_count": len(tree.live_nodes),
        "leaf_ids": sorted(leaf.node_id for leaf in tree.leaves),
        "live_leaf_ids": [leaf.node_id for leaf in tree.live_leaves],
        "lineage_root_ids": [node.node_id for node in tree.lineage_roots()],
        "tree_height": tree.tree_height,
        "leaf_union_pass_task_ids": tree.index.task_ids_of(tree.leaf_union_pass_mask()),
        "candidate_count": len(state.get("placements", [])) + len(state.get("rejected_candidates", [])),
        "rejected_candidate_count": len(state.get("rejected_candidates", [])),
        "episodes_spent": int((state.get("episode_ledger") or {}).get("episode_count", 0) or 0),
        "held_out_check": state.get("held_out_check", {}),
        "best_score": state.get("best_score"),
        "best_harness_refs_path": state.get("best_harness_refs_path"),
        "published_harness_refs_path": state.get("published_harness_refs_path"),
        "publication_status": state.get("publication_status", "not_published"),
        "nodes": nodes,
        "placements": state.get("placements", []),
        "rejected_candidates": state.get("rejected_candidates", []),
    }
