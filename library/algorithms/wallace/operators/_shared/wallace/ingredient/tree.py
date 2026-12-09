# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The tree of stage 1: its nodes, the Blank root, the WRS draw of derived-from nodes, and each draw's focus tasks.

A node is one Harness package with its frozen pass set and its commit.  Only
the coordinator changes the tree (invariant 3 in the ``tree_engine`` module
docstring).
"""

from __future__ import annotations

import math
import random
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, LineageLog, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig, PlacementRules
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import TaskIndex, failed_task_ids
from library.algorithms.wallace.operators._shared.wallace.ingredient.wrs import NodeStanding
from library.algorithms.wallace.operators._shared.wallace.ingredient.wrs import priorities as _wrs_priorities

_BLANK_ROOT_ID = "blank-root"
_SEED_ID = "seed"
# The focus draw's lowest weight: 300 cuts by 10, far above float underflow.
_MIN_FOCUS_WEIGHT = 1e-300


class _Node:
    """One Harness package in the tree, with its frozen pass set.

    A node knows its parent and its depth (``height``).  Its ancestors are
    reached by walking up one parent at a time (:meth:`path_to_root`).
    """

    __slots__ = (
        "children",
        "dead",
        "dead_reason",
        "derived_from_id",
        "eval_ref_paths",
        "focus_picks",
        "harness_refs_path",
        "height",
        "in_progress",
        "node_id",
        "own_eval_ref_paths",
        "_parent",
        "_pass_mask",
        "placement",
        "placed",
        "draw",
        "_commit",
    )

    def __init__(
        self,
        node_id: str,
        harness_refs_path: str,
        pass_mask: int,
        *,
        derived_from_id: str = "",
        draw: int = 0,
        placed: int = 0,
        eval_ref_paths: tuple[str, ...] = (),
        own_eval_ref_paths: tuple[str, ...] | None = None,
        dead: bool = False,
        dead_reason: str = "",
        commit: Commit | None = None,
    ) -> None:
        self.node_id = node_id
        self.harness_refs_path = harness_refs_path
        # Private with a read-only property: invariant 1 of the ``tree_engine``
        # module docstring is enforced by there being no way to assign it.
        self._pass_mask = int(pass_mask)
        self.derived_from_id = derived_from_id
        #: The number of the draw that made the node; 0 for the seed.
        self.draw = draw
        #: The node's place in the order nodes joined the tree, from 1 (``HarnessTree.next_placement``); 0 for
        #: the seed.  Draws run in parallel and finish in any order, so it is not the draw's number.
        self.placed = placed
        self.eval_ref_paths = eval_ref_paths
        #: The node's own episodes that gave a result, kept tasks included: what its
        #: proposer evidence is built from.  ``None`` when not recorded (a tree
        #: saved before they were kept): ``eval_ref_paths`` stand in.
        self.own_eval_ref_paths = own_eval_ref_paths
        self.dead = dead
        self.dead_reason = dead_reason
        self.height = 0
        self.children: list[_Node] = []
        self._parent: _Node | None = None
        self.placement: dict[str, Any] = {}
        # Read-only, like the pass set: its results are the node's counts.
        self._commit = commit
        #: How many of this node's draws had each task as a focus task: the focus
        #: draw's weights.  Changed only by the draw, in the coordinator.
        self.focus_picks: dict[str, int] = {}
        #: Draws of this node whose candidate is not resolved yet.  Not saved
        #: with the node: the engine saves its open draws, and a resumed run
        #: gives them back (:meth:`HarnessTree.reissue`).
        self.in_progress = 0

    def __repr__(self) -> str:
        return f"_Node({self.node_id!r}, height={self.height}, passes={TaskIndex.count(self._pass_mask)})"

    @property
    def pass_mask(self) -> int:
        """The stored pass set.  Frozen at placement; there is no setter."""
        return self._pass_mask

    @property
    def commit(self) -> Commit | None:
        """The node as frozen at placement.  No setter, and nothing in it changes."""
        return self._commit

    @property
    def counts(self) -> dict[str, TaskEpisodes]:
        """The per-task counts this node is judged by: its commit's results.  Empty for the Blank root."""
        return {item.task_id: item for item in self.commit.results} if self.commit is not None else {}

    @property
    def is_blank_root(self) -> bool:
        return False

    @property
    def parent(self) -> _Node | None:
        return self._parent

    def add_child(self, child: _Node) -> None:
        """For parent node only"""
        self.children.append(child)

    def add_parent(self, direct_parent: _Node) -> None:
        """For child node only: set the parent and the depth."""
        self.height = direct_parent.height + 1
        self._parent = direct_parent

    def path_to_root(self) -> list[_Node]:
        """This node, then every ancestor, ending at the Blank root."""
        path: list[_Node] = []
        cursor: _Node | None = self
        while cursor is not None:
            path.append(cursor)
            cursor = cursor.parent
        return path

    def lineage_root(self) -> _Node:
        """The direct child of the Blank root this node descends from."""
        cursor = self
        while True:
            parent = cursor.parent
            if parent is None or parent.is_blank_root:
                return cursor
            cursor = parent

    def to_state(self) -> dict[str, Any]:
        parent = self.parent
        return {
            "node_id": self.node_id,
            "harness_refs_path": self.harness_refs_path,
            "parent_id": parent.node_id if parent is not None else "",
            "derived_from_id": self.derived_from_id,
            "pass_task_ids": [],  # filled by the tree, which owns the TaskIndex
            "pass_mask": self._pass_mask,
            "height": self.height,
            "draw": self.draw,
            "placed": self.placed,
            "dead": self.dead,
            "dead_reason": self.dead_reason,
            "child_ids": [child.node_id for child in self.children],
            "eval_ref_paths": list(self.eval_ref_paths),
            # Saved as None when not recorded, so a resumed tree keeps falling back.
            "own_eval_ref_paths": None if self.own_eval_ref_paths is None else list(self.own_eval_ref_paths),
            "placement": dict(self.placement),
            "commit": _commit_state(self.commit),
            "focus_picks": dict(self.focus_picks),
        }


class _BlankNode(_Node):
    """The empty node at the very top.  Passes no task and is never run.

    The top of the forest.  A candidate that improves on no node on the way up
    goes under it, and the Blank-root gate decides whether that new lineage is
    live.  Placement never compares a candidate with it.
    """

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__(_BLANK_ROOT_ID, harness_refs_path="", pass_mask=0)

    @property
    def is_blank_root(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class Draw:
    """One WRS draw: its derived-from node (B), which the candidate is written from, and its focus tasks.

    ``episode_eval_ref_paths`` are the runs behind the node's counts (one task,
    one episode each); for a task whose count triage kept, they are the runs of the
    node the count came from.  ``eval_ref_path`` is the single all-task evidence
    view the analyzer and optimizer read, built from the node's own episodes
    (:attr:`evidence_eval_ref_paths`); the engine fills it in just before
    proposing, because building it copies files and must not happen at draw time.
    """

    #: The draw's number in the run, from 1: it names the candidate.
    draw: int
    node_id: str
    harness_refs_path: str
    #: The draw's focus tasks: the failed tasks of the node the proposer is
    #: asked to improve, each episode ``task_episodes`` times.  Every other task is triaged.
    focus_task_ids: tuple[str, ...]
    priority: float
    episode_eval_ref_paths: tuple[str, ...] = ()
    eval_ref_path: str = ""
    #: The node and its tree parents, root of its lineage first.  ``None`` only
    #: for assignments built outside the tree (tests, scripts).
    lineage: LineageLog | None = None
    #: The rules the candidate will be placed by, carried so the proposer can state them.  The settings' defaults
    #: for a Draw made outside a tree.
    rules: PlacementRules = BranchingConfig().placement_rules
    #: The node's own episodes that gave a result.  ``None`` when not recorded (an
    #: assignment built outside the tree, or a node from an older saved tree).
    own_eval_ref_paths: tuple[str, ...] | None = None

    @property
    def evidence_eval_ref_paths(self) -> tuple[str, ...]:
        """The runs the evidence view is built from: the node's own, else the runs behind its counts."""
        return self.episode_eval_ref_paths if self.own_eval_ref_paths is None else self.own_eval_ref_paths

    @property
    def candidate_id(self) -> str:
        # Zero-padded, so the ids sort in draw order.
        return f"c{self.draw:04d}"

    @property
    def node_ref(self) -> str:
        """Usage-ledger attribution key for everything this draw spends."""
        return self.candidate_id


class HarnessTree:
    """The record of all accepted candidates, and the rules that grow it.

    Mutated only by the coordinator coroutine (invariant 3 in the
    ``tree_engine`` module docstring), so the lock here guards read-only
    snapshots taken from elsewhere rather than concurrent writes.
    """

    def __init__(self, index: TaskIndex, config: BranchingConfig) -> None:
        self.index = index
        self.config = config
        self.blank_root = _BlankNode()
        self.seed: _Node | None = None
        self.nodes_by_id: dict[str, _Node] = {self.blank_root.node_id: self.blank_root}
        self.leaves: set[_Node] = set()
        self.tree_height = 0
        #: The nodes placed so far, the seed left out: the last ``placed`` number given.
        self.placements = 0
        self._lock = threading.Lock()

    # -- construction ---------------------------------------------------------

    def plant_seed(
        self,
        harness_refs_path: str,
        pass_mask: int,
        *,
        eval_ref_paths: tuple[str, ...] = (),
        commit: Commit | None = None,
        own_eval_ref_paths: tuple[str, ...] | None = None,
    ) -> _Node:
        """Attach the seed as the Blank root's first child: the main line."""
        if self.seed is not None:
            return self.seed
        seed = _Node(
            _SEED_ID,
            harness_refs_path,
            pass_mask,
            derived_from_id=self.blank_root.node_id,
            draw=0,
            eval_ref_paths=eval_ref_paths,
            own_eval_ref_paths=own_eval_ref_paths,
            commit=commit,
        )
        self.connect_parent_child(self.blank_root, seed)
        self.seed = seed
        return seed

    def connect_parent_child(self, parent: _Node, child: _Node) -> None:
        """Attach ``child`` under ``parent`` and refresh the derived tree state."""
        if parent.node_id not in self.nodes_by_id:
            raise ValueError(f"parent is not part of this tree: {parent.node_id}")
        parent.add_child(child)
        child.add_parent(parent)
        with self._lock:
            self.nodes_by_id[child.node_id] = child
            self.tree_height = max(self.tree_height, child.height)
            # The Blank root is never a leaf and never an input to stage 2.
            if not parent.is_blank_root:
                self.leaves.discard(parent)
            self.leaves.add(child)

    def next_placement(self) -> int:
        """The ``placed`` number of the node about to join the tree: one more than the last one given."""
        with self._lock:
            self.placements += 1
            return self.placements

    def node(self, node_id: str) -> _Node:
        try:
            return self.nodes_by_id[node_id]
        except KeyError:
            raise KeyError(f"unknown node: {node_id}") from None

    # -- derived views --------------------------------------------------------

    @property
    def live_nodes(self) -> list[_Node]:
        return [node for node in self.nodes_by_id.values() if not node.is_blank_root and not node.dead]

    @property
    def live_leaves(self) -> list[_Node]:
        """Stage 2's inputs: the leaves worth merging.

        A dead leaf -- one that failed the Blank-root gate -- is on the tree so
        that nothing is lost, but it is by definition not worth continuing, and
        handing algorithm X a harness that failed the gate would poison the
        merge.  The structural ``leaves`` set still holds it.
        """
        return sorted(
            (leaf for leaf in self.leaves if not leaf.dead),
            key=lambda node: node.node_id,
        )

    def leaf_union_pass_mask(self) -> int:
        """The union of the live leaves' pass sets (reported for stage 2)."""
        mask = 0
        for leaf in self.live_leaves:
            mask |= leaf.pass_mask
        return mask

    def lineage_roots(self) -> list[_Node]:
        """The top node of each lineage: every direct child of the Blank root."""
        return list(self.blank_root.children)

    # -- Priority Assignment and WRS -----------------------------------------

    def priorities(self) -> dict[str, float]:
        """The WRS priority of every live node, from the tree as it is now (``wrs`` module).

        Not saved: every input is either saved with the nodes (counts, pass
        sets, dead, where each node was committed and what it was made from) or
        in-progress, which a resumed run restores from its saved open draws
        (:meth:`reissue`).  So a loaded tree gets the same priorities.  Dead
        nodes and the Blank root have none.
        """
        live = self.live_nodes
        task_count = len(self.index)
        holders = [0] * task_count  # n_t
        for node in live:
            for position in range(task_count):
                holders[position] += node.pass_mask >> position & 1
        failed: dict[str, int] = {}
        for node in self.nodes_by_id.values():
            if node.is_blank_root or node.derived_from_id not in self.nodes_by_id:
                continue
            if node.dead or self._climbed(node):
                failed[node.derived_from_id] = failed.get(node.derived_from_id, 0) + 1
        derived_depths = self._derived_depths()
        seed_pass_rate = self._seed_pass_rate()
        standings = [
            NodeStanding(
                node_id=node.node_id,
                pass_rate=seed_pass_rate if node is self.seed else self._pass_rate(node),
                unique=sum(1 / holders[position] for position in range(task_count) if node.pass_mask >> position & 1)
                / max(task_count, 1),
                climbed=self._climbed(node),
                live_children=sum(not child.dead for child in node.children),
                in_progress=node.in_progress,
                derived_depth=derived_depths[node.node_id],
                failed_draws=failed.get(node.node_id, 0),
            )
            for node in live
        ]
        return _wrs_priorities(standings, seed_pass_rate=seed_pass_rate, config=self.config.wrs)

    @staticmethod
    def _climbed(node: _Node) -> bool:
        """Whether ``node`` was committed above the node it was made from."""
        return node.parent is not None and node.parent.node_id != node.derived_from_id

    def _pass_rate(self, node: _Node) -> float:
        """P(N): the mean, over all tasks, of passes / episodes; a task with no episodes counts 0."""
        counts = node.counts
        rates = [
            item.passes / item.episodes
            for item in (counts.get(task_id) for task_id in self.index.task_ids)
            if item is not None and item.episodes
        ]
        return sum(rates) / len(self.index) if self.index.task_ids else 0.0

    def _seed_pass_rate(self) -> float:
        """P(seed), floored at one pass of one task so it is above 0.  The seed's own P is this too."""
        task_count = len(self.index)
        if not task_count:
            return 1.0
        floor = 1 / (self.config.gap_rule.task_episodes * task_count)
        return max(self._pass_rate(self.seed) if self.seed is not None else 0.0, floor)

    def _derived_depths(self) -> dict[str, int]:
        """h(N) of every node: the h of the node it was made from, plus 1; 1 for the seed."""
        depths: dict[str, int] = {}
        for node in self.nodes_by_id.values():
            chain: list[_Node] = []
            cursor: _Node | None = node
            while cursor is not None and not cursor.is_blank_root and cursor.node_id not in depths:
                chain.append(cursor)
                cursor = self.nodes_by_id.get(cursor.derived_from_id)
            base = depths.get(cursor.node_id, 0) if cursor is not None else 0
            for item in reversed(chain):
                base += 1
                depths[item.node_id] = base
        return depths

    def draw_node(self, rng: random.Random, *, draw: int) -> Draw | None:
        """WRS: one draw of a derived-from node, with its focus tasks; ``None`` when no node can be drawn.

        Picks one live node with a chance proportional to its priority, among
        those with a failed task left: from a node without one the proposer has
        no target, so it is never drawn.  The drawn node gets one more
        in-progress child until :meth:`resolve_draw`.  ``None`` can be
        temporary: a node held at priority 0 by its in-progress children can be
        drawn again once they are resolved.
        """
        weights = self.priorities()
        # In id order: a restored tree holds its nodes in another order.
        drawable = sorted(
            (
                node
                for node in self.live_nodes
                if weights[node.node_id] > 0.0 and failed_task_ids(node.counts, self.index, self.config.gap_rule)
            ),
            key=lambda node: node.node_id,
        )
        if not drawable:
            return None
        (node,) = rng.choices(drawable, weights=[weights[node.node_id] for node in drawable])
        node.in_progress += 1
        focus_tasks = self._draw_focus_tasks(node, np.random.default_rng(rng.getrandbits(64)))
        return self._make_draw(node, draw=draw, focus_tasks=focus_tasks, priority=weights[node.node_id])

    def reissue(self, *, draw: int, node_id: str, focus_tasks: Sequence[str], priority: float) -> Draw:
        """A draw that was open when the Wallace run stopped, as it was made: the same node and focus tasks.

        The node gets its in-progress child back.  Its focus picks already
        count these focus tasks: they were saved with the tree when it was drawn.
        """
        node = self.node(node_id)
        node.in_progress += 1
        return self._make_draw(node, draw=draw, focus_tasks=tuple(focus_tasks), priority=priority)

    def _make_draw(self, node: _Node, *, draw: int, focus_tasks: tuple[str, ...], priority: float) -> Draw:
        return Draw(
            draw=draw,
            node_id=node.node_id,
            harness_refs_path=node.harness_refs_path,
            focus_task_ids=focus_tasks,
            priority=priority,
            episode_eval_ref_paths=node.eval_ref_paths,
            lineage=self.lineage_of(node),
            rules=self.config.placement_rules,
            own_eval_ref_paths=node.own_eval_ref_paths,
        )

    def resolve_draw(self, node_id: str) -> None:
        """One in-progress child of ``node_id`` is resolved: committed, under it or elsewhere, or dropped.

        Its commit, if any, is already on the tree, so the next
        :meth:`priorities` counts it as a live child or a failed draw instead.
        """
        node = self.node(node_id)
        if node.in_progress < 1:
            raise ValueError(f"node {node_id} has no in-progress child to resolve")
        node.in_progress -= 1

    def _draw_focus_tasks(self, node: _Node, rng: np.random.Generator) -> tuple[str, ...]:
        """The focus draw: ``1/focus_split`` of ``node``'s failed tasks, rounded up and at most ``max_focus_tasks``,
        in one draw without replacement: the draw's focus tasks.

        A task's chance is set by its weight, which is divided by 10 for every
        earlier draw of ``node`` that had it as a focus task.  Weights are taken relative
        to the least-picked task, so the largest is always 1, and stop falling at
        ``_MIN_FOCUS_WEIGHT``, so none underflows to 0.
        """
        failed = failed_task_ids(node.counts, self.index, self.config.gap_rule)
        if not failed:
            return ()
        # Exact for a decimal focus_split: 21 / 1.4 in floats is just over 15.
        size = min(math.ceil(len(failed) / Fraction(str(self.config.focus_split))), self.config.max_focus_tasks)
        picks = [node.focus_picks.get(task_id, 0) for task_id in failed]
        least = min(picks)
        weights = np.array([max(10.0 ** (least - count), _MIN_FOCUS_WEIGHT) for count in picks])
        chosen = rng.choice(len(failed), size=size, replace=False, p=weights / weights.sum())
        focus = tuple(failed[position] for position in sorted(chosen))
        for task_id in focus:
            node.focus_picks[task_id] = node.focus_picks.get(task_id, 0) + 1
        return focus

    # -- persistence ----------------------------------------------------------

    def to_state(self) -> dict[str, Any]:
        records = []
        for node in self.nodes_by_id.values():
            if node.is_blank_root:
                continue
            record = node.to_state()
            record["pass_task_ids"] = self.index.task_ids_of(node.pass_mask)
            records.append(record)
        records.sort(key=lambda item: (int(item["draw"]), str(item["node_id"])))
        return {
            "task_ids": list(self.index.task_ids),
            "seed_id": self.seed.node_id if self.seed is not None else "",
            "tree_height": self.tree_height,
            "node_count": len(records),
            "leaf_ids": sorted(leaf.node_id for leaf in self.leaves),
            "live_leaf_ids": [leaf.node_id for leaf in self.live_leaves],
            "lineage_root_ids": [node.node_id for node in self.lineage_roots()],
            "nodes": records,
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Rebuild the tree from persisted node records, parents before children."""
        records = [item for item in state.get("nodes", []) if isinstance(item, dict)]
        records.sort(key=lambda item: int(item.get("height", 0) or 0))
        for record in records:
            node = _Node(
                str(record["node_id"]),
                str(record.get("harness_refs_path", "") or ""),
                int(record.get("pass_mask", 0) or 0),
                derived_from_id=str(record.get("derived_from_id", "") or ""),
                draw=int(record.get("draw", 0) or 0),
                placed=int(record["placed"]),
                eval_ref_paths=tuple(str(item) for item in record.get("eval_ref_paths", [])),
                own_eval_ref_paths=None
                if record.get("own_eval_ref_paths") is None
                else tuple(str(item) for item in record["own_eval_ref_paths"]),
                dead=bool(record.get("dead")),
                dead_reason=str(record.get("dead_reason", "") or ""),
                commit=_commit_from_state(record.get("commit")),
            )
            node.placement = dict(record.get("placement") or {})
            node.focus_picks = {
                str(task_id): int(count) for task_id, count in (record.get("focus_picks") or {}).items()
            }
            parent_id = str(record.get("parent_id", "") or "") or self.blank_root.node_id
            self.connect_parent_child(self.node(parent_id), node)
            self.placements = max(self.placements, node.placed)
            if node.node_id == str(state.get("seed_id", "") or ""):
                self.seed = node

    # -- Commit mechanism for Lineage Query ----------------------------------------------------------

    def lineage_of(self, node: _Node) -> LineageLog:
        """``node`` and its tree parents, from the root of its lineage down to ``node``.

        Raises ``ValueError`` when the walk up from ``node`` never reaches the
        Blank root: every node on the tree hangs under it, so that is a bug.
        """
        chain: list[Commit] = []
        cursor: _Node = node
        while not cursor.is_blank_root:
            parent = cursor.parent
            if parent is None:
                raise ValueError(f"node {cursor.node_id} is not attached to the tree")
            # Trees saved before commits were persisted carry none: rebuild the
            # frozen facts from the node itself, with no change text.
            chain.append(
                cursor.commit
                or Commit(
                    node_id=cursor.node_id,
                    parent_id=parent.node_id,
                    harness_refs_path=cursor.harness_refs_path,
                    pass_task_ids=tuple(self.index.task_ids_of(cursor.pass_mask)),
                    results=(),
                )
            )
            cursor = parent
        chain.reverse()
        return LineageLog.from_chain(chain)


### --- Saving a commit in the state file


def _commit_state(commit: Commit | None) -> dict[str, Any] | None:
    if commit is None:
        return None
    return {
        "node_id": commit.node_id,
        "parent_id": commit.parent_id,
        "harness_refs_path": commit.harness_refs_path,
        "pass_task_ids": list(commit.pass_task_ids),
        "results": [item.to_state() for item in commit.results],
        "diff_path": commit.diff_path,
        "derived_from_id": commit.derived_from_id,
        "hypothesis": commit.hypothesis,
        "explanation": commit.explanation,
    }


def _commit_from_state(state: dict[str, Any] | None) -> Commit | None:
    if not state:
        return None
    return Commit(
        node_id=str(state["node_id"]),
        parent_id=str(state.get("parent_id", "") or ""),
        harness_refs_path=str(state.get("harness_refs_path", "") or ""),
        pass_task_ids=tuple(str(task_id) for task_id in state.get("pass_task_ids", [])),
        results=tuple(TaskEpisodes.from_state(item) for item in state.get("results", [])),
        diff_path=str(state.get("diff_path", "") or ""),
        derived_from_id=str(state.get("derived_from_id", "") or ""),
        hypothesis=str(state.get("hypothesis", "") or ""),
        explanation=str(state.get("explanation", "") or ""),
    )
