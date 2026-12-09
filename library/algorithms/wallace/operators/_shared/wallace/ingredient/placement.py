# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Placement: where a measured candidate joins the tree, and why.

``_Placer`` walks up from the node the candidate was written from and stops at
the lowest ancestor the candidate improves on; a candidate that reaches the
Blank root must pass the Blank-root gate.  The diff against the chosen parent
is written here too, once, when the node is placed.
"""

from __future__ import annotations

import asyncio
import copy
import difflib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.candidate import CandidateResult
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import _read_input_harness_refs
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import (
    Comparison,
    TaskIndex,
    compare_counts,
    stored_pass_mask,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import HarnessTree, _Node


@dataclass(frozen=True, slots=True)
class Placement:
    """Where a candidate ended up, and why."""

    candidate_id: str
    derived_from_id: str
    placed_under_id: str
    node_id: str
    pass_task_ids: tuple[str, ...]
    dead: bool
    reason: str
    climbed: bool
    lineage_root_id: str
    comparisons: tuple[dict[str, Any], ...] = ()
    blank_root_gate: dict[str, Any] = field(default_factory=dict)
    focus_task_ids: tuple[str, ...] = ()

    def to_state(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "derived_from_id": self.derived_from_id,
            "placed_under_id": self.placed_under_id,
            "node_id": self.node_id,
            "pass_task_ids": list(self.pass_task_ids),
            "dead": self.dead,
            "reason": self.reason,
            "climbed": self.climbed,
            "lineage_root_id": self.lineage_root_id,
            # Copies all the way down: a saved state that holds one list twice is written with YAML aliases.
            "comparisons": copy.deepcopy([dict(item) for item in self.comparisons]),
            "blank_root_gate": copy.deepcopy(dict(self.blank_root_gate)),
            "focus_task_ids": list(self.focus_task_ids),
        }


def _package_texts(root: Path) -> dict[str, tuple[str, list[str]]]:
    """Every file of a harness, by virtual path: the name its diff header gives it, and its lines of text.

    Only the items' files are listed, under the paths the proposers see: not the manifest, not
    the package's own layout, not a file that belongs to no item.  A prompt section's header
    name also gives its priority, which the manifest keeps.
    """
    # Imported here: the proposer package imports this one.
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (  # noqa: PLC0415
        harness_files,
        read_harness_surfaces,
    )

    return {
        file.path: (
            file.path if file.priority is None else f"{file.path} (priority {file.priority})",
            file.text.splitlines(keepends=True),
        )
        for file in harness_files(read_harness_surfaces(root))
    }


#: A candidate's one diff, beside its ``harness_refs.yaml``.
CHANGE_DIFF_FILE = "change.diff"


def change_diff_path(candidate_refs: str) -> Path:
    """Where a candidate's one diff is written: beside its harness refs."""
    return Path(candidate_refs).parent / CHANGE_DIFF_FILE


def _package_diff(parent_refs: str, candidate_refs: str, *, parent_id: str, candidate_id: str, output: Path) -> str:
    """Write the unified diff of the harness files that differ between two packages.

    Only changed files appear, under their virtual paths.  A candidate has one diff: the draw writes
    it against the derived-from node, and placement writes it again only when the candidate climbed
    to a higher ancestor.  Returns the path of the written diff.
    """
    parent_roots = _read_input_harness_refs(parent_refs)
    candidate_roots = _read_input_harness_refs(candidate_refs)
    if not parent_roots or not candidate_roots:
        return ""
    before = _package_texts(Path(next(iter(parent_roots.values()))))
    after = _package_texts(Path(next(iter(candidate_roots.values()))))
    chunks: list[str] = []
    for rel in sorted(before.keys() | after.keys()):
        old, new = before.get(rel), after.get(rel)
        if old == new:
            continue
        fromfile = f"{parent_id}/{old[0]}" if old is not None else "/dev/null"
        tofile = f"{candidate_id}/{new[0]}" if new is not None else "/dev/null"
        diff = "".join(difflib.unified_diff(old[1] if old else [], new[1] if new else [], fromfile, tofile))
        # Only the header changed (a section's priority): the headers alone show it.
        chunks.append(diff or f"--- {fromfile}\n+++ {tofile}\n")
    output.write_text("".join(chunks), encoding="utf-8")
    return str(output)


class _Placer:
    """The climbing-up mechanism, and the Blank-root gate.

    The climb walks up one ancestor at a time and stops at the first node the
    candidate improves on -- the proposal's "lowest ancestor", exactly.  Every
    node on the way up is checked, because the answer can change more than once
    going up (the unit test
    ``test_climb_stops_at_the_lowest_improving_ancestor_when_answers_flip`` pins
    such a tree).  A candidate that improves on no node on the way up goes under
    the Blank root, and the Blank-root gate decides whether its new lineage is
    live: how many more tasks its pass set holds than that of the node it was drawn
    from (``_blank_root_gate``).
    The Blank root itself is never compared.
    """

    def __init__(self, tree: HarnessTree, config: BranchingConfig) -> None:
        self.tree = tree
        self.config = config

    async def place(self, candidate: CandidateResult) -> Placement:
        derived = self.tree.node(candidate.derived_from_id)
        counts = candidate.counts
        # The candidate's pass set, built once from its counts: the Blank-root gate judges it, and the node stores it.
        pass_mask = stored_pass_mask(counts, self.tree.index, self.config.gap_rule)
        cache: dict[str, Comparison] = {}

        def comparison(node: _Node) -> Comparison:
            if node.node_id not in cache:
                cache[node.node_id] = self._compare(counts, node)
            return cache[node.node_id]

        def improves(node: _Node) -> bool:
            return comparison(node).improves(require_gain=self.config.require_gain)

        target, climbed = self._lowest_improving_ancestor(derived, improves)
        if target is not None:
            # Without require_gain a candidate that ties the node (no task lost or gained) goes under it too: its
            # reason says so, so that no report calls it an improvement.
            gained = bool(comparison(target).gains)
            if target is derived:
                reason = "candidate_improved_derived_from_node" if gained else "candidate_matched_derived_from_node"
            else:
                reason = (
                    "candidate_climbed_to_lowest_improving_ancestor"
                    if gained
                    else "candidate_climbed_to_lowest_matched_ancestor"
                )
            return await self._attach(
                candidate,
                parent=target,
                derived=derived,
                counts=counts,
                pass_mask=pass_mask,
                comparisons=cache,
                dead=False,
                reason=reason,
                climbed=climbed,
            )
        # A new lineage under the Blank root: it must clear the gate or it joins
        # the tree inert, with priority 0, instead of being thrown away.
        gate = self._blank_root_gate(pass_mask, derived, comparison(derived))
        return await self._attach(
            candidate,
            parent=self.tree.blank_root,
            derived=derived,
            counts=counts,
            pass_mask=pass_mask,
            comparisons=cache,
            dead=not gate["passed"],
            reason=("candidate_started_new_lineage" if gate["passed"] else gate["reason"]),
            climbed=True,
            gate=gate,
        )

    def _compare(self, counts: Mapping[str, TaskEpisodes], node: _Node) -> Comparison:
        """The gap rule for the candidate's counts against one node's frozen counts."""
        return compare_counts(
            counts, node=node.counts, node_id=node.node_id, index=self.tree.index, config=self.config.gap_rule
        )

    @staticmethod
    def _lowest_improving_ancestor(
        derived: _Node,
        improves: Callable[[_Node], bool],
    ) -> tuple[_Node | None, bool]:
        """Walk up from ``derived`` and stop at the first node C improves on.

        Returns the node and whether C climbed above ``derived``; the node is
        ``None`` when C improves on no node below the Blank root.
        """
        for depth, node in enumerate(derived.path_to_root()):
            if node.is_blank_root:
                break
            if improves(node):
                return node, depth > 0
        return None, True

    def _blank_root_gate(self, pass_mask: int, derived: _Node, against_derived: Comparison) -> dict[str, Any]:
        """The Blank-root gate: the candidate's pass set must hold at least ``blank_root_net_passes`` more tasks
        than that of the node it was drawn from; with ``enforce_loss_limit``, it may also lose at most
        ``blank_root_loss_budget`` tasks against that node.

        The net is of pass sets, never of episodes passed: a candidate runs its focus tasks in full and keeps the
        node's count wherever triage found no difference, so their episodes are not a like-for-like measurement,
        and a kept count puts a task in both pass sets or in neither.  ``pass_mask`` is the pass set the node will
        store; the derived-from node's is its frozen one.
        """
        rules = self.config.placement_rules
        passes, derived_passes = TaskIndex.count(pass_mask), TaskIndex.count(derived.pass_mask)
        net = passes - derived_passes
        enough = net >= rules.net_passes
        within_budget = rules.loss_budget is None or len(against_derived.losses) <= rules.loss_budget
        if enough and within_budget:
            reason = "blank_root_gate_passed"
        elif not enough:
            reason = "blank_root_gate_net_passes_below_threshold"
        else:
            reason = "blank_root_gate_loss_budget_exceeded"
        return {
            "passed": enough and within_budget,
            "reason": reason,
            "pass_set_size": passes,
            "derived_from_pass_set_size": derived_passes,
            "net_passes": net,
            "net_passes_needed": rules.net_passes,
            "gained_against_derived_from_node": list(against_derived.gains),
            "lost_against_derived_from_node": list(against_derived.losses),
            "loss_budget": rules.loss_budget,
        }

    async def _attach(
        self,
        candidate: CandidateResult,
        *,
        parent: _Node,
        derived: _Node,
        counts: Mapping[str, TaskEpisodes],
        pass_mask: int,
        comparisons: dict[str, Comparison],
        dead: bool,
        reason: str,
        climbed: bool,
        gate: dict[str, Any] | None = None,
    ) -> Placement:
        """Freeze the candidate's pass set and attach it under ``parent``.

        ``pass_mask`` is the pass set built from the candidate's counts (invariant 2
        in the ``tree_engine`` module docstring).  ``counts`` are the counts
        placement judged the candidate by; they are frozen with the node, in its
        commit.
        """
        index = self.tree.index
        # The draw wrote the diff against the derived-from node, assumed to be the tree parent.  A climb
        # proved otherwise: the diff is written again against the ancestor it climbed to.  The Blank root
        # has no harness, so a lineage root keeps its diff against the derived-from node.
        against = derived if parent.is_blank_root else parent
        output = change_diff_path(candidate.harness_refs_path)
        if against is derived and output.is_file():
            diff_path = str(output)
        else:
            diff_path = await asyncio.to_thread(
                _package_diff,
                against.harness_refs_path,
                candidate.harness_refs_path,
                parent_id=against.node_id,
                candidate_id=candidate.candidate_id,
                output=output,
            )
        node = _Node(
            candidate.candidate_id,
            candidate.harness_refs_path,
            pass_mask,
            derived_from_id=derived.node_id,
            draw=candidate.draw,
            placed=self.tree.next_placement(),
            eval_ref_paths=candidate.eval_ref_paths,
            own_eval_ref_paths=candidate.own_eval_ref_paths,
            dead=dead,
            dead_reason=reason,
            commit=Commit.freeze(
                node_id=candidate.candidate_id,
                parent_id=parent.node_id,  # placed-under A, not the derived-from B
                harness_refs_path=candidate.harness_refs_path,
                pass_task_ids=index.task_ids_of(pass_mask),
                counts=counts,
                diff_path=diff_path,
                derived_from_id=derived.node_id,
                hypothesis=candidate.hypothesis,
                explanation=candidate.explanation,
            ),
        )
        self.tree.connect_parent_child(parent, node)
        rehomed = self._rehome_siblings(node, parent)
        placement = Placement(
            candidate_id=candidate.candidate_id,
            derived_from_id=derived.node_id,
            placed_under_id=parent.node_id,
            node_id=node.node_id,
            pass_task_ids=tuple(index.task_ids_of(node.pass_mask)),
            dead=node.dead,
            reason=reason,
            climbed=climbed,
            lineage_root_id=node.lineage_root().node_id,
            comparisons=tuple(item.to_state() for item in comparisons.values()),
            blank_root_gate=dict(gate or {}),
            focus_task_ids=candidate.focus_task_ids,
        )
        node.placement = {**placement.to_state(), "rehomed_sibling_ids": list(rehomed)}
        return placement

    def _rehome_siblings(self, node: _Node, parent: _Node) -> tuple[str, ...]:
        """TBD in the proposal: move siblings of ``node`` that improve on it.

        Section 3.2 says "Other children of A which improve on C may become
        children of C instead, the algorithm for this choice is TBD".  Left as
        a no-op until the rule is decided.
        """
        return ()
