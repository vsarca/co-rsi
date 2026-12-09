# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The lineage blocks: the seed's harness, every ancestor's results, every change.

Shown by the agent proposer and the hypothesis and explanation calls after B's blocks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _counted, _prepare_package
from library.algorithms.wallace.operators._shared.wallace.proposer_core.prompt import (
    ContextSection,
    _result_line,
    render_harness,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    HarnessSurfaces,
    read_harness_surfaces,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.system_prompts import improver_prompt as prompts

#: Prefix of the name of a node's block; the rest is the node's id.
NODE_PREFIX = "lineage_node:"


def render_lineage_node(commit: Commit, task_ids: list[str], change: str = "") -> str:
    """One node's block: its counted results on the tasks, then the change that made it, if it has one."""
    counted = _counted(commit)
    lines = [f"### {commit.node_id}", *(_result_line(task_id, counted) for task_id in task_ids)]
    if change:
        lines.append(change)
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class LineageDetail:
    """What the lineage blocks show besides the commits: the root's harness and the diff texts."""

    #: The lineage root's harness, or ``None`` when the root is B.
    root_surfaces: HarnessSurfaces | None
    #: Node id -> the text of its commit's diff, for nodes that have one.
    diff_texts: dict[str, str]


def read_lineage_detail(assignment: Draw, output_dir: Path) -> LineageDetail:
    """Read the root's harness (copied under ``output_dir/lineage_root_harness``) and every change's diff.

    A missing diff file raises ``OSError``.
    """
    lineage = assignment.lineage
    if lineage is None:
        return LineageDetail(root_surfaces=None, diff_texts={})
    root_surfaces = None
    if lineage.root.node_id != lineage.expected_parent.node_id:
        _, package = _prepare_package(lineage.root.harness_refs_path, output_dir / "lineage_root_harness")
        root_surfaces = read_harness_surfaces(package)
    return LineageDetail(
        root_surfaces=root_surfaces,
        diff_texts={
            commit.node_id: Path(commit.diff_path).read_text(encoding="utf-8")
            for commit in lineage.chain[1:]
            if commit.diff_path
        },
    )


def render_change(commit: Commit, diff_text: str, *, is_root: bool) -> str:
    """What made one node: the hypothesis its draw started from, its explanation, then its diff.

    The hypothesis is about the node the draw started from, which is not the node's tree parent when
    the node climbed.  The prompts call that node its parent (``PROMPT_TERMS.md``), so the change tag's
    ``parent`` names it, for the hypothesis too.  A lineage root has no diff to show.
    """
    lines = [f'<change node="{commit.node_id}" parent="{commit.derived_from_id}">']
    if commit.hypothesis.strip():
        lines.extend(["<hypothesis>", commit.hypothesis.strip(), "</hypothesis>"])
    if commit.explanation.strip():
        lines.extend(["<explanation>", commit.explanation.strip(), "</explanation>"])
    if is_root:
        lines.append(prompts.ROOT_NO_DIFF)
    elif diff_text.strip():
        lines.extend(["<diff>", diff_text.rstrip(), "</diff>"])
    else:
        lines.append(prompts.NO_DIFF)
    lines.append("</change>")
    return "\n".join(lines)


def render_lineage_sections(
    assignment: Draw,
    detail: LineageDetail,
    task_ids: list[str],
    *,
    max_item_chars: int,
    max_skill_chars: int | None = None,
) -> list[ContextSection]:
    """The lineage blocks above the parent: root harness, every node's results, every change.

    Shared by both proposers.  Empty when there is no lineage above B.
    """
    lineage = assignment.lineage
    if lineage is None or len(lineage.chain) < 2:
        return []
    sections: list[ContextSection] = []
    if detail.root_surfaces is not None:
        sections.append(
            ContextSection(
                "lineage_root_harness",
                render_harness(
                    lineage.root.node_id,
                    detail.root_surfaces,
                    max_item_chars=max_item_chars,
                    label=prompts.SEED_HARNESS_LABEL,
                    max_skill_chars=max_skill_chars,
                ),
            )
        )
    sections.append(ContextSection("lineage_header", prompts.LINEAGE_HEADER))
    for position, commit in enumerate(lineage.chain):
        # The seed was made by no draw; every other node was, a lineage root under the Blank root included.
        change = ""
        if commit.derived_from_id:
            change = render_change(commit, detail.diff_texts.get(commit.node_id, ""), is_root=position == 0)
        sections.append(ContextSection(NODE_PREFIX + commit.node_id, render_lineage_node(commit, task_ids, change)))
    return sections


def trim_lineage(sections: list[ContextSection], *, room: int) -> tuple[list[ContextSection], list[str]]:
    """``sections`` within ``room`` characters if the lineage's oldest nodes can be left out; the ids left out.

    Takes the oldest node's block (and the root's harness with it) out, again and again, until
    the blocks fit; a note after the lineage header names them.  B's block is the
    last one and always stays, as do all the other blocks: if they are still over ``room``,
    so be it.  Shared by both proposers; each passes the room its other blocks leave.
    """
    kept = list(sections)
    dropped: list[str] = []
    while _joined_chars(_with_note(kept, dropped)) > room:
        nodes = [section for section in kept if section.name.startswith(NODE_PREFIX)]
        if len(nodes) < 2:
            break
        dropped.append(nodes[0].name[len(NODE_PREFIX) :])
        kept = [section for section in kept if section is not nodes[0] and section.name != "lineage_root_harness"]
    return _with_note(kept, dropped), dropped


def _with_note(sections: list[ContextSection], dropped: list[str]) -> list[ContextSection]:
    if not dropped:
        return sections
    note = ContextSection(
        "lineage_trimmed", prompts.LINEAGE_TRIMMED.format(count=len(dropped), nodes=", ".join(dropped))
    )
    at = next(index for index, section in enumerate(sections) if section.name == "lineage_header") + 1
    return [*sections[:at], note, *sections[at:]]


def _joined_chars(sections: Sequence[ContextSection]) -> int:
    """The length of ``sections`` joined with a blank line ("\\n\\n"), one join counted per block."""
    return sum(len(section.text) + 2 for section in sections)
