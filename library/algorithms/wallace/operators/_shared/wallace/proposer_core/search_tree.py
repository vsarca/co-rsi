# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The agent proposer's "Search tree" block: the Wallace tree as ``scripts/rsi/wallace/show_tree.py`` draws it,
seen from one draw.

Each node sits under the node it was placed under, as in the tree: a node that climbed, or a dead one (dead nodes
hang under the blank root), says which node it was drawn from.  The draw's derived-from node (B) and B's lineage are
marked, and each open draw (not placed yet) hangs under the node it was drawn from, this draw among them.

When the tree is longer than the cap, the nodes farthest from B are cut first, and of those equally far,
the ones placed earliest; the blank root, the root of B's lineage, B and this draw always stay.
Each cut part leaves a tag such as ``[7 nodes]`` where it was.  A node's distance from B is the shorter
of two, each measured on its own: along the tree, and along derived-from links.  So the dead nodes derived from B, which
hang under the blank root, are as near as its children.

Its agent-facing text uses prompt language, whose words can differ from the code's: see
``wallace_harness/PROMPT_TERMS.md``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

#: The blank root's id, as a lineage root's ``parent_id`` names it (``ingredient/tree.py``).
BLANK_ROOT = "blank-root"

#: The placement reasons in the proposer's words; a reason not named here is shown as it is.
REASONS = {
    "candidate_improved_derived_from_node": "beat its parent",
    "candidate_climbed_to_lowest_improving_ancestor": "climbed: beat a node above its parent",
    "candidate_matched_derived_from_node": "tied its parent: no task gained or lost",
    "candidate_climbed_to_lowest_matched_ancestor": "climbed: tied a node above its parent",
    "candidate_started_new_lineage": "started a new lineage",
    "blank_root_gate_net_passes_below_threshold": "passes too few tasks more than its parent",
    "blank_root_gate_no_gain_against_derived_from_node": "no gain over its parent",
    "blank_root_gate_no_gain_against_seed": "no gain over the seed",
    "blank_root_gate_loss_budget_exceeded": "lost too many tasks against its parent",
}


def read_search_tree(tree_state: Path, *, derived_from_id: str, draw: int, max_chars: int) -> str:
    """``render_search_tree`` for the run's ``tree_state.yaml``."""
    # libyaml's safe loader when installed: the file grows with every node.
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    state = yaml.load(tree_state.read_text(encoding="utf-8"), Loader=loader)
    return render_search_tree(state, derived_from_id=derived_from_id, draw=draw, max_chars=max_chars)


def render_search_tree(state: Mapping[str, Any], *, derived_from_id: str, draw: int, max_chars: int) -> str:
    """The block's text for draw ``draw`` of ``derived_from_id``, from a saved run state: a line of totals, then the
    tree, cut to at most ``max_chars`` characters unless what always stays is longer."""
    return _SearchTree(state, derived_from_id=derived_from_id, draw=draw).text(max_chars)


class _SearchTree:
    def __init__(self, state: Mapping[str, Any], *, derived_from_id: str, draw: int) -> None:
        tree = state["tree"]
        self.seed_id = str(tree.get("seed_id") or "")
        self.derived_from_id = derived_from_id
        self.this_draw = f"c{draw:04d}"
        self.nodes: dict[str, Mapping[str, Any]] = {str(node["node_id"]): node for node in tree["nodes"]}
        #: Placed nodes and open draws under each node (``BLANK_ROOT`` under the blank root), placed ones in the
        #: order they were placed, then open draws in draw order.
        self.children: dict[str, list[str]] = {}
        self.under: dict[str, str] = {}
        #: The node each node or open draw was drawn from, where it is in the tree (the seed was drawn from none).
        self.derived_from: dict[str, str] = {}
        #: Recency, for cutting the oldest first: a node's ``placed`` number; open draws are newer than any node.
        self.recency: dict[str, tuple[int, int]] = {}
        for node_id, node in sorted(self.nodes.items(), key=lambda item: _placed(item[1])):
            self._attach(node_id, str(node.get("parent_id") or BLANK_ROOT))
            self.recency[node_id] = (0, _placed(node))
            derived = str(node.get("derived_from_id") or "")
            if derived in self.nodes:
                self.derived_from[node_id] = derived
        opened = {f"c{int(item['draw']):04d}": str(item["node_id"]) for item in state.get("open_draws") or []}
        opened.setdefault(self.this_draw, derived_from_id)
        self.open_draws = set(opened)
        for candidate_id, derived_from in sorted(opened.items()):
            self._attach(candidate_id, derived_from)
            self.derived_from[candidate_id] = derived_from
            self.recency[candidate_id] = (1, int(candidate_id[1:]))
        self.lineage = self._lineage()

    def _attach(self, item: str, under: str) -> None:
        self.under[item] = under
        self.children.setdefault(under, []).append(item)

    def _lineage(self) -> list[str]:
        """B and its ancestors, B first."""
        lineage, node_id = [], self.derived_from_id
        while node_id != BLANK_ROOT and node_id in self.under:
            lineage.append(node_id)
            node_id = self.under[node_id]
        return lineage

    # -- choosing what to show ----------------------------------------------------

    def text(self, max_chars: int) -> str:
        everything = set(self.under) | {BLANK_ROOT}
        tree = self._render(everything)
        if len(tree) <= max_chars:
            return f"{self._totals()}\n{tree}"
        kept = {BLANK_ROOT, self.derived_from_id, self.this_draw}
        if self.lineage:
            kept.add(self.lineage[-1])
        distance = self._distances()
        rest = sorted(
            (item for item in self.under if item not in kept),
            key=lambda item: (distance.get(item, len(self.under)), tuple(-part for part in self.recency[item])),
        )
        tree = self._render(kept)
        for item in rest:
            kept.add(item)
            longer = self._render(kept)
            if len(longer) > max_chars:
                break
            tree = longer
        return f"{self._totals()}\n{tree}"

    def _distances(self) -> dict[str, int]:
        """Each node's and open draw's distance from B: the fewer of its edges along the tree and its
        links along derived-from.  Each is counted on its own: a path that mixes the two would put every lineage
        root three steps from B, through one of the dead nodes derived from it and the blank root."""
        along_tree = _hops(self.derived_from_id, self.under)
        along_draws = _hops(self.derived_from_id, self.derived_from)
        return {
            item: min(along_tree.get(item, len(self.under)), along_draws.get(item, len(self.under)))
            for item in along_tree.keys() | along_draws.keys()
        }

    def _totals(self) -> str:
        dead = sum(bool(node.get("dead")) for node in self.nodes.values())
        opened = len(self.open_draws)
        return (
            f"The tree has {_n(len(self.nodes), 'node')} ({len(self.nodes) - dead} live, {dead} dead); "
            f"{_n(opened, 'draw')} {'is' if opened == 1 else 'are'} open, this one included."
        )

    # -- drawing ---------------------------------------------------------------------

    def _render(self, shown: set[str]) -> str:
        lines = [BLANK_ROOT]
        self._walk(BLANK_ROOT, "", shown, lines)
        return "\n".join(lines)

    def _walk(self, item: str, prefix: str, shown: set[str], lines: list[str]) -> None:
        """Draw what hangs under ``item``.  Each hidden part becomes a tag; the shown items below a hidden part
        hang under its tag, and the hidden parts with nothing shown below them share one tag, drawn last."""
        entries: list[tuple[str, Any]] = []
        nodes = draws = 0
        for child in self.children.get(item, ()):
            if child in shown:
                entries.append(("item", child))
                continue
            hidden_nodes, hidden_draws, below = self._hidden(child, shown)
            if below:
                entries.append(("tag", (hidden_nodes, hidden_draws, below)))
            else:
                nodes, draws = nodes + hidden_nodes, draws + hidden_draws
        if nodes or draws:
            entries.append(("tag", (nodes, draws, [])))
        for index, (kind, value) in enumerate(entries):
            last = index == len(entries) - 1
            branch, indent = ("└── ", "    ") if last else ("├── ", "│   ")
            if kind == "item":
                lines.append(f"{prefix}{branch}{self._line(value)}")
                self._walk(value, prefix + indent, shown, lines)
                continue
            hidden_nodes, hidden_draws, below = value
            lines.append(f"{prefix}{branch}{_tag(hidden_nodes, hidden_draws)}")
            for number, item_below in enumerate(below):
                end = number == len(below) - 1
                lines.append(f"{prefix}{indent}{'└── ' if end else '├── '}{self._line(item_below)}")
                self._walk(item_below, prefix + indent + ("    " if end else "│   "), shown, lines)

    def _hidden(self, top: str, shown: set[str]) -> tuple[int, int, list[str]]:
        """The hidden part that starts at ``top``: its nodes, its open draws, and the shown items right below it."""
        nodes = draws = 0
        below: list[str] = []
        stack = [top]
        while stack:
            item = stack.pop()
            if item in self.open_draws:
                draws += 1
            else:
                nodes += 1
            for child in reversed(self.children.get(item, ())):
                if child in shown:
                    below.append(child)
                else:
                    stack.append(child)
        below.sort(key=lambda item: self.recency[item])
        return nodes, draws, below

    def _line(self, item: str) -> str:
        if item == self.this_draw:
            return f"{item}  ◀ THIS DRAW: the candidate you are writing, not placed yet"
        if item in self.open_draws:
            return f"{item}  open draw, not placed yet"
        node = self.nodes[item]
        passes = len(node.get("pass_task_ids") or [])
        parts = ["DEAD" if node.get("dead") else "LIVE", f"passes {_n(passes, 'task')}"]
        derived = str(node.get("derived_from_id") or "")
        if derived and derived != str(node.get("parent_id") or ""):
            parts.append(f"parent {derived}")
        if item == self.seed_id:
            parts.append("seed")
        else:
            reason = (node.get("placement") or {}).get("reason") or node.get("dead_reason") or ""
            if reason:
                parts.append(REASONS.get(reason, reason))
        line = f"{item}  {' | '.join(parts)}"
        if item == self.derived_from_id:
            return f"{line}  ◀ PARENT: your candidate starts as a copy of this node"
        if item in self.lineage:
            return f"{line}  (lineage)"
        return line


def _hops(start: str, links: Mapping[str, str]) -> dict[str, int]:
    """How many ``links`` (each item to the one it hangs from) lie between ``start`` and each item it reaches."""
    neighbours: dict[str, list[str]] = {}
    for item, other in links.items():
        neighbours.setdefault(item, []).append(other)
        neighbours.setdefault(other, []).append(item)
    distance = {start: 0}
    queue = deque([start])
    while queue:
        item = queue.popleft()
        for other in neighbours.get(item, ()):
            if other not in distance:
                distance[other] = distance[item] + 1
                queue.append(other)
    return distance


def _placed(node: Mapping[str, Any]) -> int:
    """The node's place in the order nodes joined the tree; a tree saved before that was recorded has its draw."""
    return int(node.get("placed", node.get("draw", 0)) or 0)


def _tag(nodes: int, draws: int) -> str:
    parts = [_n(nodes, "node")] if nodes else []
    if draws:
        parts.append(_n(draws, "open draw"))
    return f"[{', '.join(parts)}]"


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"
