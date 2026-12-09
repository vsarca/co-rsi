# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The agent proposer's "Search tree" block (``proposer_core/search_tree.py``)."""

from __future__ import annotations

import copy

import yaml

from library.algorithms.wallace.operators._shared.wallace.proposer_core.search_tree import (
    read_search_tree,
    render_search_tree,
)

PARENT = "  ◀ PARENT: your candidate starts as a copy of this node"
THIS_DRAW = "c0006  ◀ THIS DRAW: the candidate you are writing, not placed yet"
SEED = "seed  LIVE | passes 2 tasks | seed  (lineage)"
C0001 = "c0001  LIVE | passes 3 tasks | beat its parent  (lineage)"
C0003 = "c0003  LIVE | passes 4 tasks | beat its parent" + PARENT
TOTALS = "The tree has 6 nodes (4 live, 2 dead); 2 draws are open, this one included."


def _node(node_id, parent_id, derived_from_id, passes, placed, *, reason="", dead=False):
    return {
        "node_id": node_id,
        "parent_id": parent_id,
        "derived_from_id": derived_from_id,
        "pass_task_ids": list(passes),
        "draw": placed,
        "placed": placed,
        "dead": dead,
        "dead_reason": reason if dead else "",
        "placement": {"reason": reason} if reason else {},
    }


def _state():
    """The seed; c0001 beat it and c0003 beat c0001; c0002, drawn from the seed, and c0004, drawn from c0003, died
    (dead nodes hang under the blank root); c0005, drawn from c0003, climbed to the seed.  Draw 6 is this one, from
    c0003; draw 7 is open, from the seed."""
    nodes = [
        _node("seed", "blank-root", "", "ab", 0),
        _node("c0001", "seed", "seed", "abc", 1, reason="candidate_improved_derived_from_node"),
        _node(
            "c0002", "blank-root", "seed", "a", 2, reason="blank_root_gate_no_gain_against_derived_from_node", dead=True
        ),
        _node("c0003", "c0001", "c0001", "abcd", 3, reason="candidate_improved_derived_from_node"),
        _node("c0004", "blank-root", "c0003", "a", 4, reason="blank_root_gate_no_gain_against_seed", dead=True),
        _node("c0005", "seed", "c0003", "abe", 5, reason="candidate_climbed_to_lowest_improving_ancestor"),
    ]
    return {
        "tree": {"seed_id": "seed", "nodes": nodes},
        "open_draws": [{"draw": 6, "node_id": "c0003"}, {"draw": 7, "node_id": "seed"}],
    }


def _lines(*lines):
    return "\n".join(lines)


def test_a_tree_under_the_cap_is_shown_whole_with_the_parent_its_lineage_and_the_open_draws_marked():
    text = render_search_tree(_state(), derived_from_id="c0003", draw=6, max_chars=10_000)

    assert text == _lines(
        TOTALS,
        "blank-root",
        "├── " + SEED,
        "│   ├── " + C0001,
        "│   │   └── " + C0003,
        "│   │       └── " + THIS_DRAW,
        "│   ├── c0005  LIVE | passes 3 tasks | parent c0003 | climbed: beat a node above its parent",
        "│   └── c0007  open draw, not placed yet",
        "├── c0002  DEAD | passes 1 task | parent seed | no gain over its parent",
        "└── c0004  DEAD | passes 1 task | parent c0003 | no gain over the seed",
    )


def test_a_cut_keeps_the_blank_root_the_lineage_root_the_parent_and_this_draw_and_tags_the_rest():
    text = render_search_tree(_state(), derived_from_id="c0003", draw=6, max_chars=1)

    # c0001, between the seed and the parent, is cut too: the parent hangs under its tag.
    assert text == _lines(
        TOTALS,
        "blank-root",
        "├── " + SEED,
        "│   ├── [1 node]",
        "│   │   └── " + C0003,
        "│   │       └── " + THIS_DRAW,
        "│   └── [1 node, 1 open draw]",
        "└── [2 nodes]",
    )


def test_a_cut_keeps_the_nearest_to_the_parent_by_tree_or_by_draw_and_of_those_as_near_the_newest():
    nearest = _lines(
        "blank-root",
        "├── " + SEED,
        "│   ├── [1 node]",
        "│   │   └── " + C0003,
        "│   │       └── " + THIS_DRAW,
        "│   ├── c0005  LIVE | passes 3 tasks | parent c0003 | climbed: beat a node above its parent",
        "│   └── [1 open draw]",
        "├── c0004  DEAD | passes 1 task | parent c0003 | no gain over the seed",
        "└── [1 node]",
    )

    text = render_search_tree(_state(), derived_from_id="c0003", draw=6, max_chars=len(nearest))

    # One step from the parent: c0001 along the tree; c0005 and the dead c0004, drawn from it, along draws (in the
    # tree they are three and four edges away).  Of the three, c0005 and c0004 are the newer: c0001 does not fit.
    assert text == f"{TOTALS}\n{nearest}"


def test_the_tree_is_read_from_the_saved_state_and_an_older_one_orders_its_nodes_by_draw(tmp_path):
    path = tmp_path / "tree_state.yaml"
    path.write_text(yaml.safe_dump(_state(), allow_unicode=True), encoding="utf-8")
    older = copy.deepcopy(_state())
    for node in older["tree"]["nodes"]:
        del node["placed"]

    expected = render_search_tree(_state(), derived_from_id="c0003", draw=6, max_chars=10_000)

    assert read_search_tree(path, derived_from_id="c0003", draw=6, max_chars=10_000) == expected
    assert render_search_tree(older, derived_from_id="c0003", draw=6, max_chars=10_000) == expected


def test_this_draw_is_shown_under_the_parent_even_when_the_saved_state_lists_no_open_draw():
    state = {"tree": {"seed_id": "seed", "nodes": [_node("seed", "blank-root", "", "ab", 0)]}}

    assert render_search_tree(state, derived_from_id="seed", draw=1, max_chars=10_000) == _lines(
        "The tree has 1 node (1 live, 0 dead); 1 draw is open, this one included.",
        "blank-root",
        "└── seed  LIVE | passes 2 tasks | seed" + PARENT,
        "    └── c0001  ◀ THIS DRAW: the candidate you are writing, not placed yet",
    )
