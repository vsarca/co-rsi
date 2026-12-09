# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The lineage blocks, and the agent-core prompts that take them.

The analyzer, the planner, the executor and the repair agent each take one
``lineage_context`` string.  These tests build that string from the lineage
blocks and check that each prompt carries it, and that a lineage root (no
ancestors) adds no lineage block at all.
"""

import json
from pathlib import Path

import pytest
import yaml
from openjiuwen.rsi.harness_rsi.evaluation_result_analyzer.analyzer import _build_diagnosis_prompt
from openjiuwen.rsi.harness_rsi.evaluation_result_analyzer.case_reader import (
    CaseAnalysisInput,
    DeterministicSignals,
)
from openjiuwen.rsi.harness_rsi.member_optimizer.action_executor import MemberActionExecutorAgent
from openjiuwen.rsi.harness_rsi.member_optimizer.action_planner import MemberActionPlannerAgent
from openjiuwen.rsi.harness_rsi.member_optimizer.schema import (
    MechanismAttributionReport,
    MemberOptimizationAction,
    RoleAttributionReport,
)
from openjiuwen.rsi.harness_rsi.member_optimizer.verification import HarnessRepairAgent

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, LineageLog, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import _Node
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import AgentProposerConfig
from library.algorithms.wallace.operators._shared.wallace.proposer_core.lineage import (
    LineageDetail,
    read_lineage_detail,
    render_lineage_sections,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import (
    HarnessSurfaces,
    PromptSectionItem,
)
from library.algorithms.wallace.operators._shared.wallace.tree_engine import (
    BranchingConfig,
    Draw,
    HarnessTree,
    TaskIndex,
)

TASKS = ["task0", "task1", "task2"]


def _commit(
    node_id: str,
    parent_id: str,
    passes: tuple[str, ...],
    *,
    diff_path: str = "",
    derived_from_id: str | None = None,
    hypothesis: str = "",
    explanation: str = "",
) -> Commit:
    """A frozen commit; every node but the seed was drawn from its parent unless ``derived_from_id`` says otherwise."""
    return Commit(
        node_id=node_id,
        parent_id=parent_id,
        harness_refs_path=f"/h/{node_id}.yaml",
        pass_task_ids=passes,
        results=tuple(TaskEpisodes(task_id=task_id, episodes=4, passes=4) for task_id in passes),
        diff_path=diff_path,
        derived_from_id=("" if node_id == "seed" else parent_id) if derived_from_id is None else derived_from_id,
        hypothesis=hypothesis,
        explanation=explanation,
    )


def _assignment(lineage: LineageLog) -> Draw:
    parent = lineage.expected_parent
    return Draw(
        draw=1,
        node_id=parent.node_id,
        harness_refs_path=parent.harness_refs_path,
        focus_task_ids=tuple(task for task in TASKS if task not in {item.task_id for item in parent.results}),
        priority=1.0,
        lineage=lineage,
    )


def _lineage_context() -> str:
    """seed -> c0001 -> c0003, rendered exactly as the proposer renders it."""
    seed = _commit("seed", "blank-root", ("task0",))
    middle = _commit(
        "c0001",
        "seed",
        ("task0", "task1"),
        diff_path="middle.diff",
        hypothesis="MIDDLE-HYPOTHESIS",
        explanation="MIDDLE-EXPLANATION",
    )
    # Drawn from c0001's sibling and climbed: its hypothesis is about that node, not its parent.
    parent = _commit(
        "c0003",
        "c0001",
        ("task0", "task1", "task2"),
        diff_path="parent.diff",
        derived_from_id="c0002",
        hypothesis="PARENT-HYPOTHESIS",
        explanation="PARENT-EXPLANATION",
    )
    detail = LineageDetail(
        root_surfaces=HarnessSurfaces(
            prompt_sections=(
                PromptSectionItem(name="base", text="SEED-ONLY-INSTRUCTION", file="prompt_sections/base.md"),
            )
        ),
        diff_texts={"c0003": "+PARENT-DIFF-LINE", "c0001": "+MIDDLE-DIFF-LINE"},
    )
    assignment = _assignment(LineageLog.from_chain((seed, middle, parent)))
    sections = render_lineage_sections(assignment, detail, TASKS, max_item_chars=1_000)
    return "\n\n".join(section.text for section in sections)


LINEAGE = _lineage_context()
# What every lineage-aware prompt must show: the seed's own content, each
# node's results, and each node's change; a change tag names the node's parent (here c0002, which c0003
# was drawn from), and its diff is against the node above it.
EXPECTED = (
    "## Lineage root harness (node seed)",
    "SEED-ONLY-INSTRUCTION",
    "## Lineage\n",
    "### seed",
    "### c0001",
    "### c0003",
    "- task1: no result (not run, or every episode ended in an error)",
    "- task1: passed 4 of 4 episodes",
    '<change node="c0001" parent="seed">',
    "<hypothesis>\nMIDDLE-HYPOTHESIS\n</hypothesis>",
    "<explanation>\nMIDDLE-EXPLANATION\n</explanation>",
    "<diff>\n+MIDDLE-DIFF-LINE\n</diff>",
    '<change node="c0003" parent="c0002">',
    "<hypothesis>\nPARENT-HYPOTHESIS\n</hypothesis>",
    "<explanation>\nPARENT-EXPLANATION\n</explanation>",
    "<diff>\n+PARENT-DIFF-LINE\n</diff>",
)


def _assert_has_lineage(prompt: str) -> None:
    missing = [text for text in EXPECTED if text not in prompt]
    assert not missing, f"lineage missing from prompt: {missing}"


def test_lineage_root_renders_no_lineage_block():
    seed = _commit("seed", "blank-root", ("task0",))
    assignment = _assignment(LineageLog.from_chain((seed,)))

    sections = render_lineage_sections(
        assignment, LineageDetail(root_surfaces=None, diff_texts={}), TASKS, max_item_chars=1_000
    )

    assert sections == []


def test_lineage_context_lists_the_nodes_oldest_first_each_with_its_change():
    assert LINEAGE.index("### seed") < LINEAGE.index("### c0001") < LINEAGE.index("### c0003")
    for node in ("c0001", "c0003"):
        change = f'<change node="{node}"'
        assert LINEAGE.index(f"### {node}") < LINEAGE.index(change), "the change is in its node's block"
    assert LINEAGE.index('<change node="c0001"') < LINEAGE.index("### c0003"), "the next node follows"
    assert '<change node="seed"' not in LINEAGE, "the seed was made by no draw"


def test_a_change_shows_only_what_was_recorded():
    """A missing hypothesis or explanation is left out; a change with no diff says so."""
    seed = _commit("seed", "blank-root", ("task0",))
    bare = _commit("c0001", "seed", ("task0", "task1"), diff_path="bare.diff")
    no_diff = _commit("c0003", "c0001", ("task0", "task1"), hypothesis="ONLY-HYPOTHESIS")
    assignment = _assignment(LineageLog.from_chain((seed, bare, no_diff)))
    detail = LineageDetail(root_surfaces=None, diff_texts={"c0001": "+BARE-DIFF"})

    sections = render_lineage_sections(assignment, detail, TASKS, max_item_chars=1_000)
    text = "\n\n".join(section.text for section in sections)

    assert '<change node="c0001" parent="seed">\n<diff>\n+BARE-DIFF\n</diff>\n</change>' in text
    assert (
        '<change node="c0003" parent="c0001">\n<hypothesis>\nONLY-HYPOTHESIS\n</hypothesis>\n(no diff recorded)'
    ) in text
    assert "<explanation>" not in text


def test_a_lineage_root_under_the_blank_root_shows_its_hypothesis_and_explanation_without_a_diff():
    """A candidate that climbed past the seed starts a lineage: its draw still wrote both."""
    root = _commit(
        "c0001",
        "blank-root",
        ("task1",),
        derived_from_id="seed",
        hypothesis="ROOT-HYPOTHESIS",
        explanation="ROOT-EXPLANATION",
    )
    child = _commit("c0003", "c0001", ("task1", "task2"), diff_path="child.diff")
    assignment = _assignment(LineageLog.from_chain((root, child)))
    detail = LineageDetail(root_surfaces=None, diff_texts={"c0003": "+CHILD"})

    text = "\n\n".join(
        section.text for section in render_lineage_sections(assignment, detail, TASKS, max_item_chars=1_000)
    )

    assert (
        '<change node="c0001" parent="seed">\n<hypothesis>\nROOT-HYPOTHESIS\n</hypothesis>\n'
        "<explanation>\nROOT-EXPLANATION\n</explanation>\n(a lineage root: no node above it to diff against)\n</change>"
    ) in text


def test_the_lineage_blocks_show_the_hypothesis_and_explanation_stored_in_the_tree(tmp_path):
    """Tree state -> restore -> lineage_of -> the lineage blocks."""
    seed_refs = _write_package(tmp_path, "seed", "Handles task0.")
    child_refs = _write_package(tmp_path, "child", "Handles task0.\nHandles task1.")
    diff_path = tmp_path / "child.diff"
    diff_path.write_text("+Handles task1.\n", encoding="utf-8")
    index = TaskIndex(tuple(TASKS))
    tree = HarnessTree(index, BranchingConfig())
    seed_commit = Commit(
        node_id="seed",
        parent_id="blank-root",
        harness_refs_path=seed_refs,
        pass_task_ids=("task0",),
        results=(TaskEpisodes(task_id="task0", episodes=4, passes=4),),
    )
    seed = tree.plant_seed(seed_refs, index.mask(["task0"]), commit=seed_commit)
    child = _Node(
        "c0001",
        child_refs,
        index.mask(["task0", "task1"]),
        derived_from_id="seed",
        commit=Commit(
            node_id="c0001",
            parent_id="seed",
            harness_refs_path=child_refs,
            pass_task_ids=("task0", "task1"),
            results=(TaskEpisodes(task_id="task1", episodes=4, passes=4),),
            diff_path=str(diff_path),
            derived_from_id="seed",
            hypothesis="TREE-HYPOTHESIS",
            explanation="TREE-EXPLANATION",
        ),
    )
    tree.connect_parent_child(seed, child)
    restored = HarnessTree(index, BranchingConfig())
    restored.restore(tree.to_state())
    assignment = _assignment(restored.lineage_of(restored.node("c0001")))

    fused = render_lineage_sections(
        assignment,
        read_lineage_detail(assignment, tmp_path / "fused"),
        TASKS,
        max_item_chars=AgentProposerConfig().max_item_chars,
    )
    fused_text = "\n\n".join(section.text for section in fused)
    for expected in (
        "## Lineage root harness (node seed)",
        "Handles task0.",
        "<hypothesis>\nTREE-HYPOTHESIS\n</hypothesis>",
        "<explanation>\nTREE-EXPLANATION\n</explanation>",
        "<diff>\n+Handles task1.\n</diff>",
    ):
        assert expected in fused_text


def _write_package(root: Path, name: str, text: str) -> str:
    package = root / name
    (package / "prompt_sections").mkdir(parents=True)
    (package / "prompt_sections" / "base.md").write_text(text + "\n", encoding="utf-8")
    (package / "manifest.json").write_text(
        json.dumps(
            {
                "id": name,
                "package_type": "plugin",
                "version": "1.0.0",
                "prompt_sections": [{"file": "prompt_sections/base.md"}],
            }
        ),
        encoding="utf-8",
    )
    refs = root / f"{name}_refs.yaml"
    refs.write_text(yaml.safe_dump({"version": 1, "harness_refs": {"solver": str(package)}}), encoding="utf-8")
    return str(refs)


# -- the analyzer ---------------------------------------------------------------


def _diagnosis_prompt(tmp_path: Path, lineage_context: str) -> str:
    result_path = tmp_path / "case_001" / "result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text("{}", encoding="utf-8")
    task = CaseAnalysisInput(
        case_id="case_001",
        status="failed",
        score=0.0,
        input="solve 1 + 1",
        expected=None,
        response="3",
        error="",
        evaluation_method="llm_as_judge",
        evaluation_passed=False,
        evaluation_reason="wrong answer",
        evaluation_metadata={},
        trace_path=str(result_path.parent / "trace.json"),
        result_path=str(result_path),
    )
    return _build_diagnosis_prompt(
        case=task,
        signals=DeterministicSignals(method="llm_as_judge"),
        retrieved_experience=None,
        evidence_summary_available=False,
        source_stage="wallace_branching_draw",
        lineage_context=lineage_context,
    )


def test_diagnosis_prompt_carries_the_lineage_before_the_closing_instruction(tmp_path):
    prompt = _diagnosis_prompt(tmp_path, LINEAGE)

    _assert_has_lineage(prompt)
    assert "### Lineage" in prompt
    # The request still ends with the instruction to return JSON.
    assert prompt.index("### Lineage") < prompt.index("Diagnose the independent root causes")


def test_diagnosis_prompt_has_no_lineage_block_without_ancestors(tmp_path):
    prompt = _diagnosis_prompt(tmp_path, "")

    assert "### Lineage" not in prompt
    assert "## Lineage\n" not in prompt


# -- the planner, the executor and the repair agent --------------------------------


def _plan_message(lineage_context: str) -> str:
    return MemberActionPlannerAgent._build_user_message(
        targets=[],
        role_attribution_report=RoleAttributionReport(),
        mechanism_attribution_report=MechanismAttributionReport(),
        action_definitions=[],
        lineage_context=lineage_context,
    )


def _executor_message(lineage_context: str) -> str:
    action = MemberOptimizationAction(
        action_id="act_prompt",
        role="solver",
        action_group="prompt",
        operation="modify",
        action_type="prompt_refinement",
        target_path="prompt_sections/lesson.md",
        declared_write_paths=["prompt_sections/lesson.md"],
    )
    return MemberActionExecutorAgent("unused")._build_user_message(
        action,
        plan_summary="Refine the lesson.",
        allowed_skills=[],
        allowed_tools=[],
        lineage_context=lineage_context,
    )


def _repair_message(lineage_context: str, tmp_path: Path) -> str:
    integration = tmp_path / "integration"
    (integration / "rails").mkdir(parents=True, exist_ok=True)
    (integration / "rails" / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    return HarnessRepairAgent(model_config_ref="unused")._build_repair_user_message(
        role="solver",
        role_integration_worktree=integration,
        failed_checks=[{"name": "python_compile:solver/rails/broken.py", "status": "failed", "error": "bad"}],
        lineage_context=lineage_context,
    )


@pytest.mark.parametrize(
    ("build", "before"),
    [
        (lambda lineage, _: _plan_message(lineage), "## Output"),
        (lambda lineage, _: _executor_message(lineage), "## Current Declared File Contents"),
        (_repair_message, "## Output"),
    ],
    ids=["planner", "executor", "repair"],
)
def test_optimizer_prompts_carry_the_lineage(tmp_path, build, before):
    message = build(LINEAGE, tmp_path)

    _assert_has_lineage(message)
    assert message.index("## Lineage\n") < message.index(before)

    assert "## Lineage\n" not in build("", tmp_path)


# -- one block per node, and the oldest nodes go first when the room is short ---------------------


def _long_chain():
    """seed -> n1 -> n2 -> n3 -> parent, each change with a 400-character diff."""
    ids = ["seed", "n1", "n2", "n3", "parent"]
    commits, diffs = [], {}
    for number, node_id in enumerate(ids):
        if number == 0:
            commits.append(_commit(node_id, "blank-root", ("task0",)))
            continue
        commits.append(
            _commit(node_id, ids[number - 1], ("task0",), diff_path=f"{node_id}.diff", explanation=f"EXPLAIN-{node_id}")
        )
        diffs[node_id] = f"+{node_id}-LINE " * 40
    detail = LineageDetail(
        root_surfaces=HarnessSurfaces(
            prompt_sections=(
                PromptSectionItem(name="base", text="SEED-ONLY-INSTRUCTION", file="prompt_sections/base.md"),
            )
        ),
        diff_texts=diffs,
    )
    return _assignment(LineageLog.from_chain(commits)), detail


def _long_sections():
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.prompt import ContextSection

    assignment, detail = _long_chain()
    parent = [ContextSection("derived_from_harness", "h" * 10), ContextSection("derived_from_results", "r" * 10)]
    return [*parent, *render_lineage_sections(assignment, detail, TASKS, max_item_chars=1_000)]


def _chars(sections):
    return sum(len(section.text) + 2 for section in sections)


def test_each_node_has_one_block_holding_its_results_and_the_change_that_made_it():
    sections = _long_sections()
    nodes = {section.name: section.text for section in sections if section.name.startswith("lineage_node:")}

    assert list(nodes) == [f"lineage_node:{node}" for node in ("seed", "n1", "n2", "n3", "parent")], "oldest first"
    assert nodes["lineage_node:n2"].startswith("### n2\n- task0: passed 4 of 4 episodes")
    assert "EXPLAIN-n2" in nodes["lineage_node:n2"] and "+n2-LINE" in nodes["lineage_node:n2"]
    assert "<change" not in nodes["lineage_node:seed"], "the root has no change"


def test_a_lineage_that_fits_is_left_whole():
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.lineage import trim_lineage

    sections = _long_sections()

    assert trim_lineage(sections, room=_chars(sections)) == (sections, [])


def test_the_oldest_nodes_are_left_out_first_until_it_fits():
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.lineage import trim_lineage

    sections = _long_sections()
    two_out = [s for s in sections if s.name not in ("lineage_root_harness", "lineage_node:seed", "lineage_node:n1")]

    trimmed, dropped = trim_lineage(sections, room=_chars(two_out) + 400)
    text = "\n\n".join(section.text for section in trimmed)

    assert dropped == ["seed", "n1"]
    assert "## Lineage trimmed" in text and "The 2 oldest nodes of the lineage (seed, n1)" in text
    assert "### seed" not in text and "### n1" not in text and "SEED-ONLY-INSTRUCTION" not in text
    assert "### n2" in text and "### n3" in text and "### parent" in text
    assert "EXPLAIN-parent" in text and "EXPLAIN-n1" not in text


def test_the_parent_stays_even_when_nothing_else_fits():
    from library.algorithms.wallace.operators._shared.wallace.proposer_core.lineage import trim_lineage

    trimmed, dropped = trim_lineage(_long_sections(), room=50)
    text = "\n\n".join(section.text for section in trimmed)

    assert dropped == ["seed", "n1", "n2", "n3"]
    assert "### parent" in text and "EXPLAIN-parent" in text
    assert [section.name for section in trimmed if section.name.startswith("derived_from_")] == [
        "derived_from_harness",
        "derived_from_results",
    ]
