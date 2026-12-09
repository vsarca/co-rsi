# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The proposer database (``digester_core/database.py``).

The runs are a saved tree under ``tmp_path``: a ``tree_state.yaml`` and each candidate's ``record.json``.
"""

import asyncio
import json
import time
from pathlib import Path

import pytest
import yaml
from openjiuwen.rsi.events import EventProgress, EventStatus

from library.algorithms.wallace.operators._shared.wallace.digester_core import database as db_module
from library.algorithms.wallace.operators._shared.wallace.digester_core.database import TaskDatabase

_PROGRESS = EventProgress(iteration=1, total_iterations=3, score=None, baseline=None, usage=None)


def _ref(run_dir: Path, owner: str, task_id: str) -> str:
    """Where a counted run of ``task_id`` lies: in ``owner``'s folder."""
    base = run_dir / "episodes" / "seed" if owner == "seed" else run_dir / "candidates" / owner / "episodes"
    return str(base / task_id / "r001" / "eval_ref.yaml")


def _node(
    node_id: str,
    edited_from: str,
    draw: int,
    passes: dict[str, int],
    refs: list[str],
    *,
    explained: bool = True,
    dead_reason: str = "",
    placed: int | None = None,
) -> dict:
    """A saved node; every node but the seed has the hypothesis and, if ``explained``, the explanation of its draw.
    With a ``dead_reason`` it joined the tree dead.  Without ``placed``, it was placed in draw order."""
    seed = node_id == "seed"
    return {
        "node_id": node_id,
        "derived_from_id": edited_from,
        "draw": draw,
        "dead": bool(dead_reason),
        "dead_reason": dead_reason,
        "placed": draw if placed is None else placed,
        "commit": {
            "results": [
                {"task_id": task, "episodes": 4, "passes": count, "errors": 0} for task, count in passes.items()
            ],
            "hypothesis": "" if seed else f"H-{node_id}",
            "explanation": f"E-{node_id}" if explained and not seed else "",
        },
        "eval_ref_paths": refs,
    }


def _write_record(run_dir: Path, node_id: str, record: dict) -> None:
    path = run_dir / "candidates" / node_id / "proposer" / "record.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _agent_record(run_dir: Path, node_id: str, *edits: tuple[str, str, str, str, list[str]]) -> None:
    """The agent proposer's record: every edit call, ``(operation, surface, name, path, targets)``."""
    changes = [
        {
            "tool": "write_harness_item",
            "operation": operation,
            "surface": surface,
            "name": name,
            "path": path,
            "text": "SECTION-TEXT",
            "target_task_ids": targets,
            "explanation": "PROPOSER-NOTE",
        }
        for operation, surface, name, path, targets in edits
    ]
    _write_record(run_dir, node_id, {"edits": changes, "hypothesis": {"text": "IN-THE-RECORD"}})


def _tree(run_dir: Path, *nodes: dict) -> None:
    state = {"best_score": 0.9, "tree": {"seed_id": "seed", "nodes": list(nodes)}}
    (run_dir / "tree_state.yaml").write_text(yaml.safe_dump(state), encoding="utf-8")


def _family(run_dir: Path) -> None:
    """seed -> c0001 (copied a) -> c0002 (ran a); seed -> c0003 (ran a, aimed at b).

    c0003's explanation call failed.
    """
    _tree(
        run_dir,
        _node("seed", "blank-root", 0, {"a": 0, "b": 4}, [_ref(run_dir, "seed", "a"), _ref(run_dir, "seed", "b")]),
        _node("c0001", "seed", 1, {"a": 0, "b": 4}, [_ref(run_dir, "seed", "a"), _ref(run_dir, "c0001", "b")]),
        _node("c0002", "c0001", 2, {"a": 4}, [_ref(run_dir, "c0002", "a")]),
        _node(
            "c0003",
            "seed",
            3,
            {"a": 2},
            [_ref(run_dir, "c0003", "a")],
            explained=False,
            dead_reason="blank_root_gate_loss_budget_exceeded",
        ),
    )
    _agent_record(run_dir, "c0001", ("add", "skill", "k1", "", ["b"]))
    _agent_record(
        run_dir,
        "c0002",
        ("add", "prompt_section", "s2", "", ["a"]),
        ("modify", "prompt_section", "s2", "", ["b"]),
        ("modify", "skill", "k1", "SKILL.md", []),
        ("remove", "skill", "k1", "notes.md", ["a"]),
        ("add", "rail", "TmpRail", "", []),
        ("remove", "rail", "TmpRail", "", []),
        ("remove", "tool", "OldTool", "", ["a"]),
    )
    _agent_record(run_dir, "c0003", ("modify", "skill", "k1", "", ["b"]))


def _rows(database: TaskDatabase, table: str) -> list[tuple]:
    return database.conn.execute(f"SELECT * FROM {table} ORDER BY rowid;").fetchall()


def _node_tables(database: TaskDatabase) -> list[list[tuple]]:
    return [_rows(database, table) for table in ("Nodes", "Changes", "Counts")]


def test_the_node_tables_keep_each_attempt_and_only_the_counts_a_node_measured_itself(tmp_path):
    _family(tmp_path)
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))

    nodes, changes, counts = _node_tables(database)
    assert nodes == [
        ("seed", None, "live", None, None, 0),
        ("c0001", "seed", "live", "H-c0001", "E-c0001", 1),
        ("c0002", "c0001", "live", "H-c0002", "E-c0002", 2),
        ("c0003", "seed", "dead: lost too many tasks against its parent", "H-c0003", None, 3),
    ], "the hypothesis and explanation come from the commits, not the records; a dead node says why it is dead"
    assert changes == [
        ("c0001", "k1", "add", "skill", '["b"]'),
        # One row per item, with its net operation; an item added and removed again is left out.
        ("c0002", "s2", "add", "prompt_section", '["a", "b"]'),
        ("c0002", "k1", "modify", "skill", '["a"]'),
        ("c0002", "OldTool", "remove", "tool", '["a"]'),
        ("c0003", "k1", "modify", "skill", '["b"]'),
    ]
    assert counts == [
        ("a", "seed", 0, 4),
        ("b", "seed", 4, 4),
        ("b", "c0001", 4, 4),
        ("a", "c0002", 4, 4),
        ("a", "c0003", 2, 4),
    ], "c0001's count on a was kept by triage from seed, so it is left out"
    for left_out in ("SECTION-TEXT", "EXPECTED-EFFECT", "WHY-THE-PARENT-FAILED", "IN-THE-", "PROPOSER-NOTE", "0.9"):
        assert left_out not in str([nodes, changes, counts])


def test_a_task_whose_runs_all_gave_no_result_is_not_counted(tmp_path):
    no_result = _node("c0001", "seed", 1, {"a": 0}, [_ref(tmp_path, "c0001", "a")])
    no_result["commit"]["results"][0]["episodes"] = 0
    _tree(tmp_path, _node("seed", "blank-root", 0, {"a": 0}, [_ref(tmp_path, "seed", "a")]), no_result)
    _agent_record(tmp_path, "c0001", ("add", "skill", "k1", "", ["a"]))
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))

    assert _rows(database, "Counts") == [("a", "seed", 0, 4)]


def test_a_task_id_with_slashes_is_counted_for_the_node_that_ran_it(tmp_path):
    task = "test/algebra/1082.json"
    _tree(
        tmp_path,
        _node("seed", "blank-root", 0, {task: 0}, [_ref(tmp_path, "seed", task)]),
        _node("c0001", "seed", 1, {task: 4}, [_ref(tmp_path, "c0001", task)]),
    )
    _agent_record(tmp_path, "c0001", ("add", "skill", "k1", "", [task]))
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))

    assert _rows(database, "Counts") == [(task, "seed", 0, 4), (task, "c0001", 4, 4)], "MATH-500 ids hold '/'"


def test_a_refill_replaces_the_node_rows_in_one_transaction_and_keeps_the_digests(tmp_path):
    seed = _node("seed", "blank-root", 0, {"a": 0}, [_ref(tmp_path, "seed", "a")])
    _tree(tmp_path, seed)
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.put("c0001", "a", "D", digest_summary="d"))
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))
    _family(tmp_path)
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))
    before = _node_tables(database)
    assert [len(rows) for rows in before] == [4, 5, 5], "The second refill replaces the seed's rows with the tree's"

    _tree(tmp_path, seed, seed)  # the second seed breaks the Nodes key after the old rows were deleted
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))

    assert _node_tables(database) == before, "A failed refill is undone: the old rows stay"
    assert asyncio.run(database.get("c0001", "a")) == "D", "A refill never touches the digests"


def test_a_digest_is_saved_once_per_node_and_read_back_after_a_restart(tmp_path):
    digest = "⟦Agent's reply · S002⟧\nPrinted it: done. \x85 "

    async def save():
        database = TaskDatabase(tmp_path)
        await asyncio.gather(
            *(database.put(f"n{index}", "a", f"{digest} {index}", digest_summary=f"b{index}") for index in range(5))
        )
        await database.put("n0", "a", "a second digest", digest_summary="a second summary")
        database.close()

    asyncio.run(save())
    restarted = TaskDatabase(tmp_path)

    assert asyncio.run(restarted.get("n0", "a")) == f"{digest} 0"
    assert asyncio.run(restarted.get("n9", "a")) is None
    assert sorted(row[1] for row in _rows(restarted, "FailedEpisodeDigests")) == [f"n{index}" for index in range(5)]
    assert sorted(row[3] for row in _rows(restarted, "FailedEpisodeDigests")) == [f"b{index}" for index in range(5)], (
        "Each digest's summary is saved next to it, and the second one is not saved either"
    )


def test_a_summary_update_replaces_the_summary_and_keeps_the_digest(tmp_path):
    database = TaskDatabase(tmp_path)
    asyncio.run(database.put("n0", "a", "D", digest_summary="D, cut to fit"))
    assert asyncio.run(database.get_summary("n0", "a")) == "D, cut to fit"
    asyncio.run(database.update_summary("n0", "a", "S"))

    assert _rows(database, "FailedEpisodeDigests") == [("a", "n0", "D", "S")]
    assert (asyncio.run(database.get("n0", "a")), asyncio.run(database.get_summary("n0", "a"))) == ("D", "S")
    assert asyncio.run(database.get_summary("n0", "b")) is None


def test_the_engine_hook_refills_on_progress_only_and_never_raises(tmp_path):
    database = TaskDatabase(tmp_path / "db")

    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path / "no-run"))
    assert _rows(database, "Nodes") == [], "No saved tree: a warning, and the run goes on"

    _family(tmp_path)
    asyncio.run(database.sync_on_progress(EventStatus(status="running"), run_dir=tmp_path))
    assert _rows(database, "Nodes") == [], "Only a progress event refills the tables"

    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))
    assert {row[0] for row in _rows(database, "Nodes")} == {"seed", "c0001", "c0002", "c0003"}


def test_a_node_without_a_readable_record_loses_only_its_changes(tmp_path):
    _family(tmp_path)
    (tmp_path / "candidates" / "c0003" / "proposer" / "record.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "candidates" / "c0001" / "proposer" / "record.json").unlink()
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))

    nodes, changes, counts = _node_tables(database)
    assert len(nodes) == 4 and len(counts) == 5
    assert {row[0] for row in changes} == {"c0002"}


def test_layout_of_schemas(tmp_path):
    layouts = TaskDatabase(tmp_path).layouts

    assert isinstance(layouts, str), "One text, ready to paste into the subagents' prompt"
    tables = [part.split(" (", 1)[0] for part in layouts.split("\n\n")]
    assert tables == [
        "CREATE TABLE FailedEpisodeDigests",
        "CREATE TABLE PassedEpisodeDigests",
        "CREATE TABLE Nodes",
        "CREATE TABLE Changes",
        "CREATE TABLE Counts",
    ], "The five tables in the order they were made, a blank line between two, and no index rows"
    assert "-- passCount passes out of episodeCount episodes that gave a result" in layouts, "SQLite keeps the comments"


#: Numbers 1 to N as rows, put before a SELECT that reads ``n``.
_NUMBERS = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < {}) "


def test_a_query_answers_one_block_per_row_and_reads_what_the_run_wrote(tmp_path):
    _family(tmp_path)
    database = TaskDatabase(tmp_path / "run #1 at 100%")  # characters a "file:" URI must escape
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))
    asyncio.run(database.put("c0001", "a", "D", digest_summary="⟦Task⟧ do a\n⟦Judge⟧ not resolved"))

    nodes = asyncio.run(database.query("SELECT nodeID, hypothesis FROM Nodes ORDER BY rowid LIMIT 2;"))
    summaries = asyncio.run(database.query("SELECT nodeID, digest_summary FROM FailedEpisodeDigests;"))

    assert nodes == (
        "showing 2 of 2 rows\nrow 1\n  nodeID: seed\n  hypothesis: NULL\nrow 2\n  nodeID: c0001\n  hypothesis: H-c0001"
    )
    assert summaries == (
        "showing 1 of 1 rows\nrow 1\n  nodeID: c0001\n  digest_summary:\n    ⟦Task⟧ do a\n    ⟦Judge⟧ not resolved"
    ), "A value with line breaks goes below its column's name, indented"


def test_a_query_shows_200_rows_and_cuts_long_cells_and_long_answers(tmp_path):
    database = TaskDatabase(tmp_path)

    cell, answer = db_module._CELL_CHARS, db_module._ANSWER_CHARS
    many = asyncio.run(database.query(_NUMBERS.format(250) + "SELECT i FROM n;"))
    # hex() of a zeroblob gives two characters a byte: one cell over the limit, then two cells each just under it.
    long_cell = asyncio.run(database.query(f"SELECT hex(zeroblob({(cell + 10_000) // 2})) AS long;"))
    long_answer = asyncio.run(
        database.query(_NUMBERS.format(2) + f"SELECT hex(zeroblob({(cell - 1_000) // 2})) AS cell FROM n;")
    )

    assert many.startswith("showing 200 of 250 rows\nrow 1\n  i: 1\n") and many.endswith("\nrow 200\n  i: 200")
    assert "characters cut]..." in long_cell and len(long_cell) < cell + 100, "A cell keeps its start and end"
    assert long_answer.startswith("showing 2 of 2 rows\nrow 1\n  cell: 000"), "A cell under the limit is whole"
    assert len(long_answer) == answer and long_answer.endswith(
        f"[the answer is cut at {answer:,} characters: ask for fewer rows or columns]"
    )


def test_a_query_cannot_write_or_make_files(tmp_path):
    database = TaskDatabase(tmp_path)

    for sql in (
        "INSERT INTO Nodes VALUES ('x', NULL, 1, NULL, 0);",
        f"ATTACH DATABASE '{tmp_path / 'other.db'}' AS other;",
        f"VACUUM INTO '{tmp_path / 'copy.db'}';",
    ):
        assert asyncio.run(database.query(sql)).startswith("SQLite error occurred: "), sql

    assert _rows(database, "Nodes") == []
    made = [name for name in ("other.db", "copy.db", "proposer.db?mode=ro") if (tmp_path / name).exists()]
    assert made == [], "A query makes no file"


def test_a_query_that_runs_too_long_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "library.algorithms.wallace.operators._shared.wallace.digester_core.database._QUERY_SECONDS", 0.2
    )
    database = TaskDatabase(tmp_path)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) "

    for sql in (endless + "SELECT count(*) FROM n;", endless + "SELECT i FROM n;"):  # the second while counting
        started = time.monotonic()
        answer = asyncio.run(database.query(sql))
        assert answer.startswith("Stopped after 0.2 seconds: make the query smaller"), sql
        assert time.monotonic() - started < 5


def test_a_bad_query_gets_its_error_back_and_no_query_takes_the_run_lock(tmp_path):
    database = TaskDatabase(tmp_path)
    database.lock = None  # "with self.lock" would now raise: a query must not wait for the run's writes

    syntax = asyncio.run(database.query("SELEC 1;"))
    two = asyncio.run(database.query("SELECT 1; SELECT 2;"))
    count = asyncio.run(database.query("SELECT count(*) AS n FROM FailedEpisodeDigests;"))

    assert syntax == 'SQLite error occurred: near "SELEC": syntax error'
    assert two == "SQLite error occurred: You can only execute one statement at a time."
    assert count == "showing 1 of 1 rows\nrow 1\n  n: 0"


def test_the_overview_says_what_the_nodes_outside_the_lineage_hold_on_each_focus_task(tmp_path):
    _family(tmp_path)
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))
    for node_id, task_id in (("c0003", "a"), ("c0001", "b"), ("c0002", "c")):
        asyncio.run(database.put(node_id, task_id, "D", digest_summary="d"))

    # The parent c0002's lineage is seed -> c0001 -> c0002; only c0003 is outside it.
    lines = asyncio.run(database.overview("c0002", ["a", "b", "z"], ["seed", "c0001"])).splitlines()

    assert lines[:5] == [
        "- The tree: 3 nodes made 5 changes to harness items in all, and 2 wrote an explanation; 3 digests of "
        "failed episodes of 3 nodes, and 0 of passed episodes of 0 nodes.",
        # The lineage's results and changes are in the proposer's lineage blocks, so only c0003's count.
        "- Focus task a: 1 node outside the lineage tested it (0 passed every episode, 1 some episodes, 0 none); 1 "
        "other "
        "node with a digest of a failed episode of it, and 0 with a digest of a passed episode; 0 nodes outside "
        "the lineage "
        "aimed a change at it.",
        # An ancestor's digest counts: the proposer does not have it.
        "- Focus task b: 0 nodes outside the lineage tested it (0 passed every episode, 0 some episodes, 0 none); "
        "1 other "
        "node with a digest of a failed episode of it, and 0 with a digest of a passed episode; 1 node outside the "
        "lineage "
        "aimed a change at it.",
        "- Focus task z: no node outside the lineage has its own result on it or a change aimed at it, and no other "
        "node has a digest of it.",
        "- The parent (node c0002): its own results on 0 other tasks (0 passed every episode), and its digests of "
        "failed "
        "episodes of 1 other task.",
    ]
    assert lines[5].startswith("The lineage is the parent and the nodes above it") and len(lines) == 6
    assert lines[5].endswith(
        "All of it is as of when this block was written: other draws can add nodes, changes, "
        "results and digests while you work."
    )
    # The seed as the parent: its own results on the tasks outside its focus (b passes every run, a none).
    assert asyncio.run(database.overview("seed", ["a"])).splitlines()[-2] == (
        "- The parent (node seed): its own results on 1 other task (1 passed every episode), and its digests of failed "
        "episodes of 0 other tasks."
    )
    assert "its own results on 1 other task (0 passed every episode)" in asyncio.run(database.overview("seed", ["b"]))


def test_a_passed_episode_is_saved_by_its_run_and_never_touches_the_failed_digest(tmp_path):
    database = TaskDatabase(tmp_path)

    async def save():
        await database.put("n0", "a", "FAILED", digest_summary="failed, cut to fit")
        await database.put("n0", "a", "PASSED 2", digest_summary="p2", digest_type="passed", episode_id="r002")
        await database.put("n0", "a", "PASSED 4", digest_summary="p4", digest_type="passed", episode_id="r004")
        await database.put("n0", "a", "again", digest_summary="again", digest_type="passed", episode_id="r004")
        await database.update_summary("n0", "a", "the passed run's summary", episode_id="r004")

    asyncio.run(save())

    assert _rows(database, "FailedEpisodeDigests") == [("a", "n0", "FAILED", "failed, cut to fit")]
    assert _rows(database, "PassedEpisodeDigests") == [
        ("a", "n0", "r002", "PASSED 2", "p2"),
        ("a", "n0", "r004", "PASSED 4", "the passed run's summary"),
    ], "Every passed run has its row; a second save of one is not kept"
    assert asyncio.run(database.get("n0", "a")) == "FAILED"
    assert asyncio.run(database.get("n0", "a", episode_id="r004")) == "PASSED 4"
    assert asyncio.run(database.get("n0", "a", episode_id="r001")) is None
    assert asyncio.run(database.passed_episodes("n0")) == {"a": ["r002", "r004"]}
    assert asyncio.run(database.passed_episodes("n9")) == {}


@pytest.mark.parametrize(("digest_type", "episode_id"), [("Failed", ""), ("fail", ""), ("passed", ""), ("", "r001")])
def test_a_digest_of_an_unknown_kind_is_refused_not_filed_as_a_success(tmp_path, digest_type, episode_id):
    database = TaskDatabase(tmp_path)
    with pytest.raises(ValueError, match="digest_type"):
        asyncio.run(database.put("n0", "a", "D", digest_summary="d", digest_type=digest_type, episode_id=episode_id))
    assert _rows(database, "FailedEpisodeDigests") == [] and _rows(database, "PassedEpisodeDigests") == []


def test_a_subagent_can_read_a_passed_and_a_failed_episode_of_one_node_and_task_side_by_side(tmp_path):
    database = TaskDatabase(tmp_path)
    asyncio.run(database.put("n0", "a", "F", digest_summary="failed summary"))
    asyncio.run(database.put("n0", "a", "P", digest_summary="passed summary", digest_type="passed", episode_id="r003"))
    asyncio.run(database.put("n1", "a", "F", digest_summary="no pass to pair it with"))

    answer = asyncio.run(
        database.query(
            "SELECT f.nodeID, p.episodeID, f.digest_summary AS failed, p.digest_summary AS passed "
            "FROM FailedEpisodeDigests f JOIN PassedEpisodeDigests p USING (taskID, nodeID) WHERE f.taskID = 'a';"
        )
    )

    assert answer == (
        "showing 1 of 1 rows\nrow 1\n  nodeID: n0\n  episodeID: r003\n"
        "  failed: failed summary\n  passed: passed summary"
    )


def test_the_overview_counts_passed_episodes_and_names_the_parents_own_which_the_proposer_has_not_read(tmp_path):
    _family(tmp_path)
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))
    asyncio.run(database.put("c0002", "a", "D", digest_summary="d"))
    for node_id, task_id, episode_id in (("c0002", "a", "r002"), ("c0002", "a", "r004"), ("c0003", "a", "r001")):
        asyncio.run(
            database.put(node_id, task_id, "P", digest_summary="p", digest_type="passed", episode_id=episode_id)
        )
    asyncio.run(database.put("c0002", "z", "P", digest_summary="p", digest_type="passed", episode_id="r001"))

    lines = asyncio.run(database.overview("c0002", ["a", "z"], ["seed", "c0001"])).splitlines()

    assert lines[0].endswith("1 digest of failed episodes of 1 node, and 4 of passed episodes of 2 nodes.")
    assert lines[1] == (
        "- Focus task a: 1 node outside the lineage tested it (0 passed every episode, 1 some episodes, 0 none); 0 "
        "other "
        "nodes with a digest of a failed episode of it, and 1 with a digest of a passed episode; 0 nodes outside "
        "the lineage "
        "aimed a change at it. The parent's own passed episodes of it: 2 digests in the database, which you have "
        "not read."
    )
    assert lines[2] == (
        "- Focus task z: no node outside the lineage has its own result on it or a change aimed at it, and no other "
        "node has a digest of it. The parent's own passed episodes of it: 1 digest in the database, which you have not "
        "read."
    ), "A focus task with nothing else in the tree still shows the parent's passed run"


def _placed_family(run_dir: Path) -> None:
    """``_family``'s nodes as placed: c0003 (draw 3) was placed before c0002 (draw 2); then c0004 changed k1 again."""
    _tree(
        run_dir,
        _node("seed", "blank-root", 0, {"a": 0}, [_ref(run_dir, "seed", "a")], placed=0),
        _node("c0001", "seed", 1, {"a": 0}, [_ref(run_dir, "c0001", "a")], placed=1),
        _node("c0002", "c0001", 2, {"a": 4}, [_ref(run_dir, "c0002", "a")], placed=3),
        _node("c0003", "seed", 3, {"a": 2}, [_ref(run_dir, "c0003", "a")], placed=2),
        _node("c0004", "seed", 4, {"a": 2}, [_ref(run_dir, "c0004", "a")], placed=4),
    )
    _agent_record(run_dir, "c0001", ("add", "skill", "k1", "", ["a"]))
    _agent_record(
        run_dir,
        "c0002",
        ("add", "prompt_section", "s2", "", ["a"]),
        ("modify", "skill", "k1", "SKILL.md", []),
        ("remove", "tool", "OldTool", "", ["a"]),
    )
    _agent_record(run_dir, "c0003", ("modify", "skill", "k1", "", ["a"]))
    _agent_record(run_dir, "c0004", ("modify", "skill", "k1", "", ["a"]))


def test_the_surface_history_counts_each_surface_in_the_tree_and_in_the_nodes_placed_last(tmp_path):
    _placed_family(tmp_path)
    database = TaskDatabase(tmp_path / "db")
    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))

    history = asyncio.run(database.surface_history(["prompt_section", "skill", "tool", "rail"], 2)).splitlines()

    assert history[:5] == [
        "The tree has 4 nodes besides the seed. By surface:",
        "- prompt_section: 1 item change; last changed by node c0002, with 1 node placed after it",
        "- skill: 4 item changes; last changed by node c0004, with 0 nodes placed after it",
        "- tool: 1 item change; last changed by node c0002, with 1 node placed after it",
        "- rail: 0 item changes",
    ], "The seed is not counted, and a surface no node changed is still named"
    assert history[5:10] == [
        "The last 2 nodes placed, by surface:",
        "- prompt_section: 1 item change; last changed by node c0002, with 1 node placed after it",
        "- skill: 2 item changes; last changed by node c0004, with 0 nodes placed after it",
        "- tool: 1 item change; last changed by node c0002, with 1 node placed after it",
        "- rail: 0 item changes",
    ], "Placement order, not draw order: the last 2 are c0004 and c0002, which was placed after c0003"
    assert history[10].startswith("All of it is as of when this block was written")


def test_the_surface_history_names_only_the_given_surfaces_and_says_when_only_the_seed_is_placed(tmp_path):
    _placed_family(tmp_path)
    database = TaskDatabase(tmp_path / "db")
    assert asyncio.run(database.surface_history(["skill"], 3)).startswith(
        "The tree holds only the seed, which changed nothing"
    )

    asyncio.run(database.sync_on_progress(_PROGRESS, run_dir=tmp_path))
    history = asyncio.run(database.surface_history(["skill"], 10))

    assert "prompt_section:" not in history and "- skill: 4 item changes" in history
    assert "The last 4 nodes placed" in history, "Asking for more nodes than the tree has lists them all"
