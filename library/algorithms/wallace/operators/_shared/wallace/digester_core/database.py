# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import yaml
from openjiuwen.core.common.logging import logger
from openjiuwen.rsi.events import EventProgress

from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import _clip
from library.algorithms.wallace.operators._shared.wallace.proposer_core.search_tree import REASONS

#: Limits of one research query (``TaskDatabase.query``): the rows shown, the characters kept of each cell and of
#: the whole answer (the harness tool's answer too), and the seconds before the query is stopped.  Sized for GPT-6
#: Luna's window: a cell holds a whole SWE-bench digest (~200,000 characters), and an answer stays under the 240,000
#: characters past which the agent offloads one message (``context_window`` in models/gpt6_luna_high.yaml).
_QUERY_ROWS = 200
_CELL_CHARS = 200_000
_ANSWER_CHARS = 230_000
_QUERY_SECONDS = 10.0

#: Why placement left a node dead (``ingredient/placement.py``), in the words of the Nodes table's ``status``:
#: the search tree's (``search_tree.REASONS``), so that both say the same.
_DEAD_REASONS = {reason: words for reason, words in REASONS.items() if reason.startswith("blank_root_gate_")}


class TaskDatabase:
    """The proposer database: the digesters' digests, and each node's attempt and counts for the subagents.

    FailedEpisodeDigests holds one failed episode of a node on a task, to learn from what went wrong;
    PassedEpisodeDigests holds every passed episode of the same node on the same task, to learn from what went right
    (and to tell a way of working from a lucky pass).

    Each digest is saved with its ``digest_summary``, at most ``DigesterSwarm.summary_chars`` long, for the subagents
    to scan many at once; the full digest stays next to it, for the proposer and a restarted run.

    A node's ``hypothesis`` is what its draw found wrong with the node it was drawn from (``derivedFromNodeID``),
    and its ``explanation`` is how its change tried to fix that; either may be NULL.  ``Changes`` has one row
    per item the node's change touched.

    The schema comments are agent-facing text, in prompt language, whose words can differ from the code's: see
    ``wallace_harness/PROMPT_TERMS.md``.
    """

    def __init__(self, path: str | Path) -> None:
        """Open ``<path>/proposer.db``; the folder, the file and the tables are created when missing."""
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path / "proposer.db", check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.lock = threading.Lock()
        # building db tables
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS FailedEpisodeDigests (
                -- One row per node and task: the digest of the node's own first failed episode of the task. It is
                -- made for the tasks the node's change was aimed at, once the node is tested (also when the node is
                -- then placed dead), and for a task the node is later drawn with in focus. No row: the task was
                -- never one of those, every one of the node's own episodes of it passed, or making the digest failed.
                taskID TEXT NOT NULL,
                nodeID TEXT NOT NULL,
                -- digest: the episode with parts cut out, copied word for word except code's tags and marks in ⟦ ⟧
                -- and ⟪ ⟫. It can be over 200,000 characters: read it in pieces with substr(digest, start, length).
                digest TEXT NOT NULL,
                -- digest_summary: at most 5,000 characters. If it starts with "⟦Episode outcome⟧", it is the digest
                -- itself. Otherwise it starts with ⟦Harness use⟧ lines, which code copied from the digest's episode
                -- outcome: the tools and skills the agent was given, and which it used. A model wrote the rest, one
                -- line per turn under ⟦Task⟧, ⟦Agent⟧, ⟦System log⟧ or ⟦Judge⟧, and only its text in double quotes
                -- or backticks is meant to be copied word for word from the digest. Either kind may be cut to fit,
                -- at "...[N characters cut]...".
                digest_summary TEXT NOT NULL,
                CONSTRAINT PK_task_node PRIMARY KEY (taskID, nodeID)
            ) STRICT;
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS PassedEpisodeDigests (
                -- One row per passed episode, at most 2 per node and task: the digests of the node's own first
                -- passed episodes of the task, made together with its FailedEpisodeDigests row. With the
                -- FailedEpisodeDigests row of the same nodeID and taskID it shows a passed and a failed episode of
                -- the same harness on the same task. A node that passed every episode has no FailedEpisodeDigests
                -- row: compare with the failed episode of its parent (derivedFromNodeID), whose harness differs by
                -- this node's change. A pass can be luck: Counts has the node's passes out of its episodes. No row:
                -- the task was never one of those tasks, none of the node's own episodes of it passed, or making
                -- the digest failed.
                taskID TEXT NOT NULL,
                nodeID TEXT NOT NULL,
                episodeID TEXT NOT NULL,  -- which of the node's episodes of the task, such as r003
                -- digest and digest_summary: as in FailedEpisodeDigests. A passed episode's hold the answer or patch
                -- the judge accepted: they show how the episode worked, and are never text for a harness.
                digest TEXT NOT NULL,
                digest_summary TEXT NOT NULL,
                CONSTRAINT PK_task_node_run PRIMARY KEY (taskID, nodeID, episodeID)
            ) STRICT;
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS Nodes (
                -- One row per node of the tree, refilled each time a node is placed: a draw still being written or
                -- tested has no row yet.
                nodeID TEXT PRIMARY KEY,
                -- derivedFromNodeID: this node's parent, the node that was drawn to make it: its harness is the
                -- parent's with this node's change (NULL for the seed). The parent is not always the node above it
                -- in the tree: placement can put a node under another one.
                derivedFromNodeID TEXT,
                -- status: 'live', or 'dead: <why>'. A dead node passed too few tasks more than its parent, or (with
                -- the loss limit on) it lost too many tasks against its parent; in runs before 2026-11-16, it gained
                -- no task over its parent or the seed. It stays in the tree as a lesson, and no draw picks it. Its
                -- own episodes are digested like a live node's.
                status TEXT NOT NULL,
                -- hypothesis: what the draw found wrong with the parent (derivedFromNodeID). explanation: how this
                -- node's change tried to fix that, and why. Both were written before the node was tested: they say
                -- what was intended, not what happened, which is in Counts. Either may be NULL.
                hypothesis TEXT,
                explanation TEXT,
                -- placed: the order nodes were placed in, from 1; 0 for the seed. Draws run in parallel and finish
                -- in any order, so it is not the order they were drawn in. ORDER BY placed DESC: the newest first.
                placed INT NOT NULL
            ) STRICT;
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS NodesByPlacement ON Nodes (placed);")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS Changes (
                -- One row per harness item a node's change touched; refilled each time a node is placed, like Nodes.
                nodeID TEXT NOT NULL,
                name TEXT NOT NULL,
                -- operation: the net result of all the node's edits to the item: add, modify or remove. An item
                -- added and then removed has no row, and removing one file of a skill is a modify.
                operation TEXT NOT NULL,
                surface TEXT NOT NULL,  -- the item's kind: prompt_section, skill, tool or rail
                -- targetTasks: a JSON list of the task ids the node's proposer aimed the item at; search it with
                -- json_each(targetTasks).
                targetTasks TEXT CHECK(json_valid(targetTasks)) NOT NULL,
                FOREIGN KEY (nodeID) REFERENCES Nodes (nodeID)
            ) STRICT;
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS ChangesByNode ON Changes (nodeID);")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS Counts (
                -- passCount passes out of episodeCount episodes that gave a result, all of them the node's own
                -- episodes of the task; refilled each time a node is placed, like Nodes. No row for a node and
                -- task: either the node kept its parent's count (its first one or two episodes agreed with that
                -- count), so follow derivedFromNodeID back to the nearest node with a row;
                -- or none of its episodes gave a result.
                taskID TEXT NOT NULL,
                nodeID TEXT NOT NULL,
                passCount INT NOT NULL,
                episodeCount INT NOT NULL,
                FOREIGN KEY (nodeID) REFERENCES Nodes (nodeID),
                CONSTRAINT PK_task_node PRIMARY KEY (taskID, nodeID)
            ) STRICT;
        """)
        # layouts of the 5 created tables for the subagents to understand the db better
        self.layouts = self.conn.execute("""
            SELECT group_concat(sql, '\n\n' ORDER BY rowid)
            FROM sqlite_master
            WHERE type = 'table'
        """).fetchone()[0]

    async def get(self, node_id: str, task_id: str, *, episode_id: str = "") -> str | None:
        """The saved digest of this node and task's failed episode, or with ``episode_id`` of that passed episode;
        or None."""
        return await asyncio.to_thread(self._read_digest, node_id, task_id, "digest", episode_id)

    async def get_summary(self, node_id: str, task_id: str) -> str | None:
        """The saved summary of this node and task's failed-run digest, or None."""
        return await asyncio.to_thread(self._read_digest, node_id, task_id, "digest_summary", "")

    def _read_digest(self, node_id: str, task_id: str, column: str, episode_id: str) -> str | None:
        with self.lock:
            if episode_id:
                row = self.conn.execute(
                    f"SELECT {column} FROM PassedEpisodeDigests WHERE taskID = ? AND nodeID = ? AND episodeID = ?;",
                    (task_id, node_id, episode_id),
                ).fetchone()
            else:
                row = self.conn.execute(
                    f"SELECT {column} FROM FailedEpisodeDigests WHERE taskID = ? AND nodeID = ?;", (task_id, node_id)
                ).fetchone()
        return None if row is None else row[0]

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
        """Save a digest with its summary, the short version the subagents read; a second one of the same row is not
        saved.

        ``digest_type`` "failed" saves the node and task's failed-run digest in FailedEpisodeDigests, where ``get``
        reads it.
        "passed" saves the digest of the passed episode ``episode_id`` (the run's folder name, such as ``r003``) in
        PassedEpisodeDigests.  Anything else is refused: a typo must not file a failed episode as a success.
        """
        if digest_type == "failed":
            await asyncio.to_thread(self._upload_digest, node_id, task_id, digest, digest_summary)
        elif digest_type == "passed" and episode_id:
            await asyncio.to_thread(
                self._upload_passed_episode_digest, node_id, task_id, episode_id, digest, digest_summary
            )
        else:
            raise ValueError(
                f"digest_type is 'failed', or 'passed' with an episode_id: got {digest_type!r} and {episode_id!r}"
            )

    def _upload_digest(self, node_id: str, task_id: str, digest: str, digest_summary: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO FailedEpisodeDigests VALUES (?, ?, ?, ?);",
                (task_id, node_id, digest, digest_summary),
            )

    def _upload_passed_episode_digest(
        self, node_id: str, task_id: str, episode_id: str, digest: str, digest_summary: str
    ) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO PassedEpisodeDigests VALUES (?, ?, ?, ?, ?);",
                (task_id, node_id, episode_id, digest, digest_summary),
            )

    async def update_summary(self, node_id: str, task_id: str, digest_summary: str, *, episode_id: str = "") -> None:
        """Replace the summary saved with a digest; the digest stays.  Without ``episode_id``, the node and task's
        failed-run digest; with it, the digest of that passed episode."""
        await asyncio.to_thread(self._update_summary, node_id, task_id, digest_summary, episode_id)

    def _update_summary(self, node_id: str, task_id: str, digest_summary: str, episode_id: str) -> None:
        with self.lock, self.conn:
            if episode_id:
                self.conn.execute(
                    "UPDATE PassedEpisodeDigests SET digest_summary = ? "
                    "WHERE taskID = ? AND nodeID = ? AND episodeID = ?;",
                    (digest_summary, task_id, node_id, episode_id),
                )
            else:
                self.conn.execute(
                    "UPDATE FailedEpisodeDigests SET digest_summary = ? WHERE taskID = ? AND nodeID = ?;",
                    (digest_summary, task_id, node_id),
                )

    async def passed_episodes(self, node_id: str) -> dict[str, list[str]]:
        """The node's passed episodes that have a digest in PassedEpisodeDigests: task id -> run ids, in order."""
        return await asyncio.to_thread(self._passed_episodes, node_id)

    def _passed_episodes(self, node_id: str) -> dict[str, list[str]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT taskID, episodeID FROM PassedEpisodeDigests WHERE nodeID = ? ORDER BY taskID, episodeID;",
                (node_id,),
            ).fetchall()
        runs: dict[str, list[str]] = {}
        for task_id, episode_id in rows:
            runs.setdefault(task_id, []).append(episode_id)
        return runs

    async def sync_on_progress(self, event: object, *, run_dir: Path) -> None:
        """The engine's ``on_event``: after each saved tree, refill Nodes, Changes and Counts from it.

        The engine does not catch a callback's error, so a failed refill only logs a warning; the next one redoes it.
        """
        if not isinstance(event, EventProgress):
            return
        try:
            await asyncio.to_thread(self._upload_nodes, run_dir)
        except Exception as exc:  # noqa: BLE001 - the run must not stop for its database
            logger.warning("proposer database: nodes not refilled: %s: %s", type(exc).__name__, exc)

    def _upload_nodes(self, run_dir: Path) -> None:
        nodes, changes, counts = _node_rows(run_dir)
        with self.lock, self.conn:  # one transaction: if anything fails, the old rows stay
            # Rows that point at a node go first, or the foreign keys refuse to delete it.
            self.conn.execute("DELETE FROM Changes;")
            self.conn.execute("DELETE FROM Counts;")
            self.conn.execute("DELETE FROM Nodes;")
            self.conn.executemany("INSERT INTO Nodes VALUES (?, ?, ?, ?, ?, ?);", nodes)
            self.conn.executemany("INSERT INTO Changes VALUES (?, ?, ?, ?, ?);", changes)
            self.conn.executemany("INSERT INTO Counts VALUES (?, ?, ?, ?);", counts)

    async def query(self, sql_cmd: str) -> str:
        """Run one SQL statement of a research subagent and return the answer as text, or the error.

        The statement runs on a read-only connection of its own, so it takes no lock and cannot write; ``ATTACH``
        and ``VACUUM INTO``, which would write other files, are refused, and it is stopped after
        ``_QUERY_SECONDS``.  The answer says how many rows there are and shows the first ``_QUERY_ROWS``, one
        block per row: each column on its own line, a value with line breaks indented below its column's name,
        NULL spelled out.  Each cell is cut to ``_CELL_CHARS`` characters and the answer to ``_ANSWER_CHARS``.
        """
        return await asyncio.to_thread(self._sql_execute, sql_cmd)

    def _sql_execute(self, sql_cmd: str) -> str:
        # A "file:" URI, so that mode=ro applies: a plain path would open a new file named "proposer.db?mode=ro".
        tmp_conn = sqlite3.connect((self.path / "proposer.db").resolve().as_uri() + "?mode=ro", uri=True)
        try:
            tmp_conn.execute("PRAGMA query_only = ON")
            tmp_conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)  # ATTACH and VACUUM INTO would write other files
            deadline = time.monotonic() + _QUERY_SECONDS

            def _expired() -> bool:
                """SQLite calls it every 1000 steps, with no argument; True stops the query."""
                return time.monotonic() >= deadline

            tmp_conn.set_progress_handler(_expired, 1000)
            # done setting up, now execute then return
            cursor = tmp_conn.execute(sql_cmd)
            columns = [column[0] for column in cursor.description or ()]
            rows = cursor.fetchmany(_QUERY_ROWS)
            total = len(rows) + sum(1 for _ in cursor)  # reading the rest to count them is under the deadline too
        except sqlite3.Error as e:
            if getattr(e, "sqlite_errorname", None) == "SQLITE_INTERRUPT":
                return (
                    f"Stopped after {_QUERY_SECONDS:g} seconds: make the query smaller, for example with LIMIT or a "
                    "narrower WHERE."
                )
            error_msg = f"SQLite error occurred: {e}"
            return error_msg
        finally:
            tmp_conn.close()
        lines = [f"showing {len(rows)} of {total} rows"]
        for number, row in enumerate(rows, start=1):
            lines.append(f"row {number}")
            for name, value in zip(columns, row, strict=False):
                text = "NULL" if value is None else _clip(str(value), _CELL_CHARS)
                if "\n" in text:
                    lines.append(f"  {name}:")
                    lines.extend(f"    {line}" for line in text.split("\n"))
                else:
                    lines.append(f"  {name}: {text}")
        answer = "\n".join(lines)
        if len(answer) > _ANSWER_CHARS:
            note = f"\n...[the answer is cut at {_ANSWER_CHARS:,} characters: ask for fewer rows or columns]"
            answer = answer[: _ANSWER_CHARS - len(note)] + note
        return answer

    async def overview(self, node_id: str, task_ids: Sequence[str], ancestors: Sequence[str] = ()) -> str:
        """How much the database holds, for a draw of ``node_id``: the tree's totals; for each of ``task_ids`` (the
        draw's focus tasks), the results and changes of the nodes outside its lineage (``node_id`` and its
        ``ancestors``, whose results on the focus tasks and changes the proposer has), the digests of every node
        but ``node_id``, and ``node_id``'s own passed-run digests, which the proposer has not read; and
        ``node_id``'s own results and digests on its other tasks.

        Plain facts, one line each, for the proposer's "Research database" block, by which it sizes its research.
        """
        return await asyncio.to_thread(self._overview, node_id, tuple(task_ids), tuple(ancestors))

    def _overview(self, node_id: str, task_ids: tuple[str, ...], ancestors: tuple[str, ...]) -> str:
        lineage = json.dumps([node_id, *ancestors])
        with self.lock:
            # The tree's node count, the dead ones too, is in the "Search tree" block.
            (explained,) = self.conn.execute("SELECT count(explanation) FROM Nodes;").fetchone()
            items, changers = self.conn.execute("SELECT count(*), count(DISTINCT nodeID) FROM Changes;").fetchone()
            digests, digested = self.conn.execute(
                "SELECT count(*), count(DISTINCT nodeID) FROM FailedEpisodeDigests;"
            ).fetchone()
            passes, passers = self.conn.execute(
                "SELECT count(*), count(DISTINCT nodeID) FROM PassedEpisodeDigests;"
            ).fetchone()
            lines = [
                f"- The tree: {_n(changers, 'node')} made {_n(items, 'change')} to harness items in all, and "
                f"{explained} wrote an explanation; {_n(digests, 'digest')} of failed episodes of "
                f"{_n(digested, 'node')}, and {passes} of passed episodes of {_n(passers, 'node')}."
            ]
            for task_id in task_ids:
                results, every, some = self.conn.execute(
                    "SELECT count(*), count(*) FILTER (WHERE passCount = episodeCount), "
                    "count(*) FILTER (WHERE passCount > 0 AND passCount < episodeCount) "
                    "FROM Counts WHERE taskID = ? AND nodeID NOT IN (SELECT value FROM json_each(?));",
                    (task_id, lineage),
                ).fetchone()
                (digest_nodes,) = self.conn.execute(
                    "SELECT count(*) FROM FailedEpisodeDigests WHERE taskID = ? AND nodeID != ?;", (task_id, node_id)
                ).fetchone()
                (aiming_nodes,) = self.conn.execute(
                    "SELECT count(DISTINCT nodeID) FROM Changes, json_each(targetTasks) "
                    "WHERE json_each.value = ? AND nodeID NOT IN (SELECT value FROM json_each(?));",
                    (task_id, lineage),
                ).fetchone()
                passed_nodes, own_passed = self.conn.execute(
                    "SELECT count(DISTINCT nodeID) FILTER (WHERE nodeID != ?1), count(*) FILTER (WHERE nodeID = ?1) "
                    "FROM PassedEpisodeDigests WHERE taskID = ?2;",
                    (node_id, task_id),
                ).fetchone()
                if any((results, digest_nodes, passed_nodes, aiming_nodes)):
                    line = (
                        f"- Focus task {task_id}: {_n(results, 'node')} outside the lineage tested it ({every} "
                        f"passed every episode, {some} some episodes, {results - every - some} none); "
                        f"{_n(digest_nodes, 'other node')} with a digest of a failed episode of it, and {passed_nodes} "
                        f"with a digest of a passed episode; {_n(aiming_nodes, 'node')} outside the lineage aimed a "
                        "change at it."
                    )
                else:
                    line = (
                        f"- Focus task {task_id}: no node outside the lineage has its own result on it or a change "
                        "aimed at it, and no other node has a digest of it."
                    )
                if own_passed:
                    # The one digest of B's runs on a focus task that the proposer was not given.
                    line += (
                        f" The parent's own passed episodes of it: {_n(own_passed, 'digest')} in the database, "
                        "which you have not read."
                    )
                lines.append(line)
            own = self.conn.execute("SELECT taskID, passCount = episodeCount FROM Counts WHERE nodeID = ?;", (node_id,))
            passed = [every_run for task_id, every_run in own.fetchall() if task_id not in task_ids]
            own_digests = self.conn.execute(
                "SELECT taskID FROM FailedEpisodeDigests WHERE nodeID = ?;", (node_id,)
            ).fetchall()
        other_digests = sum(task_id not in task_ids for (task_id,) in own_digests)
        lines.append(
            f"- The parent (node {node_id}): its own results on {_n(len(passed), 'other task')} ({sum(passed)} passed "
            f"every episode), and its digests of failed episodes of {_n(other_digests, 'other task')}."
        )
        lines.append(
            "The lineage is the parent and the nodes above it: the lineage blocks show you their results on the focus "
            "tasks and their changes, so the counts of results and changes leave them out; the digest counts include "
            "the digests of the nodes above it, which you do not have. All of it is as of when this block was written: "
            "other draws can add nodes, changes, results and digests while you work."
        )
        return "\n".join(lines)

    async def surface_history(self, surfaces: Sequence[str], last_nodes: int) -> str:
        """How the tree has changed the harness, for the proposer's "Surface history" block: for each of ``surfaces``,
        the item changes the whole tree made to it, then those the ``last_nodes`` nodes placed last made; each with
        the node that made the last of them and how many nodes were placed after it, when there is one.

        Plain facts, one line each, like ``overview``; the seed made no change and is not counted.
        """
        return await asyncio.to_thread(self._surface_history, tuple(surfaces), last_nodes)

    def _surface_history(self, surfaces: tuple[str, ...], last_nodes: int) -> str:
        with self.lock:
            (total,) = self.conn.execute("SELECT count(*) FROM Nodes WHERE derivedFromNodeID IS NOT NULL;").fetchone()
            if not total:
                return "The tree holds only the seed, which changed nothing: no other node has been placed yet."
            recent = [
                node_id
                for (node_id,) in self.conn.execute(
                    "SELECT nodeID FROM Nodes WHERE derivedFromNodeID IS NOT NULL ORDER BY placed DESC, nodeID DESC "
                    "LIMIT ?;",
                    (last_nodes,),
                )
            ]
            lines = [f"The tree has {_n(total, 'node')} besides the seed. By surface:"]
            lines += self._surface_lines(surfaces)
            lines.append(f"The last {_n(len(recent), 'node')} placed, by surface:")
            among_recent = "WHERE nodeID IN (SELECT value FROM json_each(?))"
            lines += self._surface_lines(surfaces, among_recent, json.dumps(recent))
        lines.append(
            "All of it is as of when this block was written: other draws can place nodes while you work. A node still "
            "being written or tested is not in it."
        )
        return "\n".join(lines)

    def _surface_lines(self, surfaces: tuple[str, ...], where: str = "", *params: object) -> list[str]:
        """One line per surface: its item changes among the rows of Changes that ``where`` keeps and, when there are
        any, the node placed last of those that made them, with how many nodes were placed after it.  Called with
        ``self.lock`` held."""
        counted = {
            surface: (items, last)
            for surface, items, last in self.conn.execute(
                f"SELECT surface, count(*), max(placed) FROM Changes JOIN Nodes USING (nodeID) {where} "
                "GROUP BY surface;",
                params,
            )
        }
        lines = []
        for surface in surfaces:
            items, last = counted.get(surface, (0, None))
            line = f"- {surface}: {_n(items, 'item change')}"
            if items:
                (last_id,) = self.conn.execute(
                    "SELECT nodeID FROM Nodes WHERE placed = ? ORDER BY nodeID DESC LIMIT 1;", (last,)
                ).fetchone()
                (since,) = self.conn.execute("SELECT count(*) FROM Nodes WHERE placed > ?;", (last,)).fetchone()
                line += f"; last changed by node {last_id}, with {_n(since, 'node')} placed after it"
            lines.append(line)
        return lines

    def close(self) -> None:
        """Close the connection."""
        self.conn.close()


def _n(count: int, noun: str) -> str:
    """``count`` and ``noun``, plural unless the count is 1: "1 node", "0 nodes"."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _node_rows(run_dir: Path) -> tuple[list[tuple], list[tuple], list[tuple]]:
    """The rows of Nodes, Changes and Counts, read from ``tree_state.yaml`` and each node's ``record.json``.

    The hypothesis and explanation come from the node's commit.  The changes come from its record: a node whose
    record is missing or unreadable gets no Changes rows, and a warning.  Counts keep only what a node measured
    itself (every task, for the seed); a task whose runs gave no result is left out.
    """
    # libyaml's safe loader when installed: the file grows with every node, and is read after each placement.
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    tree = yaml.load((run_dir / "tree_state.yaml").read_text(encoding="utf-8"), Loader=loader)["tree"]
    nodes, changes, counts = [], [], []
    for node in tree["nodes"]:
        node_id = node["node_id"]
        seed = node_id == tree["seed_id"]
        commit = node["commit"]
        nodes.append(
            (
                node_id,
                None if seed else node["derived_from_id"],
                f"dead: {_DEAD_REASONS.get(node['dead_reason'], node['dead_reason'])}" if node["dead"] else "live",
                commit.get("hypothesis") or None,
                commit.get("explanation") or None,
                int(node["placed"]),
            )
        )
        if not seed:
            record_path = run_dir / "candidates" / node_id / "proposer" / "record.json"
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("proposer database: no changes for node %s: %s: %s", node_id, type(exc).__name__, exc)
                record = {}
            for name, operation, surface, targets in _changed_items(record):
                changes.append((node_id, name, operation, surface, json.dumps(targets)))
        # A count that triage kept is backed by an earlier node's episodes, which lie outside this node's folder.
        mark = f"/candidates/{node_id}/episodes/"
        paths = [Path(path).as_posix() for path in node["eval_ref_paths"]]
        own = {path.split(mark, 1)[1].rsplit("/", 2)[0] for path in paths if mark in path}
        if not seed and not own:
            logger.warning(
                "proposer database: node %s ran no task of its own: none of its %d run paths is under %s",
                node_id,
                len(node["eval_ref_paths"]),
                mark,
            )
        for item in commit["results"]:
            if item["episodes"] and (seed or item["task_id"] in own):
                counts.append((item["task_id"], node_id, item["passes"], item["episodes"]))
    return nodes, changes, counts


def _changed_items(record: dict) -> list[tuple[str, str, str, list[str]]]:
    """``(name, operation, surface, target task ids)`` for each item a node's change touched, in first-touched order.

    The agent proposer's record lists every edit call (``edits``); one item may be edited several times, so its
    operation is the net one: ``add`` for an item it made, ``remove`` for one it removed, else ``modify`` (removing
    one file of a skill modifies the skill).  An item added and then removed is left out.
    """
    edits = record.get("edits")
    items: dict[tuple[str, str], dict] = {}
    for edit in edits if isinstance(edits, list) else ():
        if not isinstance(edit, dict) or not edit.get("name") or not edit.get("surface"):
            continue
        operation = str(edit.get("operation") or "modify")
        if operation == "remove" and edit.get("path"):
            operation = "modify"
        item = items.setdefault((edit["surface"], edit["name"]), {"first": operation, "last": operation, "targets": []})
        item["last"] = operation
        for task_id in edit.get("target_task_ids") or ():
            if task_id not in item["targets"]:
                item["targets"].append(task_id)
    rows = []
    for (surface, name), item in items.items():
        if item["first"] == "add":
            if item["last"] == "remove":
                continue
            operation = "add"
        else:
            operation = "remove" if item["last"] == "remove" else "modify"
        rows.append((name, operation, surface, item["targets"]))
    return rows
