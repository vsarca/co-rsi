# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The digester swarm (``digester_core/digesters.py``) and a proposer's use of it.

No model: scripted chats stand in for the calls.  The runs are small folders under ``tmp_path``,
read by the real raw reader and cleaned by the real cleaner.
"""

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import openjiuwen.rsi.harness_rsi.model_call as harness_model_call  # not via the package's lazy names
import pytest
import yaml

from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import (  # noqa: PLC2701
    CleanedRun,
    SkillTool,
    Step,
    Wrapper,
    _harness_use,
    _outcome,
    render_run,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.database import TaskDatabase
from library.algorithms.wallace.operators._shared.wallace.digester_core.digesters import (  # noqa: PLC2701
    DigesterSwarm,
    _clean_task,
    _passing_task_ids,
    _without_harness,
    check_digest_summary,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.raw_evidence import (
    RawEpisode,
    RawEvidence,
    RawTask,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.system_prompt import (
    DIGEST_SUMMARY_PROMPT,
    DIGESTER_PROMPT,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import AgentProposerConfig
from tests.unit_tests.library.algorithms.wallace._wallace_proposer_helpers import (
    TASKS_BY_ID,
    _assignment,
    _plugin_package,
    _refs,
    _reply,
    _ScriptedChat,
    _ScriptedProposer,
)


def _run(root: Path, task_id: str, run: str, *, passed: bool) -> str:
    """One run folder of ``task_id``: its eval_ref.yaml and one task folder. Returns the eval_ref path."""
    task_dir = root / task_id / run / "cases" / "c001_x"
    task_dir.mkdir(parents=True)
    result = {
        "case_id": task_id,
        "score": 1.0 if passed else 0.0,
        "evaluation": {"passed": passed, "reason": "matches" if passed else "does not match"},
        "result": {"result_type": "answer", "output": f"{task_id} answer from {run}"},
    }
    (task_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    eval_ref = root / task_id / run / "eval_ref.yaml"
    eval_ref.write_text(
        yaml.safe_dump({"cases": [{"case_id": task_id, "score": 1.0 if passed else 0.0}]}), encoding="utf-8"
    )
    return str(eval_ref)


def _draw(own: list[str], *focus: str) -> Draw:
    return Draw(
        draw=1,
        node_id="B",
        harness_refs_path="",
        focus_task_ids=focus,
        priority=1.0,
        own_eval_ref_paths=tuple(own),
    )


_NO_CUTS = '{"cuts": [], "actions": {}}'


class _Chat:
    """Replies with no cuts; fails once for each task in ``failing``, the task named on the record's first line."""

    def __init__(self, failing: tuple[str, ...] = (), replies: tuple[str, ...] = ()) -> None:
        self.failing = set(failing)
        #: Replies given first, in order, before the default one.
        self.replies = list(replies)
        self.messages: list[list[dict[str, str]]] = []

    async def __call__(self, messages):
        self.messages.append(messages)
        task_id = messages[1]["content"].split("\n", 1)[0].removeprefix("# Episode ")
        if task_id in self.failing:
            self.failing.discard(task_id)
            raise RuntimeError("boom")
        return self.replies.pop(0) if self.replies else _NO_CUTS


def _is_digest_of(digest: str, task_id: str) -> bool:
    """Whether ``digest`` is the code-built digest of a run of ``task_id``."""
    return digest.startswith(f"⟦Episode outcome⟧\n# Episode {task_id}\n")


def test_each_focus_task_is_digested_once_from_its_first_failed_episode(tmp_path):
    own = [
        _run(tmp_path, "a", "r001", passed=True),
        _run(tmp_path, "a", "r002", passed=False),
        _run(tmp_path, "a", "r003", passed=False),
        _run(tmp_path, "b", "r001", passed=False),
        _run(tmp_path, "c", "r001", passed=False),
    ]
    chat = _Chat()
    swarm = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests")

    async def two_draws():
        return await swarm.run(_draw(own, "a", "b")), await swarm.run(_draw(own, "a", "c"))

    first, second = asyncio.run(two_draws())

    assert sorted(first) == ["a", "b"] and sorted(second) == ["a", "c"]
    assert all(_is_digest_of(digest, task_id) for draw in (first, second) for task_id, digest in draw.items())
    assert second["a"] == first["a"], "A later draw reuses a's digest"
    assert len(chat.messages) == 4, "One call per failed digest of a node and task, and one for a's passed run"
    # The calls run at the same time, in any order: find the one of a's failed run by its text.
    call_of_a = next(messages for messages in chat.messages if "a answer from r002" in messages[1]["content"])
    system, user = call_of_a
    assert system == {"role": "system", "content": DIGESTER_PROMPT}
    assert user["content"].count("# Episode a") == 1, "One run of the task, cleaned by the cleaner"
    assert "a answer from r002" in user["content"], "The first failed run, not the first run"
    assert "a answer from r002" in first["a"], "Code copied the run into the digest"
    logged = tmp_path / "digests" / "B" / "a"
    assert json.loads((logged / "prompt.json").read_text(encoding="utf-8"))["messages"] == call_of_a
    assert (logged / "reply.txt").read_text(encoding="utf-8") == _NO_CUTS + "\n"
    assert (logged / "digest.txt").read_text(encoding="utf-8") == first["a"] + "\n"


def test_a_focus_task_with_no_failed_episode_gives_the_proposer_no_digest(tmp_path):
    own = [_run(tmp_path, "a", "r001", passed=False), _run(tmp_path, "d", "r001", passed=True)]
    chat = _Chat()
    swarm = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests")

    digests = asyncio.run(swarm.run(_draw(own, "a", "d")))
    assert list(digests) == ["a"] and _is_digest_of(digests["a"], "a")
    assert len(chat.messages) == 2, "a's failed run, and d's passed run for the research database"


def test_every_passed_episode_of_a_focus_task_is_digested_for_the_research_database_only(tmp_path):
    """Task a at 2 passes of 4: the proposer still gets one digest, of its first failed run; the database also
    gets one row per passed run, next to that failed run's row."""
    own = [
        _run(tmp_path, "a", "r001", passed=False),
        _run(tmp_path, "a", "r002", passed=True),
        _run(tmp_path, "a", "r003", passed=False),
        _run(tmp_path, "a", "r004", passed=True),
        _run(tmp_path, "b", "r001", passed=True),  # not a focus task of this draw
    ]
    chat = _Chat()
    database = TaskDatabase(tmp_path / "db")
    swarm = DigesterSwarm(chat=chat, db_conn=database, log_dir=tmp_path / "digests")

    async def two_draws():
        return await swarm.run(_draw(own, "a")), await swarm.run(_draw(own, "a"))

    first, second = asyncio.run(two_draws())

    assert list(first) == ["a"] and "a answer from r001" in first["a"], "The proposer's package: the failed run"
    assert second == first and len(chat.messages) == 3, "One call per run, and a later draw makes none"
    failed = database.conn.execute("SELECT taskID, nodeID, digest FROM FailedEpisodeDigests;").fetchall()
    assert failed == [("a", "B", first["a"])]
    passed = database.conn.execute(
        "SELECT taskID, nodeID, episodeID, digest FROM PassedEpisodeDigests ORDER BY episodeID;"
    )
    rows = passed.fetchall()
    assert [row[:3] for row in rows] == [("a", "B", "r002"), ("a", "B", "r004")], "Every passed run, by its run"
    assert ["a answer from r002" in rows[0][3], "a answer from r004" in rows[1][3]] == [True, True]
    assert all("Outcome: resolved" in row[3] for row in rows) and "Outcome: resolved" not in first["a"]
    assert asyncio.run(database.passed_episodes("B")) == {"a": ["r002", "r004"]}
    logged = tmp_path / "digests" / "B" / "a"
    assert (logged / "digest.txt").read_text(encoding="utf-8") == first["a"] + "\n", "The failed run's files stay"
    assert (logged / "passed_r004" / "digest.txt").read_text(encoding="utf-8") == rows[1][3] + "\n"


def test_a_digest_gives_its_tasks_reference_answer_from_the_swarms_references(tmp_path):
    """Failed and passed runs alike: the answer goes to the proposer's package and to the database."""
    own = [_run(tmp_path, "a", "r001", passed=False), _run(tmp_path, "a", "r002", passed=True)]
    own.append(_run(tmp_path, "b", "r001", passed=False))
    database = TaskDatabase(tmp_path / "db")
    swarm = DigesterSwarm(chat=_Chat(), db_conn=database, log_dir=tmp_path / "digests", references={"a": "1234"})

    digests = asyncio.run(swarm.run(_draw(own, "a", "b")))

    assert "Reference answer: 1234" in digests["a"] and "Reference answer" not in digests["b"]
    passed = database.conn.execute("SELECT digest FROM PassedEpisodeDigests WHERE taskID = 'a';").fetchone()[0]
    assert "Outcome: resolved (score 1; matches)\nReference answer: 1234" in passed


def test_at_most_two_passed_episodes_of_a_task_are_digested(tmp_path):
    """A candidate can pass the task it was aimed at in every run: the first two passed runs are enough."""
    own = [_run(tmp_path, "a", run, passed=True) for run in ("r001", "r002", "r003", "r004")]
    chat = _Chat()
    database = TaskDatabase(tmp_path / "db")
    swarm = DigesterSwarm(chat=chat, db_conn=database, log_dir=tmp_path / "digests")

    assert asyncio.run(swarm.run(_draw(own, "a"))) == {}, "No failed run: nothing for a proposer's package"
    assert asyncio.run(database.passed_episodes("B")) == {"a": ["r001", "r002"]} and len(chat.messages) == 2


def test_a_measured_candidate_is_digested_for_the_database_and_reused_when_it_is_drawn(tmp_path):
    """The end of a draw: the candidate's own runs go to the database under its own id, whether it will live or
    die.  When it is drawn later, the same rows serve, with no new call."""
    own = [
        _run(tmp_path, "a", "r001", passed=False),
        _run(tmp_path, "a", "r002", passed=True),
        _run(tmp_path, "b", "r001", passed=False),  # triaged, not one of the tasks its change aimed at
    ]
    chat = _Chat()
    database = TaskDatabase(tmp_path / "db")
    swarm = DigesterSwarm(chat=chat, db_conn=database, log_dir=tmp_path / "digests")
    proposer = _ScriptedProposer(config=AgentProposerConfig(), tasks_by_id=TASKS_BY_ID, chat=chat, digesters=swarm)
    candidate = replace(_draw(own, "a"), node_id="c0007")

    assert asyncio.run(proposer.digest_candidate(candidate)) is None, "Nothing comes back to the draw"

    assert database.conn.execute("SELECT taskID, nodeID FROM FailedEpisodeDigests;").fetchall() == [("a", "c0007")]
    assert asyncio.run(database.passed_episodes("c0007")) == {"a": ["r002"]}
    assert len(chat.messages) == 2
    drawn_later = asyncio.run(swarm.run(candidate))
    assert list(drawn_later) == ["a"] and len(chat.messages) == 2, "Drawn as a parent: its digests are there"


def test_a_candidate_whose_digests_cannot_be_made_is_still_placed(tmp_path):
    class Broken:
        async def run(self, assignment):
            raise OSError("no eval_ref.yaml")

    config = AgentProposerConfig()
    proposer = _ScriptedProposer(config=config, tasks_by_id=TASKS_BY_ID, chat=_Chat(), digesters=Broken())
    asyncio.run(proposer.digest_candidate(replace(_draw([], "a"), node_id="c0007")))  # logs a warning, never raises
    without = _ScriptedProposer(config=AgentProposerConfig(), tasks_by_id=TASKS_BY_ID, chat=_Chat())
    asyncio.run(without.digest_candidate(replace(_draw([], "a"), node_id="c0007")))


def test_a_restarted_run_makes_no_passed_digest_again(tmp_path):
    own = [_run(tmp_path, "a", "r001", passed=False), _run(tmp_path, "a", "r002", passed=True)]
    first, second = _Chat(), _Chat()
    for chat in (first, second):  # a new swarm and database each time, as after a restart
        swarm = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests")
        asyncio.run(swarm.run(_draw(own, "a")))

    assert len(first.messages) == 2 and second.messages == []
    assert TaskDatabase(tmp_path / "db").conn.execute("SELECT count(*) FROM PassedEpisodeDigests;").fetchone() == (1,)


def test_a_failed_passed_episode_digester_costs_the_draw_nothing(tmp_path):
    """The proposer's digest of the failed run comes back even when the passed run's digester call fails."""
    own = [_run(tmp_path, "a", "r001", passed=False), _run(tmp_path, "a", "r002", passed=True)]

    class FailsOnThePassedEpisode(_Chat):
        async def __call__(self, messages):
            if "a answer from r002" in messages[1]["content"]:
                raise RuntimeError("boom")
            return await super().__call__(messages)

    database = TaskDatabase(tmp_path / "db")
    swarm = DigesterSwarm(chat=FailsOnThePassedEpisode(), db_conn=database, log_dir=tmp_path / "digests")

    digests = asyncio.run(swarm.run(_draw(own, "a")))

    assert list(digests) == ["a"] and "a answer from r001" in digests["a"]
    assert asyncio.run(database.passed_episodes("B")) == {}


def test_a_failed_digester_call_leaves_its_task_out_and_a_later_draw_tries_again(tmp_path):
    own = [_run(tmp_path, "a", "r001", passed=False), _run(tmp_path, "b", "r001", passed=False)]
    chat = _Chat(failing=("b",))
    swarm = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests")

    async def two_draws():
        return await swarm.run(_draw(own, "a", "b")), await swarm.run(_draw(own, "a", "b"))

    first, second = asyncio.run(two_draws())

    assert list(first) == ["a"]
    assert sorted(second) == ["a", "b"] and second["a"] == first["a"] and _is_digest_of(second["b"], "b")
    assert len(chat.messages) == 3


class _LockedDatabase(TaskDatabase):
    """A database whose every save fails."""

    async def put(self, node_id: str, task_id: str, digest: str, *, digest_summary: str) -> None:
        raise RuntimeError("database is locked")


def test_a_digest_that_could_not_be_saved_is_still_used_and_not_paid_for_twice(tmp_path):
    own = [_run(tmp_path, "a", "r001", passed=False)]
    chat = _Chat()
    swarm = DigesterSwarm(chat=chat, db_conn=_LockedDatabase(tmp_path / "db"), log_dir=tmp_path / "digests")

    async def two_draws():
        return await swarm.run(_draw(own, "a")), await swarm.run(_draw(own, "a"))

    first, second = asyncio.run(two_draws())
    assert _is_digest_of(first["a"], "a") and second == first
    assert len(chat.messages) == 1


def test_a_restarted_run_reuses_the_saved_digest(tmp_path):
    own = [_run(tmp_path, "a", "r001", passed=False)]
    first, second = _Chat(), _Chat()
    made = []
    for chat in (first, second):  # a new swarm and database each time, as after a restart
        swarm = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests")
        made.append(asyncio.run(swarm.run(_draw(own, "a")))["a"])

    assert made[0] == made[1] and _is_digest_of(made[0], "a")
    assert len(first.messages) == 1 and second.messages == []
    saved = TaskDatabase(tmp_path / "db").conn.execute("SELECT * FROM FailedEpisodeDigests;").fetchall()
    assert saved == [("a", "B", made[0], made[0])], (
        "One row: the task, the node, the digest and its summary, here the digest itself: it fits"
    )


_SUMMARY = "⟦Task⟧ answer a.\n⟦Judge⟧ not resolved."
#: What code puts before a model's summary of these episodes: they have only a command log, so a part of the
#: episode (its tool list, any skill_tool call) is not recorded.
_FACTS = (
    "⟦Harness use⟧ Tools given: not recorded\n"
    "⟦Harness use⟧ Tool calls: none in the recorded part; the record holds only part of the episode\n"
)


def test_a_digest_over_the_limit_gets_a_summary_from_one_more_call_and_the_proposer_keeps_the_digest(tmp_path):
    own = [_run(tmp_path, "a", "r001", passed=False)]
    chat = _Chat(replies=(_NO_CUTS, _SUMMARY))
    limit = 2 * len(_FACTS) + len(_SUMMARY)  # code's lines may take at most half of it
    swarm = DigesterSwarm(
        chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests", summary_chars=limit
    )

    digest = asyncio.run(swarm.run(_draw(own, "a")))["a"]

    assert _is_digest_of(digest, "a") and len(digest) > len(_SUMMARY), "The proposer gets the whole digest"
    assert len(chat.messages) == 2, "The digester's call, then the summary's"
    system, user = chat.messages[1]
    assert system == {"role": "system", "content": DIGEST_SUMMARY_PROMPT}
    assert user["content"].startswith(digest) and f"at most {limit - len(_FACTS):,} characters" in user["content"], (
        "The model gets the room the code's lines leave"
    )
    outcome = "\nEnded: with a final message\nTools given: not recorded\nTool calls: none in the recorded part"
    assert outcome in digest, "The digest's run outcome holds them"
    saved = swarm.db_conn.conn.execute("SELECT digest, digest_summary FROM FailedEpisodeDigests;").fetchall()
    assert saved == [(digest, _FACTS + _SUMMARY)], "Code puts them before the model's summary"
    assert asyncio.run(swarm.db_conn.get("B", "a")) == digest, "get returns the digest, for a restarted run"
    logged = tmp_path / "digests" / "B" / "a"
    summary_prompt = json.loads((logged / "digest_summary_prompt.json").read_text(encoding="utf-8"))
    assert summary_prompt["messages"] == chat.messages[1]
    assert (logged / "digest_summary_reply.txt").read_text(encoding="utf-8") == _SUMMARY + "\n"
    assert (logged / "digest_summary.txt").read_text(encoding="utf-8") == _FACTS + _SUMMARY + "\n"


def test_code_lines_that_would_take_over_half_the_limit_are_left_out_and_the_summary_stays_within_it(tmp_path):
    """A small limit (simulate_digest.py --summary-chars) never gets a negative room: the digest still holds them."""
    swarm = DigesterSwarm(chat=_Chat(replies=("z" * 70,)), db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path)

    swarm.summary_chars = 100
    summary = asyncio.run(swarm._summarize("d" * 500, tmp_path, "B/a", harness_use=("Tool calls: " + "x" * 60,)))

    assert summary == "z" * 70, "The lines are left out, and the model got the whole limit"


def test_a_summary_is_checked_for_copies_and_step_ids_its_digest_lacks():
    digest = (
        "⟦Agent's action · S004 · bash: ran the tests⟧\npytest\n"
        '⟦System log · S004 · exit 1⟧\nIndexError: list index out of range\nSELECT "users"."id" FROM "users"\n'
        "⟦System log · S005–S007 · exit 1 · ×2⟧\nIndexError: list index out of range\n"
    )
    summary = (
        "⟦Task⟧ fix it.\n⟦Agent⟧ ran the tests (S004); twice more (S005-S007)\n"
        '⟦System log⟧ "IndexError: list index out of range" (S004), `SELECT "users"."id" FROM "users"`, '
        '"ValueError: made up" (S009), "IndexError: ... range"\n'
        "⟦Judge⟧ “not resolved”"
    )

    missing, unknown = check_digest_summary(summary, digest)

    assert missing == ["ValueError: made up", "not resolved"], "A copy in backticks may hold quotes; '...' joins pieces"
    assert unknown == ["S009"], "A folded range's end, after its en dash, is one of the digest's steps"


def test_a_copy_in_double_quotes_may_hold_backticks():
    line = "IndexError: only integers, slices (`:`), ellipsis (`...`) and integer arrays are valid indices"

    assert check_digest_summary(f'⟦System log⟧ raised "{line}"', f"⟦System log · S001 · exit 1⟧\n{line}") == ([], [])


def test_a_summary_still_over_the_limit_is_cut_and_a_failed_summary_saves_the_digest_cut_to_fit(tmp_path):
    own = [_run(tmp_path, "a", "r001", passed=False)]
    chat = _Chat(replies=(_NO_CUTS, "x" * 200, "y" * 200))
    limit = 2 * len(_FACTS) + 60
    room = limit - len(_FACTS)
    swarm = DigesterSwarm(
        chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests", summary_chars=limit
    )

    asyncio.run(swarm.run(_draw(own, "a")))

    assert len(chat.messages) == 3, "A summary over the limit gets one more call, and no third"
    assert chat.messages[2][-1]["content"].startswith(f"That summary has 200 characters; the limit is {room}.")
    (summary,) = swarm.db_conn.conn.execute("SELECT digest_summary FROM FailedEpisodeDigests;").fetchone()
    written = summary.removeprefix(_FACTS)
    assert len(written) <= room and written.startswith("y") and "characters cut" in written, (
        "The second summary, cut to fit after the code's lines"
    )

    async def no_summary(messages):
        if messages[0]["content"] == DIGEST_SUMMARY_PROMPT:
            raise RuntimeError("model down")
        return _NO_CUTS

    swarm = DigesterSwarm(
        chat=no_summary, db_conn=TaskDatabase(tmp_path / "down"), log_dir=tmp_path / "down", summary_chars=60
    )
    digest = asyncio.run(swarm.run(_draw(own, "a")))["a"]

    assert _is_digest_of(digest, "a"), "A failed summary costs the proposer nothing"
    (saved, summary) = swarm.db_conn.conn.execute("SELECT digest, digest_summary FROM FailedEpisodeDigests;").fetchone()
    assert saved == digest and len(summary) <= 60 and summary.startswith("⟦Episode outcome⟧"), "The digest, cut to fit"
    assert not list((tmp_path / "down" / "B" / "a").glob("digest_summary_reply*.txt"))


def test_a_run_stopped_during_the_summary_call_keeps_the_digest_it_paid_for(tmp_path):
    own = [_run(tmp_path, "a", "r001", passed=False)]

    async def stopped(messages):
        if messages[0]["content"] == DIGEST_SUMMARY_PROMPT:
            raise asyncio.CancelledError  # what Ctrl-C does to a call in flight
        return _NO_CUTS

    swarm = DigesterSwarm(
        chat=stopped, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests", summary_chars=60
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(swarm.run(_draw(own, "a")))
    chat = _Chat()
    restarted = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests")
    digest = asyncio.run(restarted.run(_draw(own, "a")))["a"]

    assert _is_digest_of(digest, "a") and chat.messages == [], "The restarted run reads the digest: no call"
    (summary,) = restarted.db_conn.conn.execute("SELECT digest_summary FROM FailedEpisodeDigests;").fetchone()
    assert len(summary) <= 60 and summary.startswith("⟦Episode outcome⟧"), "Its summary stays the digest cut to fit"


def test_an_unreadable_reply_gets_one_more_call_and_then_the_digest_cuts_nothing(tmp_path):
    own = [_run(tmp_path, "a", "r001", passed=False), _run(tmp_path, "b", "r001", passed=False)]
    swarm = DigesterSwarm(chat=_Chat(), db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests")
    expected = asyncio.run(swarm.run(_draw(own, "a", "b")))  # readable replies with no cuts
    for task_id, replies, calls in (("a", ("a digest, not JSON", _NO_CUTS), 2), ("b", ("no", "still no"), 2)):
        chat = _Chat(replies=replies)
        swarm = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / task_id), log_dir=tmp_path / task_id)

        assert asyncio.run(swarm.run(_draw(own, task_id))) == {task_id: expected[task_id]}
        assert len(chat.messages) == calls
        logged = sorted(path.name for path in (tmp_path / task_id / "B" / task_id).glob("reply*.txt"))
        assert logged == ["reply.txt", "reply_2.txt"], "Every reply is kept"


class _Digests:
    """A stand-in swarm: the same digests for every draw, or an error."""

    def __init__(self, digests: dict[str, str] | None = None, error: Exception | None = None) -> None:
        self.digests = digests or {}
        self.error = error

    async def run(self, assignment):
        if self.error is not None:
            raise self.error
        return dict(self.digests)


def _propose_with(tmp_path: Path, digesters: _Digests) -> tuple[str, dict]:
    """One draw of the seed with ``digesters``: its status and its record."""
    chat = _ScriptedChat(_reply({"surface": "prompt_section", "operation": "modify", "name": "lesson", "text": "New."}))
    proposer = _ScriptedProposer(config=AgentProposerConfig(), tasks_by_id=TASKS_BY_ID, chat=chat, digesters=digesters)
    refs = _refs(tmp_path, _plugin_package(tmp_path / "seed"))
    output_dir = tmp_path / "candidates" / "c0001"
    proposal = asyncio.run(proposer.propose(_assignment(refs), output_dir=output_dir))
    record = json.loads((output_dir / "proposer" / "record.json").read_text(encoding="utf-8"))
    return proposal.status, record


def test_the_record_lists_the_focus_tasks_the_swarm_digested_and_those_it_missed(tmp_path):
    status, record = _propose_with(tmp_path, _Digests({"task1": "SWARM-DIGEST-OF-TASK1"}))

    assert status == "success"
    assert record["digests"] == {"task_ids": ["task1"], "missing_task_ids": ["task2", "task3"]}


def test_a_failing_swarm_costs_the_digests_not_the_candidate(tmp_path):
    status, record = _propose_with(tmp_path, _Digests(error=OSError("a run folder is gone")))

    assert status == "success"
    assert record["digests"] == {"status": "failed", "error": "a run folder is gone"}


# -- what the digester reads: the run without its copies of the harness ------------------------------------------

_SKILL_FILE = (
    "---\nname: repo_test_commands\ndescription: 'How to run tests.'\n---\n\n# Running tests\nUse tests/runtests.py."
)
_PINNED_SKILL = (
    "<system-reminder>\nThe following content does not represent the user's intent.\n\n"
    f"# Active Skill: repo_test_commands\n\nThis skill was already loaded successfully.\n\n{_SKILL_FILE}\n"
    "</system-reminder>\n"
)


def _record(*steps: Step) -> CleanedRun:
    return CleanedRun(
        outcome=_outcome({}, "task1"),
        source="solver_trajectory",
        system_prompt="You are the solver.\n\n# Skills\n- repo_test_commands: How to run tests.",
        steps=steps,
        test_log=None,
        test_log_source="",
        patch="",
        notes=(),
    )


def test_the_digester_reads_no_copy_of_the_harness_only_marks_and_notes_of_what_was_left_out():
    run = _record(
        Step(step_id="S001", role="user", text=_PINNED_SKILL),
        Step(step_id="S002", role="user", text="Fix the bug in deletion.py."),
        Step(step_id="S003", role="assistant", calls=("skill_tool",)),
        Step(
            step_id="S004",
            role="tool",
            tool="skill_tool",
            command='{"skill_name": "repo_test_commands"}',
            text=_SKILL_FILE,
            status="ok",
        ),
        Step(
            step_id="S005",
            role="tool",
            tool="read_file",
            command='{"skill_name": "deletion.py"}',
            text="Error: no such skill",
            status="error",
        ),
    )
    run = replace(run, system_prompt="You are the solver.\n\nAlways run the tests.\n\n# Skills\n- repo_test_commands")

    text = render_run(_without_harness(run, {"testing": "Always run the tests.\n", "unused": "Not in the prompt."}))

    assert "## The agent's system prompt\nYou are the solver.\n\n⟪the prompt section " in text, "The rest stays"
    assert '"testing" is left out (21 chars)⟫\n\n# Skills' in text
    assert "Always run the tests." not in text and '"unused"' not in text, "Only the section in the prompt is cut"
    assert "Active Skill" not in text and "Use tests/runtests.py." not in text, "No copy of the skill file is left"
    assert "[S001]" not in text and "[S002] user\nFix the bug in deletion.py." in text, "S002 is the first user step"
    assert '$ {"skill_name": "repo_test_commands"}' in text, "The agent's call to the skill tool stays"
    assert '⟪the skill file "repo_test_commands" is left out (' in text, "Its returned file is a sized marker"
    assert "Error: no such skill" in text, "A failed call keeps its output"
    notes = [line for line in text.splitlines() if line.startswith("Note: ")]
    assert not any("system prompt" in note for note in notes), "The system prompt is shown, so no note"
    pinned = 'Note: S001: the skill "repo_test_commands", pinned into every model call, is left out'
    assert any(note.startswith(pinned) for note in notes)
    assert "## The agent's system prompt" in render_run(run) and "Active Skill" in render_run(run), (
        "The cleaner's own record still holds everything"
    )


def test_a_digest_cuts_the_prompt_sections_of_the_harness_its_own_run_names(tmp_path):
    case = tmp_path / "r001" / "cases" / "c001_x"
    (case / "tr").mkdir(parents=True)
    system_prompt = "You are the solver.\n\n# Safety\n- Ask the user first.\n\nOld lesson.\n\n# Skills\n- existing"
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": "Solve task1."}]
    solver = {"steps": [{"kind": "llm", "detail": {"messages": messages, "response": {"content": "42"}}}]}
    (case / "tr" / "solver.jsonl").write_text(json.dumps(solver) + "\n", encoding="utf-8")
    result = {"case_id": "task1", "score": 0.0, "evaluation": {"passed": False}, "result": {"output": "42"}}
    (case / "result.json").write_text(json.dumps(result), encoding="utf-8")
    eval_ref = tmp_path / "r001" / "eval_ref.yaml"
    refs = _refs(tmp_path, _plugin_package(tmp_path / "harness"))  # its one prompt section is "Old lesson."
    eval_ref.write_text(yaml.safe_dump({"harness_refs_path": refs}), encoding="utf-8")

    run = _clean_task(RawTask("task1", (RawEpisode(str(eval_ref.parent), str(eval_ref)),)), Wrapper((), ()))

    assert run.system_prompt == system_prompt.replace(
        "Old lesson.", '⟪the prompt section "lesson" is left out (11 chars)⟫'
    ), "The evaluator's text, its safety rules included, stays; the harness's section is cut"
    assert run.harness_use[2:] == (
        "Skills given: existing",
        "Skill use: existing: not pinned, and never opened by the agent",
    ), "The run outcome names the harness's skills, used or not"
    eval_ref.write_text(yaml.safe_dump({"cases": []}), encoding="utf-8")
    no_harness = _clean_task(RawTask("task1", (RawEpisode(str(eval_ref.parent), str(eval_ref)),)), Wrapper((), ()))
    assert no_harness.system_prompt == system_prompt, "A run that names no harness has nothing cut"
    assert no_harness.harness_use == ("Tools given: not recorded", "Tool calls: none"), "Its skills are unknown"


def test_other_reminders_and_the_text_around_a_pinned_skill_stay_word_for_word():
    other = "<system-reminder>\nTodo: 2 open items.\n</system-reminder>\n"
    run = _record(
        Step(step_id="S001", role="user", text=_PINNED_SKILL + "Fix the bug in deletion.py."),
        Step(step_id="S002", role="user", text=other + "Continue."),
    )

    steps = {step.step_id: step.text for step in _without_harness(run).steps}

    assert steps == {"S001": "Fix the bug in deletion.py.", "S002": other + "Continue."}


# -- how many digester calls run at once -----------------------------------------------------------------------------


class _Counting:
    """Replies with no cuts after a short wait, counting the calls in flight; fails for the tasks in ``failing``."""

    def __init__(self, failing: tuple[str, ...] = ()) -> None:
        self.failing = set(failing)
        self.in_flight = 0
        self.peak = 0
        self.calls = 0

    async def __call__(self, messages):
        self.calls += 1
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(0.01)
            if messages[1]["content"].split("\n", 1)[0].removeprefix("# Episode ") in self.failing:
                raise RuntimeError("boom")
            return _NO_CUTS
        finally:
            self.in_flight -= 1


def test_no_more_digester_calls_run_at_once_than_the_cap_over_every_draw(tmp_path):
    own = [_run(tmp_path, task_id, "r001", passed=False) for task_id in "abcdef"]
    chat = _Counting()
    swarm = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests", max_calls=2)

    async def two_draws_at_once():
        return await asyncio.gather(swarm.run(_draw(own, "a", "b", "c")), swarm.run(_draw(own, "d", "e", "f")))

    first, second = asyncio.run(two_draws_at_once())

    assert sorted(first) == ["a", "b", "c"] and sorted(second) == ["d", "e", "f"]
    assert chat.peak == 2 and chat.calls == 6, "Six calls, never more than two at once, over both draws"


def test_a_failed_call_frees_its_slot_for_the_other_tasks(tmp_path):
    own = [_run(tmp_path, task_id, "r001", passed=False) for task_id in "abc"]
    chat = _Counting(failing=("b",))
    swarm = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests", max_calls=1)

    digests = asyncio.run(asyncio.wait_for(swarm.run(_draw(own, "a", "b", "c")), timeout=10))

    assert sorted(digests) == ["a", "c"] and chat.peak == 1


def test_the_cap_comes_from_the_agent_proposer_block_and_is_at_least_one(tmp_path):
    assert AgentProposerConfig().digester_concurrency == 8
    assert AgentProposerConfig.from_dict({"digester_concurrency": 3}).digester_concurrency == 3
    with pytest.raises(ValueError, match="digester_concurrency"):
        AgentProposerConfig.from_dict({"digester_concurrency": 0})
    with pytest.raises(ValueError, match="max_calls"):
        DigesterSwarm(chat=_Chat(), db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path, max_calls=0)


class _TimesOutOnce:
    """Task a's first attempt holds its slot until told to time out; every other call takes a moment."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.a_started = asyncio.Event()
        self.a_may_time_out = asyncio.Event()

    async def __call__(self, messages):
        task = messages[1]["content"]
        self.events.append(("start", task))
        if task == "a" and ("timeout", "a") not in self.events:
            self.a_started.set()
            await self.a_may_time_out.wait()
            self.events.append(("timeout", "a"))
            raise TimeoutError("read timed out")  # retryable: call_chat_model waits, then tries again
        await asyncio.sleep(0.05)
        self.events.append(("end", task))
        return _NO_CUTS


def test_a_call_waiting_to_retry_holds_no_slot(tmp_path, monkeypatch):
    monkeypatch.setattr(harness_model_call, "_retry_delay_seconds", lambda *args, **kwargs: 0.2)
    chat = _TimesOutOnce()
    swarm = DigesterSwarm(chat=chat, db_conn=TaskDatabase(tmp_path / "db"), log_dir=tmp_path / "digests", max_calls=1)

    def messages(task):
        return [{"role": "system", "content": ""}, {"role": "user", "content": task}]

    async def scenario():
        first = asyncio.create_task(swarm._replies(messages("a"), "a"))
        await chat.a_started.wait()  # a's first attempt holds the only slot
        second = asyncio.create_task(swarm._replies(messages("b"), "b"))
        await asyncio.sleep(0.01)  # b waits for that slot
        chat.a_may_time_out.set()  # a times out, then waits 0.2 s before its retry
        await asyncio.wait_for(asyncio.gather(first, second), timeout=10)

    asyncio.run(scenario())

    order = [("start", "a"), ("timeout", "a"), ("start", "b"), ("end", "b"), ("start", "a"), ("end", "a")]
    assert chat.events == order, "b runs while a waits to retry: the wait holds no slot"


def test_passing_task_ids_follow_the_judges_verdict_then_the_score(tmp_path):
    judged = {"evaluation_method": "llm_as_judge"}
    cases = [
        {"case_id": "full", "score": 1.0},
        {"case_id": "partial", "score": 0.5},
        {"case_id": "judged_pass", "score": 0.2, "metadata": {**judged, "evaluation_passed": True}},
        {"case_id": "judged_fail", "score": 1.0, "metadata": {**judged, "evaluation_passed": False}},
        {"case_id": "judge_silent", "score": 1, "metadata": judged},
        {"case_id": "failed", "score": 1.0, "status": "FAILED"},
        {"case_id": "infra", "score": 1.0, "metadata": {"infrastructure_skip": True}},
        {"case_id": "bool_score", "score": True},
        {"case_id": "text_score", "score": "n/a"},
    ]
    path = tmp_path / "eval_ref.yaml"
    path.write_text(yaml.safe_dump({"cases": cases}), encoding="utf-8")
    assert _passing_task_ids(path) == {"full", "judged_pass", "judge_silent"}
    assert _passing_task_ids(tmp_path / "missing.yaml") == set()


class _OwnEpisodes:
    """An episode source of another platform: episodes are ``(id, passed, answer)`` tuples, cleaned here."""

    def __init__(self, episodes):
        self.episodes = episodes
        self.cleaned = []

    async def read(self, assignment, *, task_ids=None):
        tasks = {
            task_id: RawTask(task_id=task_id, episodes=tuple(episodes))
            for task_id, episodes in self.episodes.items()
            if task_ids is None or task_id in task_ids
        }
        return RawEvidence(node_id=assignment.node_id, tasks=tasks)

    def passed(self, task_id, episode):
        return episode[1]

    def episode_id(self, episode):
        return episode[0]

    def clean(self, task, wrapper, log_rules=(), reference_answer=""):
        episode_id, _, answer = task.episodes[0]
        self.cleaned.append((task.task_id, episode_id))
        outcome = replace(_outcome({}, task.task_id), output=answer, reference_answer=reference_answer)
        return replace(_record(Step(step_id="S001", role="assistant", text=answer)), outcome=outcome)


def test_the_swarm_takes_its_episodes_from_the_source_it_is_given(tmp_path):
    """Reading, which episode passed, a passed episode's id and the cleaning all come from the source."""
    source = _OwnEpisodes(
        {
            "a": [("e1", True, "a first"), ("e2", False, "a second"), ("e3", False, "a third")],
            "b": [("e1", True, "b first")],
        }
    )
    database = TaskDatabase(tmp_path / "db")
    swarm = DigesterSwarm(chat=_Chat(), db_conn=database, log_dir=tmp_path / "digests", episodes=source)

    digests = asyncio.run(swarm.run(_draw([], "a", "b")))

    assert list(digests) == ["a"] and "a second" in digests["a"], "a's first failed episode; b never failed"
    assert sorted(source.cleaned) == [("a", "e1"), ("a", "e2"), ("b", "e1")]
    assert asyncio.run(database.passed_episodes("B")) == {"a": ["e1"], "b": ["e1"]}, "Passed digests by the source's id"


def test_a_platforms_own_skill_tool_counts_as_opening_a_skill_and_its_file_is_left_out():
    tool = SkillTool(name="read_skill", argument="skill")
    steps = (
        Step(step_id="S001", role="assistant", calls=("read_skill",)),
        Step(step_id="S002", role="tool", tool="read_skill", command='{"skill": "json"}', text="Use it.", status="ok"),
    )
    lines = _harness_use(steps, ("shell", "read_skill"), ("json", "other"), (), skill_tool=tool)

    assert "Skill use: json: opened by the agent at S002; other: not pinned, and never opened by the agent" in lines
    default = _harness_use(steps, None, ("json",), ())
    assert "Skill use: json: not pinned, and never opened by the agent" in default, "read_skill is not agent-core's"
    text = render_run(_without_harness(_record(*steps), skill_tool=tool))
    assert '⟪the skill file "json" is left out (7 chars)⟫' in text and "Use it." not in text
