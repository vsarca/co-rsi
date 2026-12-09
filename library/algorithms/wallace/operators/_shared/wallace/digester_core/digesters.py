# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Digesters: a middle layer for getting raw data to produce clean data for database upload and instruction for
proposer."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import yaml
from openjiuwen.core.common.logging import logger
from openjiuwen.rsi.harness_rsi.model_call import DEFAULT_MODEL_CALL_MAX_RETRIES

from library.algorithms.wallace.operators._shared.wallace.digester_core.assemble import (
    Reply,
    ReplyError,
    build_digest,
    number_record,
    parse_reply,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import (
    NO_WRAPPER,
    SKILL_TOOL,
    CleanedRun,
    LogRules,
    SkillTool,
    Wrapper,
    clean_run,
    skill_name,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.database import TaskDatabase
from library.algorithms.wallace.operators._shared.wallace.digester_core.raw_evidence import (
    RawEvidence,
    RawEvidenceReader,
    RawTask,
)
from library.algorithms.wallace.operators._shared.wallace.digester_core.system_prompt import (
    DIGEST_SUMMARY_PROMPT,
    DIGESTER_PROMPT,
    PASSED_DIGEST_SUMMARY_PROMPT,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import Draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.helper import (
    _clip,
    _error_message,
    _read_yaml,
    _write_json,
    _write_text,
    read_refs,
)
from library.algorithms.wallace.operators._shared.wallace.proposer_core.model_call import ChatModel, call_chat_model
from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import read_harness_surfaces

#: A skill the evaluator pinned into the conversation (``RSISkillUseRail``, ``evaluator/runtime_adapters.py``): a
#: ``<system-reminder>`` holding ``# Active Skill: <name>`` and the skill's file. Other reminders stay.
_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>\n?", re.S)
_ACTIVE_SKILL = re.compile(r"^# Active Skill: (.+)$", re.M)
#: Ends the digester's user message, after the record: the record is long, and its last word is the model's task.
_REPLY_REMINDER = "\n(The record ends here. Reply with the JSON object only, as OUTPUT says.)\n"
#: Ends the summary call's user message, after the digest, with the summary's limit.
_SUMMARY_REMINDER = "\n(The digest ends here. Reply with the summary only, in at most {limit:,} characters.)\n"
#: A summary's exact copies (``DIGEST_SUMMARY_PROMPT``): in backticks, which a copy holding a double quote uses, or in
#: double quotes, straight or curly, each read by the quote it opens with; and the step ids it cites, and those a
#: digest's tags hold.
_COPY = re.compile(r'`([^`\n]+)`|"([^"\n]+)"|“([^”\n]+)”')
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")
_STEP_ID = re.compile(r"\bS\d{3,}\b")
#: A tag's step id follows "· ", or the en dash of a folded range such as "S003–S021" (``assemble._tool_entries``).
_TAG_STEP_ID = re.compile(r"(?:· |–)(S\d{3,})\b")
#: Passed episodes digested per node and task: two that worked the same way are evidence, a third adds little.
_PASSED_EPISODES = 2
#: The second summary call's last message, after a summary over the limit.
_SUMMARY_TOO_LONG = (
    "That summary has {chars:,} characters; the limit is {limit:,}. Write it again, shorter: fold more steps into "
    "fewer words, keeping every turn, error and number."
)


class EpisodeSource(Protocol):
    """Where the swarm's episodes come from, and how one is read: a node's episodes by task, whether an episode
    passed, its id among the task's episodes, and the episode cleaned.

    ``EvaluatorEpisodes`` reads agent-core's evaluator: ``eval_ref.yaml`` files and task folders.  The episode
    objects in a ``RawTask`` are the source's own.
    """

    async def read(self, assignment: Draw, *, task_ids: Collection[str] | None = None) -> RawEvidence:
        """The draw's node's episodes of ``task_ids`` (of every task it ran when None), by task."""

    def passed(self, task_id: str, episode: Any) -> bool:
        """True when ``episode`` counts as a pass of ``task_id``."""

    def episode_id(self, episode: Any) -> str:
        """The episode's id among the task's episodes, such as ``r003``: it names a passed episode's digest."""

    def clean(
        self, task: RawTask, wrapper: Wrapper, log_rules: Sequence[LogRules] = (), reference_answer: str = ""
    ) -> CleanedRun:
        """The episode ``task`` holds, cleaned, without its copies of the harness (``_without_harness``)."""


class EvaluatorEpisodes:
    """Episodes as agent-core's evaluator saves them: ``eval_ref.yaml`` files and the task folders next to them."""

    async def read(self, assignment: Draw, *, task_ids: Collection[str] | None = None) -> RawEvidence:
        return await RawEvidenceReader().read(assignment, task_ids=task_ids)

    def passed(self, task_id: str, episode: Any) -> bool:
        return task_id in _passing_task_ids(episode.eval_ref_path)

    def episode_id(self, episode: Any) -> str:
        return Path(episode.episode_dir).name

    def clean(
        self, task: RawTask, wrapper: Wrapper, log_rules: Sequence[LogRules] = (), reference_answer: str = ""
    ) -> CleanedRun:
        return _clean_task(task, wrapper, log_rules, reference_answer)


class DigesterSwarm:
    """
    A swarm of digester coroutines that cleans the data of each focus task,
    upload to a shared database (``database.py``) and compose the secondary system prompt for proposer.

    1 instance for the whole engine run, sit as a 'middleware' layer between raw data and proposer.
    """

    def __init__(
        self,
        *,
        chat: ChatModel,
        db_conn: TaskDatabase,
        log_dir: Path,
        wrapper: Wrapper = NO_WRAPPER,
        log_rules: Sequence[LogRules] = (),
        references: Mapping[str, str] | None = None,
        max_calls: int = 8,
        summary_chars: int = 5_000,
        episodes: EpisodeSource | None = None,
    ) -> None:
        if max_calls < 1:
            raise ValueError("DigesterSwarm.max_calls must be greater than or equal to 1")
        if summary_chars < 1:
            raise ValueError("DigesterSwarm.summary_chars must be greater than or equal to 1")
        self.chat = chat
        #: The longest summary saved with a digest: a digest within it is its own summary, a longer one gets one made.
        self.summary_chars = summary_chars
        #: At most ``max_calls`` model calls in flight, over every draw: one swarm serves the whole run. A slot is
        #: held for one attempt of a call, not for a retry's wait between attempts.
        self._calls = asyncio.Semaphore(max_calls)
        self.db_conn = db_conn
        #: Each digester's files in ``<log_dir>/<node>/<task>/``: ``prompt.json`` (the call's messages), ``reply.txt``
        #: (and ``reply_2.txt`` after an unreadable reply), ``digest.txt`` (what code built from the reply) and
        #: ``digest_summary.txt``, with ``digest_summary_prompt.json`` and ``digest_summary_reply.txt``
        #: (``digest_summary_reply_2.txt``) when a call made it.  A passed episode's are in ``passed_<run>/`` below
        #: that.
        self.log_dir = log_dir
        #: The task wrapper the cleaner cuts from the agent's messages (``cleaner.find_wrapper``).
        self.wrapper = wrapper
        #: The benchmark's rules for the cleaner (``cleaner.load_log_rules``); none means general-only cleaning.
        self.log_rules = tuple(log_rules)
        #: Each task's reference answer by task id, shown in the outcome of its digests; a task with none is absent.
        self.references = dict(references or {})
        #: Where the episodes come from (``EpisodeSource``): agent-core's evaluator unless given.
        self.episodes = episodes if episodes is not None else EvaluatorEpisodes()
        #: By node, task and passed episode ("" for the task's failed episode): a digest is made once, by one digester.
        self._digests: dict[tuple[str, str, str], str] = {}
        self._locks: dict[tuple[str, str, str], asyncio.Lock] = {}

    async def run(self, assignment: Draw) -> dict[str, str]:
        """The digests of the draw's focus tasks, one failed episode each, made at the same time.

        A task with no failed episode, or whose digester failed, is left out.  Up to ``_PASSED_EPISODES`` passed
        episodes of each focus task are digested at the same time, for the research database only
        (``PassedEpisodeDigests``): the proposer's package stays the failed episodes, and its subagents read the
        passed ones next to them.  They are
        saved before this returns, so the draw's database overview counts them.

        The draw's node is B at the start of a draw, and the measured candidate at its end
        (``ProposerBase.digest_candidate``): each node's digests are made once, whichever comes first.
        """
        raw = await self.episodes.read(assignment, task_ids=assignment.focus_task_ids)
        failed, passed = await asyncio.to_thread(_failed_and_passed_episodes, raw, self.episodes)
        async with asyncio.TaskGroup() as group:
            jobs = {task_id: group.create_task(self.digester(raw.node_id, task)) for task_id, task in failed.items()}
            for task in passed:
                passed_episode = self.episodes.episode_id(task.episodes[0])
                group.create_task(self.digester(raw.node_id, task, passed_episode=passed_episode))
        return {task_id: job.result() for task_id, job in jobs.items() if job.result() is not None}

    async def digester(self, node_id: str, task: RawTask, *, passed_episode: str = "") -> str | None:
        """One episode of one task: clean it, a model call to choose the cuts, code builds and saves the digest; once
        per node, task and run. None if none was made.

        ``task`` holds the one episode: the task's first failed episode, or with ``passed_episode`` (the episode's
        folder name, such as ``r003``) that passed episode, whose digest goes to ``PassedEpisodeDigests``.

        A reply that cannot be read gets one more call; when that one cannot be read either, the digest cuts
        nothing. The digest is saved as soon as it is built, with itself cut to fit as its summary, so a run stopped
        during the summary call (``_summarize``) keeps it; the summary then replaces that.
        """
        key = (node_id, task.task_id, passed_episode)
        label = f"{node_id}/{task.task_id}" + (f"/passed {passed_episode}" if passed_episode else "")
        async with self._locks.setdefault(key, asyncio.Lock()):
            if key in self._digests:
                return self._digests[key]
            folder = self.log_dir / node_id / task.task_id
            if passed_episode:
                folder = folder / f"passed_{passed_episode}"
            try:
                digest = await self.db_conn.get(node_id, task.task_id, episode_id=passed_episode)
                if digest is None:
                    run = await asyncio.to_thread(
                        self.episodes.clean, task, self.wrapper, self.log_rules, self.references.get(task.task_id, "")
                    )
                    record = await asyncio.to_thread(number_record, run)
                    messages = [
                        {"role": "system", "content": DIGESTER_PROMPT},
                        {"role": "user", "content": record.text + _REPLY_REMINDER},
                    ]
                    await asyncio.to_thread(_write_json, folder / "prompt.json", {"messages": messages})
                    texts, reply = await self._replies(messages, label)
                    digest = await asyncio.to_thread(build_digest, record, reply)
                    self._digests[key] = digest  # kept even if logging or saving it fails below
                    try:
                        for number, text in enumerate(texts, start=1):
                            name = "reply.txt" if number == 1 else f"reply_{number}.txt"
                            await asyncio.to_thread(_write_text, folder / name, text)
                        await asyncio.to_thread(_write_text, folder / "digest.txt", digest)
                    except OSError as exc:  # the log is for people; the digest is still saved below
                        logger.warning("digester: %s: call not logged: %s", label, exc)
                    await self.db_conn.put(
                        node_id,
                        task.task_id,
                        digest,
                        digest_summary=_clip(digest, self.summary_chars),
                        digest_type="passed" if passed_episode else "failed",
                        episode_id=passed_episode,
                    )
                    summary = await self._summarize(
                        digest, folder, label, passed=bool(passed_episode), harness_use=run.harness_use
                    )
                    await self.db_conn.update_summary(node_id, task.task_id, summary, episode_id=passed_episode)
                self._digests[key] = digest
            except Exception as exc:  # noqa: BLE001 - one task's failure must not stop the others
                logger.warning("digester: %s failed: %s: %s", label, type(exc).__name__, _error_message(exc))
            return self._digests.get(key)

    async def _summarize(
        self, digest: str, folder: Path, label: str, *, passed: bool = False, harness_use: Sequence[str] = ()
    ) -> str:
        """The digest in at most ``summary_chars`` characters, for the database: the digest itself when it fits,
        else a model's summary of it (``DIGEST_SUMMARY_PROMPT``, or ``PASSED_DIGEST_SUMMARY_PROMPT`` for an episode
        that passed), after ``harness_use``: the run outcome's lines on the tools and skills the target agent was
        given and used,
        each as a "⟦Harness use⟧" line that code writes, so that no summary loses them.  The model gets the room
        left after them; lines that would take more than half of it are left out.

        A summary over the limit gets one more call that says so, and one still over it is cut to fit, keeping its
        start and end (``_clip``). When a call fails, the last summary that came back, or the digest when none did, is
        cut to fit. A written summary is checked against the digest (``check_digest_summary``): a copy or step id it
        lacks logs a warning. The call's files go next to the digest's: ``digest_summary_prompt.json``,
        ``digest_summary_reply.txt`` (``digest_summary_reply_2.txt``) and ``digest_summary.txt``.
        """
        texts: list[str] = []
        facts = "".join(f"⟦Harness use⟧ {line}\n" for line in harness_use)
        if len(facts) > self.summary_chars // 2:  # a limit too small to hold them: the digest's run outcome still does
            facts = ""
        limit = self.summary_chars - len(facts)
        if len(digest) <= self.summary_chars:
            summary = digest
        else:
            messages = [
                {"role": "system", "content": PASSED_DIGEST_SUMMARY_PROMPT if passed else DIGEST_SUMMARY_PROMPT},
                {"role": "user", "content": digest + _SUMMARY_REMINDER.format(limit=limit)},
            ]
            try:
                await asyncio.to_thread(_write_json, folder / "digest_summary_prompt.json", {"messages": messages})
                for _ in (1, 2):
                    texts.append(
                        await call_chat_model(
                            self._limited_chat,
                            messages,
                            stage="digest_summary",
                            operation_name="digester.digest_summary",
                            max_retries=DEFAULT_MODEL_CALL_MAX_RETRIES,
                        )
                    )
                    chars = len(texts[-1].strip())
                    if chars <= limit:
                        break
                    messages = [
                        *messages,
                        {"role": "assistant", "content": texts[-1]},
                        {"role": "user", "content": _SUMMARY_TOO_LONG.format(chars=chars, limit=limit)},
                    ]
            except Exception as exc:  # noqa: BLE001 - a failed call must not lose a summary that came back
                logger.warning(
                    "digester: %s: summary call failed, so %s is cut to fit: %s: %s",
                    label,
                    "the last summary" if texts else "the digest",
                    type(exc).__name__,
                    _error_message(exc),
                )
            # Without a summary the digest stands in, cut to fit: it starts with its run outcome, these lines included.
            summary = facts + _clip(texts[-1].strip(), limit) if texts else _clip(digest, self.summary_chars)
            # The reply is checked, not the summary: a cut to fit can split a quote.
            missing, unknown = check_digest_summary(texts[-1], digest) if texts else ([], [])
            if missing or unknown:
                logger.warning(
                    "digester: %s: summary quotes %d text(s) not in the digest and cites %d step id(s) it lacks: %s",
                    label,
                    len(missing),
                    len(unknown),
                    [*missing, *unknown][:3],
                )
        try:
            for number, text in enumerate(texts, start=1):
                name = "digest_summary_reply.txt" if number == 1 else f"digest_summary_reply_{number}.txt"
                await asyncio.to_thread(_write_text, folder / name, text)
            await asyncio.to_thread(_write_text, folder / "digest_summary.txt", summary)
        except OSError as exc:  # the log is for people; the summary is still saved
            logger.warning("digester: %s: summary not logged: %s", label, exc)
        return summary

    async def _replies(self, messages: list[dict[str, str]], label: str) -> tuple[list[str], Reply]:
        """The model's replies and the cuts read from the last; two calls at most, then no cuts (``Reply()``)."""
        texts: list[str] = []
        for attempt in (1, 2):
            texts.append(
                await call_chat_model(
                    self._limited_chat,
                    messages,
                    stage="digest",
                    operation_name="digester.digest",
                    max_retries=DEFAULT_MODEL_CALL_MAX_RETRIES,
                )
            )
            try:
                return texts, await asyncio.to_thread(parse_reply, texts[-1])
            except ReplyError as exc:
                logger.warning("digester: %s: reply %d cannot be read: %s", label, attempt, exc)
        logger.warning("digester: %s: no readable reply, so the digest cuts nothing", label)
        return texts, Reply()

    async def _limited_chat(self, messages: list[dict[str, str]]) -> str:
        """One attempt of a digester call, once a slot of ``max_calls`` is free; ``call_chat_model`` waits between
        attempts outside it."""
        async with self._calls:
            return await self.chat(messages)


def check_digest_summary(summary: str, digest: str) -> tuple[list[str], list[str]]:
    """The exact copies in ``summary`` that ``digest`` does not hold word for word, and the step ids ``summary`` cites
    that no step of ``digest`` has.

    A copy is text in backticks or in double quotes, read by the quote it opens with (``DIGEST_SUMMARY_PROMPT``); one
    shortened with "..." is checked piece by piece.
    """
    copies = [ticked or straight or curly for ticked, straight, curly in _COPY.findall(summary)]
    missing = [
        copy for copy in copies if any(piece not in digest for piece in _ELLIPSIS.split(copy.strip('"“” ')) if piece)
    ]
    unknown = sorted(set(_STEP_ID.findall(summary)) - set(_TAG_STEP_ID.findall(digest)))
    return missing, unknown


def _failed_and_passed_episodes(
    raw: RawEvidence, episodes: EpisodeSource | None = None
) -> tuple[dict[str, RawTask], list[RawTask]]:
    """Each task with only its first failed episode, as the evidence view picks it (a task with none is left out); and
    its first ``_PASSED_EPISODES`` passed episodes, each as a task holding that one episode.  ``episodes`` says which
    passed (agent-core's evaluator when None)."""
    episodes = episodes if episodes is not None else EvaluatorEpisodes()
    failed: dict[str, RawTask] = {}
    passed: list[RawTask] = []
    for task_id, task in raw.tasks.items():
        kept = 0
        for episode in task.episodes:
            if episodes.passed(task_id, episode):
                if kept < _PASSED_EPISODES:
                    passed.append(RawTask(task_id=task_id, episodes=(episode,)))
                    kept += 1
            elif task_id not in failed:
                failed[task_id] = RawTask(task_id=task_id, episodes=(episode,))
    return failed, passed


def _passing_task_ids(eval_ref_path: str | Path) -> set[str]:
    """The tasks an ``eval_ref.yaml`` counts as passed: not failed, errored or skipped (for infrastructure
    either), then an LLM judge's own verdict when it gave one, else a score of at least 1."""
    passing: set[str] = set()
    for case in _read_yaml(eval_ref_path).get("cases", []):
        if not isinstance(case, dict) or str(case.get("status", "")).lower() in {"failed", "error", "skipped"}:
            continue
        metadata = case.get("metadata") if isinstance(case.get("metadata"), dict) else {}
        if metadata.get("infrastructure_skip") is True:
            continue
        verdict = metadata.get("evaluation_passed") if metadata.get("evaluation_method") == "llm_as_judge" else None
        if isinstance(verdict, bool):
            passed = verdict
        else:
            score = case.get("score")
            try:
                passed = not isinstance(score, bool) and score is not None and float(score) >= 1.0
            except (TypeError, ValueError):
                passed = False
        if passed and case.get("case_id"):
            passing.add(str(case["case_id"]))
    return passing


def _clean_task(
    task: RawTask, wrapper: Wrapper, log_rules: Sequence[LogRules] = (), reference_answer: str = ""
) -> CleanedRun:
    """The task's run (``task`` holds the one to digest), cleaned by ``cleaner`` with ``log_rules``, without its
    copies of the harness (``_without_harness``): of the harness its ``eval_ref.yaml`` names, when it has one that
    names one.  ``reference_answer`` is the task's, shown with the episode's outcome, and so are the harness's
    skills, which the target agent was offered."""
    for episode in task.episodes:
        eval_ref = (
            yaml.safe_load(Path(episode.eval_ref_path).read_text(encoding="utf-8")) if episode.eval_ref_path else None
        )
        refs, sections, skills = (eval_ref or {}).get("harness_refs_path"), {}, None
        if refs:
            surfaces = read_harness_surfaces(read_refs(refs)[1])
            sections = {name: surfaces.section(name).text for name in surfaces.names("prompt_section")}
            skills = surfaces.names("skill")
        for path in sorted(Path(episode.episode_dir).glob("cases/*/result.json")):
            cleaned = clean_run(
                path.parent, rules=log_rules, wrapper=wrapper, reference_answer=reference_answer, skills=skills
            )
            cleaned = _without_harness(cleaned, sections)
            if cleaned.outcome.task_id == task.task_id:
                return cleaned
    raise FileNotFoundError(f"no task folder of {task.task_id} with a readable result.json in its runs")


def _without_harness(
    run: CleanedRun, sections: dict[str, str] | None = None, skill_tool: SkillTool = SKILL_TOOL
) -> CleanedRun:
    """The run without its copies of the harness: each of ``sections`` (the harness's prompt sections, by name)
    in the agent's system prompt becomes a sized mark, and so does each skill the evaluator pinned or the skill
    tool (``skill_tool``) returned.  The rest of the system prompt stays as the agent got it.
    """
    system_prompt = run.system_prompt
    for name, text in (sections or {}).items():
        text = text.strip()
        if text and text in system_prompt:
            mark = f'⟪the prompt section "{name}" is left out ({len(text):,} chars)⟫'
            system_prompt = system_prompt.replace(text, mark, 1)
    notes = list(run.notes)
    steps = []
    for step in run.steps:
        if step.role == "user":
            text = step.text
            for block in _REMINDER.findall(step.text):
                names = [name.strip() for name in _ACTIVE_SKILL.findall(block)]
                if not names:
                    continue
                text = text.replace(block, "", 1)
                skills = ", ".join(f'"{name}"' for name in names)
                notes.append(
                    f"{step.step_id}: the skill {skills}, pinned into every model call, is left out "
                    f"({len(block):,} chars)"
                )
            if step.text.strip() and not text.strip():
                continue
            step = replace(step, text=text)
        elif step.tool == skill_tool.name and step.status == "ok" and step.text:
            marker = f'⟪the skill file "{skill_name(step.command, skill_tool)}" is left out ({len(step.text):,} chars)⟫'
            step = replace(step, text=marker)
        steps.append(step)
    return replace(run, system_prompt=system_prompt, steps=tuple(steps), notes=tuple(notes))
