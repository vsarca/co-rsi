# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Task records of the Wallace tree: which tasks a harness passes, and how often.

Everything that turns episodes into per-task counts, and counts into a
verdict, lives here:

- :class:`TaskIndex`: the frozen dataset's task ids, and pass sets as bitmasks.
- :func:`task_episodes_of` and :class:`EpisodeLedger`: every measured episode, added up per
  (harness, task).
- :class:`GapRuleConfig`, :func:`classify_task`, :func:`compare_counts` and
  :class:`Comparison`: the gap rule that judges one candidate against one node
  (per task, a gap of ``gain_gap`` passes is a gain or a loss).
- :func:`stored_pass_mask`: the pass set a node keeps.
- :func:`failed_task_ids`: a node's failed tasks, the ones a draw's focus tasks are chosen from.
- :func:`triage_checkpoint` and :func:`triage_keeps`: how a task outside a
  candidate's focus tasks is run.
- :func:`mean_pass_rate`: the mean per-task pass rate of one tally.

Pure and engine-free: nothing here runs an episode or imports ``tree_engine``.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import TaskEpisodes

if TYPE_CHECKING:
    from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import EpisodeOutcome

### --- Task identity


class TaskIndex:
    """Pass-set are stored as bitmask.

    Pass sets are built on every placement and counted for the Blank-root gate, the held-out check's top K and
    the draw weights,
    so they are carried as a bitmask over the frozen dataset's sorted task ids.
    Sorted, not dataset order, so the same dataset always yields the same bits
    and a persisted mask can be read back.
    """

    __slots__ = ("_bits", "_task_ids")

    def __init__(self, task_ids: Iterable[str]) -> None:
        self._task_ids = tuple(sorted({str(task_id) for task_id in task_ids if str(task_id)}))
        self._bits = {task_id: index for index, task_id in enumerate(self._task_ids)}

    def __len__(self) -> int:
        return len(self._task_ids)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return self._task_ids

    @property
    def all_mask(self) -> int:
        return (1 << len(self._task_ids)) - 1

    def bit(self, task_id: str) -> int:
        try:
            return 1 << self._bits[str(task_id)]
        except KeyError:
            raise KeyError(f"task id is not part of the frozen dataset: {task_id}") from None

    def mask(self, task_ids: Iterable[str]) -> int:
        value = 0
        for task_id in task_ids:
            value |= self.bit(task_id)
        return value

    def task_ids_of(self, mask: int) -> list[str]:
        return [task_id for index, task_id in enumerate(self._task_ids) if mask >> index & 1]

    @staticmethod
    def count(mask: int) -> int:
        return int(mask).bit_count()


### --- Run counting


def task_episodes_of(outcome: EpisodeOutcome) -> TaskEpisodes:
    """One episode as a pooled count.

    An inconclusive episode is not a measurement: it adds no run and no pass,
    whatever its ``passed`` flag says.  ``_measure`` re-runs it; an episode that is
    never measured is simply not a pass.
    """
    measured = not outcome.inconclusive
    return TaskEpisodes(
        task_id=outcome.task_id,
        episodes=1 if measured else 0,
        passes=1 if measured and outcome.passed else 0,
        errors=0 if measured else 1,
    )


class EpisodeLedger:
    """Measured episodes, pooled by (harness, task).

    The engine keeps one for the whole run, which the episode budget is checked
    against, and one for each open draw, merged into it when the draw is
    resolved.  A candidate's snapshot in its draw's ledger becomes its frozen
    counts when it joins the tree, except for a task where triage kept the
    B's count.  Placement never reads it after that (invariant 1 in the
    ``tree_engine`` module docstring).
    """

    __slots__ = ("_by_harness", "_episode_count", "_lock")

    def __init__(self) -> None:
        self._by_harness: dict[str, dict[str, TaskEpisodes]] = {}
        self._episode_count = 0
        self._lock = threading.Lock()

    @property
    def episode_count(self) -> int:
        with self._lock:
            return self._episode_count

    def pool(self, outcomes: Iterable[EpisodeOutcome]) -> None:
        with self._lock:
            for outcome in outcomes:
                tasks = self._by_harness.setdefault(outcome.harness_refs_path, {})
                current = tasks.get(outcome.task_id, TaskEpisodes(task_id=outcome.task_id))
                tasks[outcome.task_id] = current.pooled_with(task_episodes_of(outcome))
                self._episode_count += 1

    def merge(self, other: EpisodeLedger) -> None:
        """Pool every episode of ``other`` into this ledger: a draw's own ledger, once the draw is resolved."""
        with other._lock:
            harnesses = {path: dict(tasks) for path, tasks in other._by_harness.items()}
            count = other._episode_count
        with self._lock:
            for path, tasks in harnesses.items():
                mine = self._by_harness.setdefault(path, {})
                for task_id, tally in tasks.items():
                    mine[task_id] = mine[task_id].pooled_with(tally) if task_id in mine else tally
            self._episode_count += count

    def snapshot(self, harness_refs_path: str) -> dict[str, TaskEpisodes]:
        with self._lock:
            return dict(self._by_harness.get(harness_refs_path, {}))

    def to_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "episode_count": self._episode_count,
                "harnesses": {
                    path: {task_id: tally.to_state() for task_id, tally in tasks.items()}
                    for path, tasks in self._by_harness.items()
                },
            }

    def restore(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._episode_count = int(state.get("episode_count", 0) or 0)
            self._by_harness = {
                str(path): {
                    str(task_id): TaskEpisodes.from_state(record, task_id=str(task_id))
                    for task_id, record in tasks.items()
                    if isinstance(record, dict)
                }
                for path, tasks in (state.get("harnesses") or {}).items()
                if isinstance(tasks, dict)
            }


### --- The gap rule (section 1 of upgrade_proposal_slopfree.md)


@dataclass(frozen=True, slots=True, kw_only=True)
class GapRuleConfig:
    """How tasks are measured and judged.

    * ``task_episodes`` (*R*): episodes of every task when a harness is measured.
    * ``gain_gap`` (*k*): per task, C gains when it passes at least *k* more of
      its episodes than N, and loses when it passes at least *k* fewer.  Anything
      in between is equal.
    * ``pass_threshold``: passes out of ``task_episodes`` that put a task in a
      node's stored pass set (the bitmask).
    * ``triage_tolerance`` (*X*): a task outside C's focus tasks keeps B's count
      when C's pass rate at a triage checkpoint is within *X* of B's
      (:func:`triage_keeps`).

    The held-out check's run count is ``BranchingConfig.held_out_episodes``, not a
    gap rule setting: it never judges a candidate.
    """

    task_episodes: int = 4
    gain_gap: int = 2
    pass_threshold: int = 3
    triage_tolerance: float = 0.25

    def __post_init__(self) -> None:
        if self.task_episodes < 1:
            raise ValueError("gap_rule.task_episodes must be greater than or equal to 1")
        if not 1 <= self.gain_gap <= self.task_episodes:
            raise ValueError("gap_rule.gain_gap must be in [1, task_episodes]")
        if not 0 < self.pass_threshold <= self.task_episodes:
            raise ValueError("gap_rule.pass_threshold must be in (0, task_episodes]")
        if not (math.isfinite(self.triage_tolerance) and 0 <= self.triage_tolerance <= 1):
            raise ValueError("gap_rule.triage_tolerance must be a number in [0, 1]")

    def pass_floor(self, episodes: int) -> int:
        """``pass_threshold`` scaled to ``episodes`` episodes (a task left short of ``task_episodes``)."""
        return math.ceil(episodes * self.pass_threshold / self.task_episodes)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GapRuleConfig:
        if "final_check_runs" in data:
            raise ValueError(
                "gap_rule.final_check_runs was removed with the final check: use branching.held_out_episodes"
            )
        removed = sorted(_REMOVED_GAP_RULE_KEYS & set(data))
        if removed:
            # Refused rather than ignored: an old ``runs_per_task: 2`` would
            # otherwise run silently with the default task_episodes.
            raise ValueError(
                f"gap_rule no longer has {', '.join(removed)}: use task_episodes (was runs_per_task) and "
                "gain_gap; confirmation runs are gone"
            )
        default = cls()
        return cls(
            task_episodes=int(data.get("task_episodes", default.task_episodes)),
            gain_gap=int(data.get("gain_gap", default.gain_gap)),
            pass_threshold=int(data.get("pass_threshold", default.pass_threshold)),
            triage_tolerance=float(data.get("triage_tolerance", default.triage_tolerance)),
        )


_REMOVED_GAP_RULE_KEYS = frozenset({"runs_per_task", "loss_threshold", "confirmation_rounds"})

TaskVerdict = Literal["gained", "lost", "equal"]

GAINED: TaskVerdict = "gained"
LOST: TaskVerdict = "lost"
EQUAL: TaskVerdict = "equal"


def classify_task(node_runs: TaskEpisodes, candidate_runs: TaskEpisodes, *, config: GapRuleConfig) -> TaskVerdict:
    """Judge one task for one (node, candidate) pair by their pass counts.

    d = C's passes - N's passes: ``d >= gain_gap`` is a gain, ``d <= -gain_gap``
    a loss, anything in between equal.  Any task can be gained or lost; the
    pass set plays no part.  A run that gave no measurement is not a pass.
    """
    gap = candidate_runs.passes - node_runs.passes
    if gap >= config.gain_gap:
        return GAINED
    if gap <= -config.gain_gap:
        return LOST
    return EQUAL


def stored_pass_mask(counts: Mapping[str, TaskEpisodes], index: TaskIndex, config: GapRuleConfig) -> int:
    """The tasks a harness passes at least ``pass_floor(episodes)`` times, as a bitmask.

    A node's pass set is built from its own frozen counts, a count triage kept
    included, and never copied from another pass set (invariant 2 in the
    ``tree_engine`` module docstring).  The climb never reads it; the Blank-root
    gate nets its size against the derived-from node's, and it picks the held-out
    check's top K and weighs the WRS draw.
    """
    mask = 0
    for task_id in index.task_ids:
        if _meets_pass_threshold(counts.get(task_id), config):
            mask |= index.bit(task_id)
    return mask


def failed_task_ids(counts: Mapping[str, TaskEpisodes], index: TaskIndex, config: GapRuleConfig) -> tuple[str, ...]:
    """A node's failed tasks: those where a candidate can still pass ``gain_gap`` more of ``task_episodes`` episodes.

    A draw's focus tasks are chosen from them.

    Read from the node's counts, not its pass set.  With 4 episodes and a gap of 2
    they are the tasks at 0, 1 or 2 of 4.  A task with no record counts as 0
    passes.
    """
    ceiling = config.task_episodes - config.gain_gap
    return tuple(task_id for task_id in index.task_ids if _passes(counts.get(task_id)) <= ceiling)


def _passes(tally: TaskEpisodes | None) -> int:
    return tally.passes if tally is not None else 0


def _meets_pass_threshold(tally: TaskEpisodes | None, config: GapRuleConfig) -> bool:
    """At least ``pass_threshold`` of ``task_episodes`` passes, scaled to the episodes measured; none is a fail."""
    return tally is not None and tally.episodes > 0 and tally.passes >= config.pass_floor(tally.episodes)


@dataclass(frozen=True, slots=True, kw_only=True)
class Comparison:
    """What the gap rule concluded about one candidate against one node."""

    node_id: str
    gains: tuple[str, ...] = ()
    losses: tuple[str, ...] = ()
    equal: tuple[str, ...] = ()

    @property
    def regresses(self) -> bool:
        """C regresses against N if it loses any task."""
        return bool(self.losses)

    def improves(self, *, require_gain: bool) -> bool:
        """C improves on N if it does not regress, and gains a task when ``require_gain`` is set.

        Without ``require_gain``, a candidate equal to N on every task counts:
        it is placed as N's child.
        """
        if self.regresses:
            return False
        return bool(self.gains) or not require_gain

    def to_state(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "gains": list(self.gains),
            "losses": list(self.losses),
            "equal": list(self.equal),
        }


def compare_counts(
    candidate: Mapping[str, TaskEpisodes],
    *,
    node: Mapping[str, TaskEpisodes],
    node_id: str,
    index: TaskIndex,
    config: GapRuleConfig,
) -> Comparison:
    """The gap rule for one candidate's counts against one node's, on every task.  Runs no episodes."""
    verdicts = {
        task_id: classify_task(
            node.get(task_id, TaskEpisodes(task_id=task_id)),
            candidate.get(task_id, TaskEpisodes(task_id=task_id)),
            config=config,
        )
        for task_id in index.task_ids
    }
    return Comparison(
        node_id=node_id,
        gains=tuple(task_id for task_id, verdict in verdicts.items() if verdict == GAINED),
        losses=tuple(task_id for task_id, verdict in verdicts.items() if verdict == LOST),
        equal=tuple(task_id for task_id, verdict in verdicts.items() if verdict == EQUAL),
    )


### --- Triage (section 1.1 of upgrade_proposal_slopfree.md)


#
# A task outside C's focus tasks is judged at checkpoints of 1, 2, 4, 8, ... runs, each below
# ``task_episodes``.  At a checkpoint, C keeps B's count when its pass rate so far is within
# ``triage_tolerance`` of B's; otherwise it runs on to the next checkpoint, and at ``task_episodes``
# runs it records its own count.  Doubling keeps the chances to stop few (log2 of
# ``task_episodes``), so a changed C rarely looks like B by luck, and the rounds of runs few.
# A checkpoint where no pass count C can still reach would keep B's count is skipped: its runs
# go out with the next one's, which changes no result.  With 4 episodes and the default
# tolerance of 0.25:
#
# ========== ========================================================
# B's count  C keeps B's count after
# ========== ========================================================
# 4/4, 0/4   1 run, when it matches B; otherwise C runs all 4
# 3/4        1 run, when it passes; else 2 runs, when 1 of them passes
# 1/4        1 run, when it fails; else 2 runs, when 1 of them fails
# 2/4        2 runs, when 1 of them passes
# ========== ========================================================


def triage_checkpoint(derived_from: TaskEpisodes, passes: int, episodes: int, config: GapRuleConfig) -> int:
    """The run count at which a task outside C's focus tasks is next judged.

    C has ``passes`` passes in its first ``episodes`` runs (``0`` and ``0`` before
    any).  The next checkpoint is the first power of 2 above ``episodes``, below
    ``task_episodes``, at which some pass count C can still reach keeps B's count
    (:func:`triage_keeps`); ``task_episodes`` when there is none: the task is then
    measured in full.
    """
    checkpoint = 1
    while checkpoint <= episodes:
        checkpoint *= 2
    while checkpoint < config.task_episodes:
        reachable = range(passes, passes + checkpoint - episodes + 1)
        if any(triage_keeps(derived_from, count, checkpoint, config) for count in reachable):
            return checkpoint
        checkpoint *= 2
    return config.task_episodes


def triage_keeps(derived_from: TaskEpisodes, passes: int, episodes: int, config: GapRuleConfig) -> bool:
    """Whether C, with ``passes`` passes in its first ``episodes`` runs, keeps B's count of the task.

    It does when its pass rate is within ``triage_tolerance`` of B's.  A run that
    gave no measurement counts as a failed run: ``episodes`` is the checkpoint, not
    the runs measured.  Compared in exact fractions, so a rate exactly at the
    tolerance keeps B's count.
    """
    if derived_from.episodes:
        rate = Fraction(derived_from.passes, derived_from.episodes)
    else:
        rate = Fraction(0)
    tolerance = Fraction(config.triage_tolerance).limit_denominator(10**6)
    return abs(Fraction(passes, episodes) - rate) <= tolerance


### --- Scores


def mean_pass_rate(tally: Mapping[str, TaskEpisodes]) -> float:
    """Mean per-task pass rate over the tasks with at least one measured episode; ``0.0`` when none has one."""
    rates = [item.passes / item.episodes for item in tally.values() if item.episodes]
    return sum(rates) / len(rates) if rates else 0.0
