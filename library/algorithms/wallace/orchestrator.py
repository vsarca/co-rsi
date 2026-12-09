# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's tree engine as a CO-RSI orchestrator (``BranchTreeEngine`` in Wallace's ``tree_engine.py``).

The run, as Wallace's:

1. Plant the seed: the root runs every Train task ``task_episodes`` times.
2. Grow the tree: up to ``proposal_concurrency`` draws are open at once.  Each free slot gets a WRS draw of a
   derived-from node B and its focus tasks (``HarnessTree.draw_node``).  A draw (Wallace's ``_produce_candidate``):
   Diagnose (B's digests and the hypothesis), Optimize (the agent proposer writes candidate C), C's episodes (its
   focus tasks ``task_episodes`` times, every other task by triage, re-runs for episodes that gave no measurement),
   and Diagnose again (C's own episodes, digested for the research database).  The draws are resolved in the order
   they end, one at a time: each candidate is placed by the placement Filter (Wallace's gap rule and Blank-root
   gate) and in the tree, and a new draw takes the freed slot.  Growth stops after ``max_draws`` draws, when the
   episode budget is spent, after ``stall_draw_limit`` draws in a row with no live node, or when no node can be
   drawn; the open draws still finish.
3. The held-out check: the seed and the ``held_out_top_k`` nodes with the largest pass sets run every Validation
   task ``held_out_episodes`` times, and the result is the largest weighted gain over the seed
   (``pick_held_out_result``).

Wallace's own modules make every decision (tree, WRS, triage, gap rule, placement, held-out pick), unchanged.  What
this module adds is how the steps run on CO-RSI.  Each draw is an attempt (``draw-<n>``, parent B) of calls
(``draw-<n>:diagnose``, ``:optimize``, ``:digest``, ``:filter``); each episode is a Train evaluation of one task
(``ep:<node>:<task>:r<n>``; the Recipe's ``evaluation.repetitions`` must be 1); each held-out round is a Validation
evaluation of every Validation task (``heldout:<node>:r<n>``).

One managed search (``runtime.search``) carries the run.  Each turn it delivers the work that ended, in the order
it ended; the run hands each result to the step waiting for it and takes the steps that follow, as Wallace's
coordinator would, then commits its state with the work those steps asked for.  The state is data: the tree, the
run's episode ledger, the counters, what the research database was given, the episode queue, and each open draw's
progress (its stage, and its measurement: each task's runs needed, sent and out, the outcomes so far).  At most
``slots`` episodes are out at once and the rest wait in the queue in order, as in Wallace's worker pool.  On resume
the search restores the last committed state and submits its pending work again; nothing is replayed.  The shared
state calls read and update while they run (tree, research database, harnesses) is ``host.WallaceHost``'s, rebuilt
from the committed state.

A dead candidate is rejected by the Filter; a draw that writes no usable candidate ends ``no_change`` or ``failed``.
A live candidate's attempt stays open until the run ends.  Then each live node's decision is committed
(``commit_candidate_decision``), with its own complete Train episodes and its held-out rounds as evidence.  The run
publishes the held-out result as the search's selection (``finish_candidate_search``), with one of its held-out
rounds as the selection's evidence, or the seed alone when the seed wins.  An evaluation that raises is an
infrastructure failure, and stops the run as in any CO-RSI search.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from corsi.contracts.models import OperatorContext
from corsi.substrate.metering.llm_meter import BudgetExhausted
from library.algorithms.wallace.operators._shared.wallace.corsi.evidence import (
    PLATFORM_FAILURES,
    episode_passed,
    report_episodes,
)
from library.algorithms.wallace.operators._shared.wallace.corsi.placement import candidate_from_state, candidate_state
from library.algorithms.wallace.operators._shared.wallace.digester_core.cleaner import Wrapper, find_wrapper
from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.candidate import CandidateResult, RejectedCandidate
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import BranchingConfig
from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import EpisodeOutcome
from library.algorithms.wallace.operators._shared.wallace.ingredient.held_out import (
    held_out_entrants,
    pick_held_out_result,
    tally_held_out,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import _safe_candidate_error
from library.algorithms.wallace.operators._shared.wallace.ingredient.placement import _Placer
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import (
    EpisodeLedger,
    TaskIndex,
    stored_pass_mask,
    triage_checkpoint,
    triage_keeps,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import _SEED_ID, Draw, HarnessTree
from library.algorithms.wallace.operators._shared.wallace.tree_engine import _own_runs, _triage_counts

from .blocks import Blocks
from .config import normalize_config, prepare, validate_loop  # noqa: F401 - the orchestrator entry contract
from .host import WallaceHost, _run

#: Why growth stopped, as the run's finish reason (``corsi.run.native_methods.NORMAL_ENDINGS``).
DRAW_LIMIT, EPISODE_BUDGET, STALL_LIMIT, NO_NODE = "draw_limit", "episode_budget", "stall_limit", "no_node_to_draw"
#: How many held-out and Train episodes may be out at once, fixed at the run's start.
_SLOTS_RECORD = "wallace:episode-slots"
#: The run's phases.
SEED, GROW, HELD_OUT, DONE = "seed", "grow", "held_out", "done"
#: Stands for the host's folder in the committed state: a resumed run has a folder of its own.
_HOST = "<wallace-host>"


@dataclass
class _Task:
    """One task's measurement: the runs it ``needed`` (``task_episodes``, or triage's next checkpoint), the runs
    ``sent``, the ``batch`` out (run -> its outcome, ``None`` until it is back), and whether it is ``done``."""

    needed: int
    sent: int = 0
    batch: dict[int, EpisodeOutcome | None] = field(default_factory=dict)
    done: bool = False


@dataclass
class _Measure:
    """One harness's measurement in progress (Wallace's ``_measure``).

    Every task runs ``task_episodes`` times, or, when triage gave it B's count, to its next checkpoint only; an
    episode that gave no measurement runs again, up to the re-run limit.  A task's runs go out together and are pooled
    in ``ledger`` once all are back.  ``kept`` is the counts of B that triage kept.
    """

    owner: str
    snapshot: str
    refs: str
    attempt: str | None
    tasks: dict[str, _Task]
    triage: dict[str, TaskEpisodes]
    kept: dict[str, TaskEpisodes] = field(default_factory=dict)
    outcomes: list[EpisodeOutcome] = field(default_factory=list)
    ledger: EpisodeLedger = field(default_factory=EpisodeLedger)

    @property
    def done(self) -> bool:
        return all(task.done for task in self.tasks.values())

    def to_state(self) -> dict[str, Any]:
        return dict(
            owner=self.owner,
            snapshot=self.snapshot,
            refs=self.refs,
            attempt=self.attempt,
            tasks={
                task_id: dict(
                    needed=task.needed,
                    sent=task.sent,
                    batch={str(run): None if item is None else asdict(item) for run, item in task.batch.items()},
                    done=task.done,
                )
                for task_id, task in self.tasks.items()
            },
            triage={task_id: item.to_state() for task_id, item in self.triage.items()},
            kept={task_id: item.to_state() for task_id, item in self.kept.items()},
            outcomes=[asdict(item) for item in self.outcomes],
            ledger=self.ledger.to_state(),
        )

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> _Measure:
        ledger = EpisodeLedger()
        ledger.restore(state["ledger"])
        return cls(
            owner=state["owner"],
            snapshot=state["snapshot"],
            refs=state["refs"],
            attempt=state["attempt"],
            tasks={
                task_id: _Task(
                    needed=task["needed"],
                    sent=task["sent"],
                    batch={
                        int(run): None if item is None else EpisodeOutcome(**item)
                        for run, item in task["batch"].items()
                    },
                    done=task["done"],
                )
                for task_id, task in state["tasks"].items()
            },
            triage={task_id: TaskEpisodes.from_state(item) for task_id, item in state["triage"].items()},
            kept={task_id: TaskEpisodes.from_state(item) for task_id, item in state["kept"].items()},
            outcomes=[EpisodeOutcome(**item) for item in state["outcomes"]],
            ledger=ledger,
        )


@dataclass
class _Draw:
    """A draw made and not resolved yet (Wallace's ``_OpenDraw``), and where it is in ``_produce_candidate``.

    ``stage`` is the step whose work is out: ``diagnose``, ``optimize``, ``measure`` (C's episodes) or ``digest``;
    then ``ended``, with its ``result`` waiting to be placed or rejected, and ``filter`` while it is placed.
    """

    assignment: Draw
    stage: str = "diagnose"
    #: The Optimize call's mutation, and its ``wallace-proposal`` record.
    mutation: dict[str, Any] | None = None
    proposal: dict[str, Any] | None = None
    measure: _Measure | None = None
    result: CandidateResult | RejectedCandidate | None = None

    @property
    def attempt(self) -> str:
        return f"draw-{self.assignment.draw}"

    @property
    def episodes(self) -> int:
        """The draw's episodes, as the episode budget counts them."""
        return self.measure.ledger.episode_count if self.measure is not None else 0

    def to_state(self) -> dict[str, Any]:
        assignment, result = self.assignment, self.result
        return dict(
            draw=assignment.draw,
            node_id=assignment.node_id,
            focus_task_ids=list(assignment.focus_task_ids),
            priority=assignment.priority,
            stage=self.stage,
            mutation=self.mutation,
            proposal=self.proposal,
            measure=self.measure.to_state() if self.measure is not None else None,
            candidate=candidate_state(result) if isinstance(result, CandidateResult) else None,
            rejected=result.to_state() if isinstance(result, RejectedCandidate) else None,
        )


class WallaceOrchestrator:
    def run(self, ctx):
        run = _WallaceRun(ctx)
        try:
            return run.run()
        finally:
            run.host.close()


Orchestrator = WallaceOrchestrator
configurable_operators = ("diagnose", "optimize")
fixed_operators = {"filter": {"use": "wallace_placement"}}


class _WallaceRun:
    def __init__(self, ctx) -> None:
        self.runtime, self.root_id = ctx.runtime, ctx.root
        config = dict(ctx.config)
        block = dict(config["branching"])
        block.setdefault("max_draws", self.runtime.max_attempts)
        self.branching_block = block
        self.branching = BranchingConfig.from_dict(block)
        self.metric = config["metric"]
        self.host = WallaceHost(self.runtime, role=config["role"])
        self.host.settings = dict(
            branching=block,
            agent_proposer=config["agent_proposer"],
            research_subagent=config["research_subagent"],
            metric=self.metric,
            judge=config["judge"],
            max_turns=config["max_turns"],
            role=config["role"],
        )
        tasks = self.runtime.tasks
        self.index = TaskIndex(task.task_id for task in tasks if task.split == "train")
        self.held_out_task_ids = sorted(task.task_id for task in tasks if task.split == "val")
        self.host.task_ids = self.index.task_ids
        self.tree = HarnessTree(self.index, self.branching)
        self.ledger = EpisodeLedger()
        self.placer = _Placer(self.tree, self.branching)
        self.blocks = Blocks(self.runtime)
        slots = self.runtime.load_record(_SLOTS_RECORD)
        if slots is None:
            slots = self.runtime.record(_SLOTS_RECORD, dict(slots=self.branching.worker_count))
        self.slots = int(slots["slots"])
        self.search = None
        #: Wallace's run state, as its ``tree_state.yaml`` holds it; the host serves it to the operators.
        self.state: dict[str, Any] = {
            "status": "running",
            "branching": asdict(self.branching),
            "draws_made": 0,
            "stalled_draws": 0,
            "open_draws": [],
            "placements": [],
            "rejected_candidates": [],
        }
        self.phase = SEED
        #: Why growth stopped, and the held-out check's result.
        self.reason: str | None = None
        self.final: dict[str, Any] | None = None
        self.draws_made = self.stalled = 0
        self.seed: _Measure | None = None
        self.open_draws: dict[str, _Draw] = {}
        #: Candidate ids of the draws that ended, in the order they ended, waiting to be resolved.
        self.ended: list[str] = []
        #: The candidate whose Filter call is out: no other draw is resolved or made until it is placed.
        self.placing: str | None = None
        #: Episode requests in the order they were asked for; those before ``queue_head`` are out.  The ones out are
        #: dropped a block at a time, so the queue's committed blocks stay as they were (``blocks``).
        self.queue: list[dict[str, Any]] = []
        self.queue_head = 0
        self.running = 0
        #: Held-out round key -> its outcomes, once back.
        self.held_out: dict[str, list[EpisodeOutcome] | None] = {}
        #: Each episode's Wallace path (its ``eval_ref_path``) -> its evaluation key and task.
        self.evaluation_of: dict[str, str] = {}
        self.task_of: dict[str, str] = {}
        #: What the research database and the duplicate rule were given, and the change diffs placement wrote: the
        #: host is rebuilt from them on resume.
        self.db_rows: list[dict[str, Any]] = []
        self.proposals: list[list[Any]] = []
        self.diffs: dict[str, str] = {}
        #: Work asked for in this turn, committed with its decision.
        self.submitted: list[dict[str, Any]] = []
        self._reports: dict[str, dict[str, Any]] = {}

    # -- the run ----------------------------------------------------------------------------------------------------

    def run(self):
        try:
            self._start_seed()
            initial = self._take_submitted()
            if initial:
                self.search = self.runtime.search("wallace", initial, run_state=self._handler)
                self.host.evaluation_id = self.search.managed_key
                if self.search.state is not None:
                    self._restore(self.search.state)
            while self.phase != DONE:
                if self.search is None or not self.search.pending:
                    raise RuntimeError("The Wallace run waits for nothing")
                for result in self.search.wait_completed():
                    self._deliver(result)
                self.search.commit(state=self._save(), successors=self._take_submitted())
        except BudgetExhausted as exc:
            self.reason = str(exc)
            if self.tree.seed is not None:
                self.final = self._pick([], held_out_task_ids=[])
        return self._finish()

    def _finish(self):
        runtime = self.runtime
        if self.tree.seed is None:
            return runtime.finish_selected(self.reason, [self.root_id], self.root_id)
        final = self.final
        node = self.tree.nodes_by_id.get(final["result_node_id"]) or self.tree.seed
        self.state.update(status="completed", held_out_check=final, result_node_id=node.node_id)
        self._publish()
        runtime.record("wallace:result", dict(state=self._stable_state(), held_out_check=final))
        retained = {}
        for item in self.tree.live_nodes:
            if item is not self.tree.seed:
                attempt = self._decide(item)
                if attempt is not None:
                    retained[item.node_id] = attempt
        if node is self.tree.seed:
            return runtime.finish_selected(self.reason, [self.root_id], self.root_id)
        if node.node_id not in retained:
            raise RuntimeError(f"Wallace's result {node.node_id} has no complete evaluation of its own to publish")
        attempt = retained[node.node_id]
        decision = runtime.terminal(attempt)["search_decision"]
        evidence = [ref["evaluation_id"] for ref in decision["candidate_evaluations"]]
        # The held-out check chose it, so a held-out round is the evidence; without one, the Train episodes did.
        rounds = [key for key in self._evidence(node, held_out=True) if key in evidence]
        return runtime.finish_candidate_search(
            self.reason,
            retained_attempts=list(retained.values()),
            selected_attempt=attempt,
            evaluation_id=(rounds or evidence)[-1],
        )

    def _decide(self, node) -> str | None:
        """Commit a live node's decision with its evidence: its own complete Train episodes, then its held-out rounds.
        Returns its attempt, or ``None`` when it has no complete evaluation of its own (then the attempt fails)."""
        runtime, attempt = self.runtime, _attempt(node)
        snapshot = self.host.snapshots[node.node_id]
        terminal = runtime.terminal(attempt)
        if terminal is None:
            keys = self._evidence(node, held_out=False) + self._evidence(node, held_out=True)
            evidence = [key for key in keys if runtime.evaluation_report(key)["complete"]]
            if not evidence:
                runtime.finish_attempt(
                    attempt,
                    "failed",
                    "Wallace live node has no complete evaluation of its own",
                    parent=self.host.snapshots[node.derived_from_id],
                    candidate=snapshot,
                )
                return None
            placement = next(row for row in self.state["placements"] if row["candidate_id"] == node.node_id)
            terminal = runtime.commit_candidate_decision(
                attempt,
                candidate_id=snapshot,
                status="live",
                reason=placement["reason"],
                candidate_evaluations=evidence,
                optimize_key=self.search.managed_key(f"{attempt}:optimize"),
            )
        return attempt if terminal["status"] == "search_decided" else None

    def _evidence(self, node, *, held_out: bool) -> list[str]:
        """The managed keys of a node's own Train episodes, or of its held-out rounds that are back, in order."""
        if held_out:
            back = [key for key, outcomes in self.held_out.items() if outcomes is not None]
            keys = [key for key in back if key.split(":")[1] == node.node_id]
        else:
            keys = [key for key in self.evaluation_of.values() if _episode_key(key)[1] == node.node_id]
        return [self.search.managed_key(key) for key in sorted(keys)]

    def _deliver(self, result) -> None:
        """Hand one finished piece of work to the step waiting for it, then go as far as the run can go."""
        key = result.key
        if key.startswith(("ep:", "heldout:")):
            self.running -= 1
            self._send_episodes()
        self.host.release(key)
        if key.startswith("heldout:"):
            self._held_out_back(key, result.value)
        elif key.startswith("ep:"):
            _, owner, task_id, run = _episode_key(key)
            if owner == "seed":
                self._measure_back(self.seed, task_id, run, result.value)
            else:
                draw = self.open_draws.get(owner)
                if draw is not None and draw.stage == "measure":  # else its draw already ended
                    self._guarded(draw, self._measure_back, draw.measure, task_id, run, result.value)
        else:
            attempt, step = key.rsplit(":", 1)
            draw = self.open_draws[f"c{int(attempt.removeprefix('draw-')):04d}"]
            if step == "filter":
                self._placed(draw, result)
            else:
                self._guarded(draw, getattr(self, f"_{step}_back"), draw, result)
        self._advance()

    def _advance(self) -> None:
        """Wallace's coordinator loop: resolve the draws that ended, one at a time, each followed by the loop's head."""
        while self.phase == GROW and self.placing is None and self.ended:
            resolved = self._resolve_next()
            if resolved is not None:
                self._grow(*resolved)

    # -- work -------------------------------------------------------------------------------------------------------

    def _handler(self, key: str):
        """The ``run_state`` handler of a search call: Diagnose and Optimize calls get the host's."""
        return self.host.handler(key) if key.rsplit(":", 1)[-1] in ("diagnose", "optimize", "digest") else None

    def _call(self, draw: _Draw, step: str, operator: str, **stage_input) -> None:
        attempt = draw.attempt
        ctx = OperatorContext(call_id=attempt, config=dict(run_id=self.runtime.run_id, step=draw.assignment.draw))
        stage_input = dict(attempt=attempt, parent=self.host.snapshots[draw.assignment.node_id], ctx=ctx, **stage_input)
        self.submitted.append(dict(kind="call", key=f"{attempt}:{step}", operator=operator, stage_input=stage_input))
        draw.stage = step

    def _queue_episode(self, key: str, snapshot: str, split: str, attempt: str | None = None, task_id=None) -> None:
        """An episode waits for a slot of Wallace's worker pool, in order."""
        request = dict(kind="evaluation", key=key, snapshot_id=snapshot, split=split)
        if attempt is not None:
            request["attempt"] = attempt
        if task_id is not None:
            request["task_ids"] = [task_id]
        self.queue.append(request)
        self._send_episodes()

    def _send_episodes(self) -> None:
        while self.queue_head < len(self.queue) and self.running < self.slots:
            self.submitted.append(self.queue[self.queue_head])
            self.queue_head += 1
            self.running += 1
        if self.queue_head >= _BLOCK:
            del self.queue[:_BLOCK]
            self.queue_head -= _BLOCK

    def _take_submitted(self) -> list[dict[str, Any]]:
        submitted, self.submitted = self.submitted, []
        return submitted

    def _evaluation_report(self, key: str) -> dict[str, Any]:
        return self.runtime.evaluation_report(self.search.managed_key(key))

    # -- seed -------------------------------------------------------------------------------------------------------

    def _start_seed(self) -> None:
        """Wallace's ``_plant_seed``, first half: the root runs every task ``task_episodes`` times."""
        refs = self.host.harness(self.root_id)
        package = Path(refs).parent / "package"
        if not ((package / "agent.yaml").is_file() or (package / "manifest.json").is_file()):
            raise ValueError(
                "Wallace reads the whole harness, but Scope hides its agent.yaml (or manifest.json) from operators: "
                "make every harness component editable or readonly"
            )
        self.seed = self._measurement(owner="seed", snapshot=self.root_id, refs=refs, attempt=None)
        self._start_measure(self.seed)
        self._advance()

    def _plant_seed(self) -> None:
        """Wallace's ``_plant_seed``, second half: the measured root becomes the seed, and growth begins."""
        outcomes, refs = self.seed.outcomes, self.seed.refs
        if outcomes and all(outcome.inconclusive for outcome in outcomes):
            errors = sorted({outcome.error for outcome in outcomes if outcome.error})
            raise RuntimeError(f"the seed harness ran no task to the end: {'; '.join(errors[:3]) or 'no error given'}")
        self.ledger = self.seed.ledger
        counts = self.ledger.snapshot(refs)
        pass_mask = stored_pass_mask(counts, self.index, self.branching.gap_rule)
        self.tree.plant_seed(
            refs,
            pass_mask,
            eval_ref_paths=tuple(sorted({outcome.eval_ref_path for outcome in outcomes if outcome.eval_ref_path})),
            commit=Commit.freeze(
                node_id=_SEED_ID,
                parent_id=self.tree.blank_root.node_id,
                harness_refs_path=refs,
                pass_task_ids=self.index.task_ids_of(pass_mask),
                counts=counts,
            ),
            own_eval_ref_paths=_own_runs(outcomes),
        )
        self.host.snapshots[_SEED_ID] = self.root_id
        # The task wrapper the digesters cut: what every task's message to the agent shares (``find_wrapper``).
        prompts = {}
        for path in sorted(self.evaluation_of):
            task_id = self.task_of[path]
            if task_id not in prompts:
                for episode in report_episodes(self._evaluation_report(self.evaluation_of[path])):
                    prompts[task_id] = str(episode.evidence.get("task_prompt") or "")
        self.host.wrapper = find_wrapper([prompts[task_id] for task_id in self.index.task_ids if task_id in prompts])
        self.seed = None
        self.phase = GROW
        self._grow(None, None)

    # -- growth -----------------------------------------------------------------------------------------------------

    def _grow(self, resolved, placement) -> None:
        """The head of Wallace's ``_grow`` loop, after a draw is resolved: fill the free draw slots, save the run
        state and start the new draws.  With no draw open, growth is over."""
        branching, runtime, open_draws = self.branching, self.runtime, self.open_draws
        spent = self.ledger.episode_count + sum(draw.episodes for draw in open_draws.values())
        budget, limit = branching.episode_budget, branching.stall_draw_limit
        stop = runtime.stop_reason()
        made = []
        while (
            not stop
            and len(open_draws) < branching.proposal_concurrency
            and self.draws_made < branching.max_draws
            and not (budget and spent >= budget)
            and not (limit and self.stalled >= limit)
        ):
            rng = random.Random(f"{branching.random_seed}:{self.draws_made + 1}")
            assignment = self.tree.draw_node(rng, draw=self.draws_made + 1)
            if assignment is None:
                break
            self.draws_made += 1
            open_draws[assignment.candidate_id] = _Draw(assignment)
            made.append(open_draws[assignment.candidate_id])
        if isinstance(resolved, RejectedCandidate):
            self.state["rejected_candidates"].append(resolved.to_state())
        if placement is not None:
            self.state["placements"].append(placement.to_state())
        self.state.update(
            draws_made=self.draws_made,
            stalled_draws=self.stalled,
            open_draws=[
                {
                    "draw": draw.assignment.draw,
                    "node_id": draw.assignment.node_id,
                    "focus_task_ids": list(draw.assignment.focus_task_ids),
                    "priority": draw.assignment.priority,
                    "episodes": draw.episodes,
                }
                for draw in open_draws.values()
            ],
        )
        self._publish()
        for draw in made:
            self._guarded(draw, self._start_draw, draw)
        if open_draws:
            return
        if stop:
            self.reason = stop
        elif self.draws_made >= branching.max_draws:
            self.reason = DRAW_LIMIT
        elif budget and spent >= budget:
            self.reason = EPISODE_BUDGET
        elif limit and self.stalled >= limit:
            self.reason = STALL_LIMIT
        else:
            self.reason = NO_NODE
        self._start_held_out()

    def _resolve_next(self):
        """Resolve the draw that ended first: place its candidate (once its Filter call is back) or reject it."""
        draw = self.open_draws[self.ended.pop(0)]
        if draw.measure is not None:
            self.ledger.merge(draw.measure.ledger)
        if isinstance(draw.result, CandidateResult) and draw.result.placeable:
            self._place(draw)
            return None
        self._reject(draw)
        return self._resolved(draw, None)

    def _resolved(self, draw: _Draw, placement):
        # Before the next draw, so the next priorities count the commit instead.
        self.tree.resolve_draw(draw.result.derived_from_id)
        self.stalled = 0 if placement is not None and not placement.dead else self.stalled + 1
        del self.open_draws[draw.assignment.candidate_id]
        return draw.result, placement

    # -- a draw (Wallace's ``_produce_candidate``) ------------------------------------------------------------------

    def _guarded(self, draw: _Draw, step, *args) -> None:
        """Run one step of a draw: an error ends the draw, not the run (Wallace's ``produce``)."""
        try:
            step(*args)
        except BudgetExhausted:
            raise
        except Exception as exc:  # noqa: BLE001 - one dead draw is not a dead run
            detail = _safe_candidate_error(exc)["message"] or type(exc).__name__
            self._end_draw(draw, self._rejected(draw, "candidate_production_error", detail))

    def _start_draw(self, draw: _Draw) -> None:
        """Start the draw's attempt and ask Diagnose for B's digests and the hypothesis."""
        assignment = draw.assignment
        if not self.runtime.started(draw.attempt):
            self.runtime.start(draw.attempt, parent=self.host.snapshots[assignment.node_id])
        evidence = {
            assignment.node_id: dict(
                snapshot=self.host.snapshots[assignment.node_id],
                episodes=self._episodes(assignment.evidence_eval_ref_paths, set(assignment.focus_task_ids)),
            )
        }
        wallace = dict(self._spec(draw), mode="draw", evidence=evidence)
        self._call(draw, "diagnose", "diagnose", report=self._report(draw), inputs=dict(wallace=wallace))

    def _diagnose_back(self, draw: _Draw, result) -> None:
        """The digests are in the database: the agent proposer writes candidate C."""
        if result.failed:
            return self._end_draw(draw, self._rejected(draw, "proposal_proposer_error", str(result.error)))
        self._apply_diagnosis(result.value)
        self._call(
            draw, "optimize", "optimize", diagnosis=result.value, history=(), inputs=dict(wallace=self._spec(draw))
        )
        return None

    def _optimize_back(self, draw: _Draw, result) -> None:
        """C is written (or the proposer wrote nothing new): measure it."""
        if result.failed:
            return self._end_draw(draw, self._rejected(draw, "proposal_proposer_error", str(result.error)))
        runtime, host, assignment = self.runtime, self.host, draw.assignment
        draw.mutation = result.value
        key = self.search.managed_key(f"{draw.attempt}:optimize")
        draw.proposal = runtime.artifact(key, "wallace-proposal", required=True)
        proposal = [
            assignment.candidate_id,
            assignment.node_id,
            draw.proposal,
            runtime.artifact(key, "wallace-record", required=True),
        ]
        host.apply_proposal(*proposal)
        self.proposals.append(proposal)
        candidate = draw.mutation["snapshot_id"]
        if candidate is None:
            status = draw.proposal["status"] if draw.proposal["status"] != "success" else "no_change"
            return self._end_draw(draw, self._rejected(draw, f"proposal_{status}", draw.proposal["error"]))
        runtime.record_candidate(draw.attempt, host.snapshots[assignment.node_id], draw.mutation, self._report(draw))
        draw.measure = self._measurement(
            owner=assignment.candidate_id,
            snapshot=candidate,
            refs=host.harness(candidate),
            attempt=draw.attempt,
            triage=_triage_counts(assignment),
        )
        draw.stage = "measure"
        self._start_measure(draw.measure)
        return None

    def _measured(self, measure: _Measure) -> None:
        if measure.owner == "seed":
            return self._plant_seed()
        draw = self.open_draws[measure.owner]
        assignment, outcomes, kept = draw.assignment, measure.outcomes, measure.kept
        if outcomes and all(item.inconclusive for item in outcomes):
            detail = next((item.error for item in outcomes if item.error), "")
            return self._end_draw(draw, self._rejected(draw, "no_measurement", detail))
        own_refs = {item.eval_ref_path for item in outcomes if item.eval_ref_path and item.task_id not in kept}
        kept_refs = {path for path in assignment.episode_eval_ref_paths if self.task_of.get(path) in kept}
        own_runs = _own_runs(outcomes)
        draw.result = CandidateResult(
            candidate_id=assignment.candidate_id,
            derived_from_id=assignment.node_id,
            draw=assignment.draw,
            harness_refs_path=measure.refs,
            counts={**measure.ledger.snapshot(measure.refs), **kept},
            eval_ref_paths=tuple(sorted(own_refs | kept_refs)),
            episodes=len(outcomes),
            hypothesis=draw.proposal["hypothesis"],
            explanation=draw.proposal["explanation"],
            focus_task_ids=assignment.focus_task_ids,
            own_eval_ref_paths=own_runs,
        )
        evidence = {
            assignment.candidate_id: dict(
                snapshot=measure.snapshot, episodes=self._episodes(own_runs, set(assignment.focus_task_ids))
            )
        }
        wallace = dict(self._spec(draw), mode="candidate", candidate_id=assignment.candidate_id, evidence=evidence)
        self._call(draw, "digest", "diagnose", report=self._report(draw), inputs=dict(wallace=wallace))
        return None

    def _digest_back(self, draw: _Draw, result) -> None:
        """C's own episodes are digested (or not: the candidate is placed without its digests, as in Wallace)."""
        if not result.failed:
            self._apply_diagnosis(result.value)
        self.host.snapshots[draw.assignment.candidate_id] = draw.measure.snapshot
        self._end_draw(draw, draw.result)

    def _end_draw(self, draw: _Draw, result) -> None:
        draw.result, draw.stage = result, "ended"
        self.ended.append(draw.assignment.candidate_id)

    def _rejected(self, draw: _Draw, reason: str, detail: str = "") -> RejectedCandidate:
        assignment = draw.assignment
        return RejectedCandidate(
            candidate_id=assignment.candidate_id,
            derived_from_id=assignment.node_id,
            draw=assignment.draw,
            reason=reason,
            detail=detail,
        )

    def _spec(self, draw: _Draw) -> dict[str, Any]:
        assignment = draw.assignment
        return dict(
            draw=assignment.draw,
            node_id=assignment.node_id,
            focus_task_ids=list(assignment.focus_task_ids),
            priority=assignment.priority,
        )

    def _report(self, draw: _Draw) -> dict[str, Any]:
        """The report of the first episode of B's evidence: what the draw's calls name as their evaluation."""
        candidate_id = draw.assignment.candidate_id
        if candidate_id not in self._reports:
            path = draw.assignment.evidence_eval_ref_paths[0]
            self._reports[candidate_id] = self._evaluation_report(self.evaluation_of[path])
        return self._reports[candidate_id]

    def _apply_diagnosis(self, diagnosis) -> None:
        rows = json.loads(diagnosis.plan)["rows"]
        self.host.apply_diagnosis(rows)
        self.db_rows.extend(rows)

    def _episodes(self, paths, tasks) -> list[list[str]]:
        """``[evaluation key, run id]`` of each episode of ``paths`` of one of ``tasks``, in Wallace's order."""
        return [
            [self.evaluation_of[path], path.rsplit("/", 2)[-2]]
            for path in sorted(paths)
            if self.task_of.get(path) in tasks
        ]

    # -- placement --------------------------------------------------------------------------------------------------

    def _place(self, draw: _Draw) -> None:
        """Ask the placement Filter for its decision; the run waits for it, while the other draws go on."""
        result = draw.result
        spec = dict(
            candidate_id=result.candidate_id,
            candidate=dict(candidate_state(result), harness_refs_path=draw.mutation["snapshot_id"]),
            tree=self._stable_state()["tree"],
            task_ids=list(self.index.task_ids),
            branching=self.branching_block,
        )
        self._call(
            draw,
            "filter",
            "filter",
            mutation=draw.mutation,
            report=self._report(draw),
            history=(),
            inputs=dict(wallace=spec),
        )
        self.placing = result.candidate_id

    def _placed(self, draw: _Draw, decision) -> None:
        """The Filter's decision, and Wallace's placement in the tree by the same rule."""
        if decision.failed:
            raise decision.error
        runtime, attempt, result = self.runtime, draw.attempt, draw.result
        parent, candidate = self.host.snapshots[result.derived_from_id], draw.mutation["snapshot_id"]
        placement = _run(self.placer.place(result))
        if placement.dead == decision.value.accepted:
            raise RuntimeError(f"Placement of {result.candidate_id} differs from its Filter's decision")
        diff = Path(self.tree.node(result.candidate_id).commit.diff_path or "")
        if diff.is_file():
            self.diffs[result.candidate_id] = diff.read_text(encoding="utf-8")
        # A live candidate's decision waits for its held-out evidence (``_finish``).
        if placement.dead and runtime.terminal(attempt) is None:
            runtime.finish_attempt(
                attempt, "rejected_filter", decision.value.reason, parent=parent, candidate=candidate
            )
        self.placing = None
        self._grow(*self._resolved(draw, placement))

    def _reject(self, draw: _Draw) -> None:
        """A draw that gave no placeable candidate: its attempt ends ``no_change`` or ``failed``."""
        runtime, attempt, result = self.runtime, draw.attempt, draw.result
        if not runtime.started(attempt) or runtime.terminal(attempt) is not None:
            return
        status = "no_change" if result.reason in ("proposal_no_change", "proposal_duplicate") else "failed"
        reason = ": ".join(filter(None, [result.reason, result.detail])) or result.reason
        fields = dict(parent=self.host.snapshots[result.derived_from_id])
        if draw.mutation is not None and draw.mutation.get("snapshot_id"):
            fields["candidate"] = draw.mutation["snapshot_id"]
        runtime.finish_attempt(attempt, status, reason, **fields)

    # -- measurement (Wallace's ``_measure``) -----------------------------------------------------------------------

    def _measurement(self, *, owner, snapshot, refs, attempt, triage=None) -> _Measure:
        gap_rule = self.branching.gap_rule
        triage = triage or {}
        # Until a triaged task is decided, it needs only the runs of its next checkpoint.
        tasks = {
            task_id: _Task(
                needed=triage_checkpoint(triage[task_id], 0, 0, gap_rule)
                if task_id in triage
                else gap_rule.task_episodes
            )
            for task_id in self.index.task_ids
        }
        return _Measure(owner=owner, snapshot=snapshot, refs=refs, attempt=attempt, tasks=tasks, triage=triage)

    def _start_measure(self, measure: _Measure) -> None:
        for task_id in self.index.task_ids:
            self._measure_task(measure, task_id)
        if measure.done:
            self._measured(measure)

    def _measure_task(self, measure: _Measure, task_id: str) -> None:
        """Send the task's next runs; or judge a triaged task at its checkpoint; or end the task."""
        gap_rule, task = self.branching.gap_rule, measure.tasks[task_id]
        extra = gap_rule.task_episodes if self.branching.rerun_limit is None else self.branching.rerun_limit
        while True:
            tally = measure.ledger.snapshot(measure.refs).get(task_id, TaskEpisodes(task_id=task_id))
            count = min(task.needed - tally.episodes, task.needed + extra - task.sent)
            if count <= 0 and task.needed < gap_rule.task_episodes:
                # A triaged task's checkpoint runs are in (or out of re-runs): judge it there.
                checkpoint = task.needed
                if triage_keeps(measure.triage[task_id], tally.passes, checkpoint, gap_rule):
                    measure.kept[task_id] = measure.triage[task_id]
                    task.done = True
                    return
                task.needed = triage_checkpoint(measure.triage[task_id], tally.passes, checkpoint, gap_rule)
                continue
            if count <= 0:
                task.done = True
                return
            runs = [task.sent + offset for offset in range(1, count + 1)]
            task.sent += count
            task.batch = dict.fromkeys(runs)
            for run in runs:
                path = f"{_episode_root(measure.owner)}/{task_id}/r{run:03d}/eval_ref.yaml"
                key = f"ep:{measure.owner}:{task_id}:r{run:03d}"
                self.evaluation_of[path], self.task_of[path] = key, task_id
                self._queue_episode(key, measure.snapshot, "train", measure.attempt, task_id)
            return

    def _measure_back(self, measure: _Measure, task_id: str, run: int, report) -> None:
        """One episode is back; once the task's batch is, pool it and go on with the task."""
        task = measure.tasks[task_id]
        path = f"{_episode_root(measure.owner)}/{task_id}/r{run:03d}/eval_ref.yaml"
        task.batch[run] = self._outcome(
            report, refs=measure.refs, task_id=task_id, run=run, path=path, owner=measure.owner
        )
        if any(item is None for item in task.batch.values()):
            return
        more = [task.batch[item] for item in sorted(task.batch)]
        task.batch = {}
        measure.ledger.pool(more)
        measure.outcomes.extend(more)
        self._measure_task(measure, task_id)
        if measure.done:
            self._measured(measure)

    def _outcome(self, report, *, refs, task_id, run, path, owner) -> EpisodeOutcome:
        """An episode's verdict: passed when graded with the metric at 1 or more; inconclusive when it was not
        measured (the platform failed, the grading failed, or it never ran), as Wallace's errored or skipped case."""
        episodes = [item for item in report_episodes(report) if item.task_id == task_id]
        item = next((row for row in report["items"] if row["task_id"] == task_id), {})
        if not episodes:
            return EpisodeOutcome(
                harness_refs_path=refs,
                task_id=task_id,
                run_index=run,
                status="error",
                passed=False,
                inconclusive=True,
                eval_ref_path=path,
                error=str(item.get("reason") or "not run"),
                node_ref=owner,
            )
        episode = episodes[0]
        inconclusive = episode.status != "graded" and (
            episode.failed_stage == "grade"
            or str(episode.evidence.get("failure_kind") or "") in PLATFORM_FAILURES
            or episode.status in ("cancelled", "not_started")
        )
        passed = episode_passed(episode, self.metric) and not inconclusive
        score = episode.scores.get(self.metric) if episode.status == "graded" else None
        return EpisodeOutcome(
            harness_refs_path=refs,
            task_id=task_id,
            run_index=run,
            status="error" if inconclusive else ("passed" if passed else "failed"),
            passed=passed,
            inconclusive=inconclusive,
            score=None if score is None else float(score),
            eval_ref_path=path,
            error=episode.reason or str(episode.evidence.get("error") or "") if inconclusive else "",
            node_ref=owner,
        )

    # -- the held-out check -----------------------------------------------------------------------------------------

    def _start_held_out(self) -> None:
        """Wallace's ``_held_out_check`` on the Validation tasks; without them (or after a stop) the pick is on
        training gains alone."""
        stopped = self.reason not in (DRAW_LIMIT, EPISODE_BUDGET, STALL_LIMIT, NO_NODE)
        task_ids = [] if stopped else self.held_out_task_ids
        if not task_ids:
            self.final = self._pick([], held_out_task_ids=task_ids)
            self.phase = DONE
            return
        seed, contenders = held_out_entrants(self.tree, self.branching.held_out_top_k)
        self.phase = HELD_OUT
        for node in [seed, *contenders]:
            # A candidate's rounds are its attempt's: the evidence its decision is committed with.
            attempt = None if node is seed else _attempt(node)
            for run in range(1, self.branching.held_out_episodes + 1):
                key = f"heldout:{node.node_id}:r{run:03d}"
                self.held_out[key] = None
                self._queue_episode(key, self.host.snapshots[node.node_id], "val", attempt)

    def _held_out_back(self, key: str, report) -> None:
        _, node_id, run = key.split(":")
        run = int(run.removeprefix("r"))
        node = self.tree.node(node_id)
        self.held_out[key] = [
            self._outcome(
                dict(report, items=[item]),
                refs=node.harness_refs_path,
                task_id=item["task_id"],
                run=run,
                path=f"/wallace/held_out/{node_id}/{item['task_id']}/r{run:03d}/eval_ref.yaml",
                owner="held-out",
            )
            for item in report["items"]
        ]
        if all(outcomes is not None for outcomes in self.held_out.values()):
            outcomes = [outcome for batch in self.held_out.values() for outcome in batch]
            self.final = self._pick(outcomes, held_out_task_ids=self.held_out_task_ids)
            self.phase = DONE

    def _pick(self, outcomes: list[EpisodeOutcome], *, held_out_task_ids) -> dict[str, Any]:
        seed, contenders = held_out_entrants(self.tree, self.branching.held_out_top_k)
        return pick_held_out_result(
            seed,
            contenders,
            tally_held_out([seed, *contenders], outcomes),
            held_out_task_ids=held_out_task_ids,
            task_episodes=self.branching.held_out_episodes,
            episodes=len(outcomes),
            training_weight=self.branching.held_out_training_weight,
        )

    # -- the run state ----------------------------------------------------------------------------------------------

    def _publish(self) -> None:
        """Save the tree into the run state the operators read, and refill the database's node tables."""
        self.state.update(tree=self.tree.to_state(), episode_ledger=self.ledger.to_state())
        self.host.state = self.state
        self.host.sync_nodes()

    def _stable_state(self) -> dict[str, Any]:
        """The run state with each harness named by its snapshot and no local diff path: the same in every process
        that runs or resumes the run."""
        snapshots = self.host.snapshots

        def stable(value):
            if isinstance(value, list):
                return [stable(item) for item in value]
            if not isinstance(value, dict):
                return value
            value = {key: stable(item) for key, item in value.items()}
            node_id = value.get("node_id")
            if isinstance(node_id, str) and "harness_refs_path" in value:
                value["harness_refs_path"] = snapshots.get(node_id, "")
            if "diff_path" in value:
                value["diff_path"] = ""
            return value

        state = dict(self.state, tree=self.tree.to_state())
        state.pop("episode_ledger", None)
        return stable(state)

    def _save(self) -> Any:
        """The state a search decision commits: everything the run needs to go on from here."""
        host = self.host
        state = dict(
            phase=self.phase,
            reason=self.reason,
            final=self.final,
            published=self.state,
            tree=self.tree.to_state(),
            ledger=self.ledger.to_state(),
            draws_made=self.draws_made,
            stalled=self.stalled,
            seed=self.seed.to_state() if self.seed is not None else None,
            draws=[draw.to_state() for draw in self.open_draws.values()],
            ended=self.ended,
            placing=self.placing,
            queue=self.queue,
            queue_head=self.queue_head,
            running=self.running,
            held_out={
                key: None if outcomes is None else [asdict(item) for item in outcomes]
                for key, outcomes in self.held_out.items()
            },
            evaluation_of=self.evaluation_of,
            task_of=self.task_of,
            snapshots=host.snapshots,
            wrapper=dict(prefix=list(host.wrapper.prefix), suffix=list(host.wrapper.suffix)),
            db_rows=self.db_rows,
            proposals=self.proposals,
            diffs=self.diffs,
        )
        return self.blocks.pack(_relocated(state, str(host.root), _HOST))

    def _restore(self, packed: Any) -> None:
        """Go on from a committed state: the run's own, and the host's rebuilt from what it was given."""
        host = self.host
        state = _relocated(self.blocks.unpack(packed), _HOST, str(host.root))
        host.snapshots.update(state["snapshots"])
        host.wrapper = Wrapper(prefix=tuple(state["wrapper"]["prefix"]), suffix=tuple(state["wrapper"]["suffix"]))
        for draw in state["draws"]:
            if draw["mutation"] and draw["mutation"].get("snapshot_id"):
                host.harness(draw["mutation"]["snapshot_id"])
        for snapshot_id in dict.fromkeys(host.snapshots.values()):
            host.harness(snapshot_id)
        self.db_rows = state["db_rows"]
        host.apply_diagnosis(self.db_rows)
        self.proposals = state["proposals"]
        for proposal in self.proposals:
            host.apply_proposal(*proposal)
        self.tree = HarnessTree(self.index, self.branching)
        self.tree.restore(state["tree"])
        self.placer = _Placer(self.tree, self.branching)
        self.diffs = state["diffs"]
        for node_id, text in self.diffs.items():
            Path(self.tree.node(node_id).commit.diff_path).write_text(text, encoding="utf-8")
        self.ledger = EpisodeLedger()
        self.ledger.restore(state["ledger"])
        self.phase, self.reason, self.final = state["phase"], state["reason"], state["final"]
        self.draws_made, self.stalled = state["draws_made"], state["stalled"]
        self.seed = _Measure.from_state(state["seed"]) if state["seed"] is not None else None
        self.open_draws = {}
        for saved in state["draws"]:
            # The node gets its in-progress child back; its focus picks were saved with the tree.
            assignment = self.tree.reissue(
                draw=saved["draw"],
                node_id=saved["node_id"],
                focus_tasks=saved["focus_task_ids"],
                priority=saved["priority"],
            )
            draw = _Draw(assignment, stage=saved["stage"], mutation=saved["mutation"], proposal=saved["proposal"])
            if saved["measure"] is not None:
                draw.measure = _Measure.from_state(saved["measure"])
            if saved["candidate"] is not None:
                draw.result = candidate_from_state(saved["candidate"])
            elif saved["rejected"] is not None:
                draw.result = RejectedCandidate(**saved["rejected"])
            self.open_draws[assignment.candidate_id] = draw
        self.ended, self.placing = state["ended"], state["placing"]
        self.queue, self.queue_head, self.running = state["queue"], state["queue_head"], state["running"]
        self.held_out = {
            key: None if outcomes is None else [EpisodeOutcome(**item) for item in outcomes]
            for key, outcomes in state["held_out"].items()
        }
        self.evaluation_of, self.task_of = state["evaluation_of"], state["task_of"]
        self.state = state["published"]
        self.host.state = self.state
        if "tree" in self.state:  # published once the seed is planted (``_publish``); none before, as in a fresh run
            self.host.sync_nodes()


#: The queue drops the episodes out a block at a time (``blocks.BLOCK``).
_BLOCK = 64


def _attempt(node) -> str:
    """The attempt of the draw that made ``node``."""
    return f"draw-{node.draw}"


def _episode_root(owner: str) -> str:
    return "/wallace/episodes/seed" if owner == "seed" else f"/wallace/candidates/{owner}/episodes"


def _episode_key(key: str) -> tuple[str, str, str, int]:
    """``ep:<owner>:<task>:r<run>``: an owner never holds a colon, a task may."""
    kind, owner, rest = key.split(":", 2)
    task_id, run = rest.rsplit(":r", 1)
    return kind, owner, task_id, int(run)


def _relocated(value: Any, old: str, new: str) -> Any:
    """``value`` with ``old`` replaced by ``new`` in every string: the host's folder, in and out of the state."""
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, (list, tuple)):
        return [_relocated(item, old, new) for item in value]
    if isinstance(value, dict):
        return {_relocated(key, old, new): _relocated(item, old, new) for key, item in value.items()}
    return value
