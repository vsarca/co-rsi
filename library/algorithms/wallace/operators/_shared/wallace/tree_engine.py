# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Main '3 stages' architecture of Finnick and Victor's Wallace engine.

Overview:

 DRIVER: scripts/rsi/wallace/run_wallace.py (YAML `proposer: agent`, the default, injects AgentProposer,
         steps 2-4 below; without a proposer the engine's
         default is an AgentProposer with default settings and no digesters)
   │
   ▼
 ★ config/loader.py → AutoCoordinatingHarnessConfig
   + load_branching_config()  (ingredient/config.py, reads the `branching:` YAML block)
 ★ input: tasks JSON + seed harness_refs.yaml
   │
   ▼
 BranchTreeEngine.run()                                    wallace_harness/tree_engine.py
   │
   │  plant seed: run seed task_episodes×/task ─────────────────► [EVALUATE]
   │
   │  draw loop: up to proposal_concurrency draws open; a freed slot gets a new draw
   │  (until max_draws / budget / stall; then the open draws finish):
   │    HarnessTree: one WRS draw of a derived-from node (ingredient/wrs.py) → its focus tasks
   │    ┌── each open draw, its own asyncio task ───────────────────────────────┐
   │    │ 1. B's evidence: merge its episodes into one file                      │
   │    │      (_EvidenceBuilder → ingredient/source_evidence.py)                │
   │    │ 2. DIGEST       digester_core/: one digest per focus task, from the    │
   │    │                 B's first failed episode; kept in proposer_db/         │
   │    │ 3. HYPOTHESIS   proposer_core/hypothesis.py                            │
   │    │ 4. PROPOSE      agent_proposer.py: main agent + research subagents     │
   │    │ 5. RUN C: focus tasks task_episodes×, the rest triaged ───► [EVALUATE] │
   │    │ 6. DIGEST the candidate's own episodes of its focus tasks, for the     │
   │    │      database only: what the agent did with the change, dead or live   │
   │    └────────────────────────────────────────────────────────────────────────┘
   │    the loop places each candidate as soon as it is measured:
   │      _Placer: walk up the tree ─ compare_counts: gap rule (ingredient/task_eval.py),
   │                                   ±gain_gap passes per task, runs no episodes
   │      Blank-root gate → new lineage or dead node
   │    draw for the freed slot, save tree_state.yaml with the open draws (resumable)
   │
   │  held-out check: seed + top-K run the held-out tasks
   │    held_out_episodes×/task (default 4) ──────────────────► [EVALUATE]
   │  pick: largest weighted gain over the seed (_held_out_check)
   ▼
 OUTPUT: picked harness (same ★ publishing pieces as above) + tree_report.yaml
 SIDE: ★ openjiuwen/rsi/events   ★ openjiuwen/rsi/usage (+ worker usage replay)
       ingredient/helper.py: helpers copied from single_harness/ and member_optimizer/

Core of stage 1: ``BranchTreeEngine`` class.  Its pieces live in ``ingredient/``,
one job per module; ``ingredient/__init__.py`` lists them.

Three invariants hold by construction and must not be relaxed:

1. **A node's stored pass set and per-task counts are frozen.**  Both are set
   at placement and have no setter.  Its children were admitted against its
   counts; runs pooled later in :class:`EpisodeLedger` never reach them.
2. **A node's stored pass set is its own.**  It holds the tasks the node
   passes at least ``pass_threshold`` of ``task_episodes`` times by its own frozen
   counts (scaled down by ``GapRuleConfig.pass_floor`` for a task left with
   fewer measured episodes).  A count triage kept is that of the node it was
   written from; no pass set is ever copied.
3. **Only the coordinator mutates the tree.**  Draw tasks produce
   :class:`CandidateResult` values and nothing else; drawing and placement are
   serialized in one coroutine (:meth:`BranchTreeEngine._grow`).
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from openjiuwen.rsi.events import EventStatus, NodeStageEvent, OnEvent, emit
from openjiuwen.rsi.harness_rsi.config import AutoCoordinatingHarnessConfig
from openjiuwen.rsi.harness_rsi.evaluator import TeamEvaluator
from openjiuwen.rsi.harness_rsi.schema import DatasetArtifact
from openjiuwen.rsi.usage import ModelUsageObserver, bind_model_usage, set_usage_node

from library.algorithms.wallace.operators._shared.wallace.ingredient._schema import Commit, TaskEpisodes
from library.algorithms.wallace.operators._shared.wallace.ingredient.busy import busy
from library.algorithms.wallace.operators._shared.wallace.ingredient.candidate import CandidateResult, RejectedCandidate
from library.algorithms.wallace.operators._shared.wallace.ingredient.config import (
    BranchingConfig,
    load_branching_config,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.episodes import (
    EpisodeOutcome,
    EpisodeRequest,
    EpisodeRunner,
    InProcessEpisodeRunner,
    ScriptedEpisodeRunner,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.evidence import (
    _EvidenceBuilder,
    eval_refs_of_tasks,
    materialize_evidence,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.held_out import (
    HELD_OUT_NODE_REF,
    held_out_entrants,
    held_out_requests,
    load_held_out_tasks,
    pick_held_out_result,
    tally_held_out,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.helper import (
    _read_yaml,
    _safe_candidate_error,
    _validate_single_harness_refs,
    _write_yaml_atomic,
    load_cases,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.placement import Placement, _Placer
from library.algorithms.wallace.operators._shared.wallace.ingredient.process_pool import (
    EpisodeWorkerConfig,
    ProcessPoolEpisodeRunner,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.proposal import Proposal, Proposer
from library.algorithms.wallace.operators._shared.wallace.ingredient.run_state import (
    BranchEngineRequest,
    BranchEngineResult,
    _build_report,
    _dataset_artifact,
    _load_or_create_state,
    _publish_harness,
    _request_fingerprint,
    _result_from_state,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_backend import (
    TaskBackend,
    TaskBackendSelector,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.task_eval import (
    Comparison,
    EpisodeLedger,
    GapRuleConfig,
    TaskIndex,
    classify_task,
    stored_pass_mask,
    triage_checkpoint,
    triage_keeps,
)
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree import _SEED_ID, Draw, HarnessTree, _Node
from library.algorithms.wallace.operators._shared.wallace.ingredient.tree_events import (
    _placement_event,
    _progress_event,
    _seed_event,
)

_STATE_FILENAME = "tree_state.yaml"
_REPORT_FILENAME = "tree_report.yaml"


### --- Helper functions


def _raise_if_cancelled() -> None:
    """Cooperatively abort a running orchestrator when its asyncio task is cancelled."""
    asyncio_task = asyncio.current_task()
    if asyncio_task is not None and asyncio_task.cancelling() > 0:
        raise asyncio.CancelledError()


def _triage_counts(assignment: Draw) -> dict[str, TaskEpisodes]:
    """B's frozen count of every task outside C's focus tasks; none for a draw made outside the tree."""
    if assignment.lineage is None:
        return {}
    focus = set(assignment.focus_task_ids)
    return {item.task_id: item for item in assignment.lineage.expected_parent.results if item.task_id not in focus}


def _own_runs(outcomes: Sequence[EpisodeOutcome]) -> tuple[str, ...]:
    """A node's own episodes that gave a result, kept tasks included: what its proposer evidence is built from."""
    return tuple(sorted({item.eval_ref_path for item in outcomes if item.eval_ref_path and not item.inconclusive}))


@dataclass(slots=True)
class _OpenDraw:
    """A draw made and not resolved yet."""

    assignment: Draw
    #: The draw's own episodes, merged into the run's ledger once it is resolved.
    ledger: EpisodeLedger = field(default_factory=EpisodeLedger)
    #: A draw started again on resume measures from nothing (finished episodes come back from disk); until it
    #: catches up, the budget counts the episodes it had before the stop.
    saved_episodes: int = 0
    #: ``None`` until it is started, right after a saved state lists it.
    task: asyncio.Task[None] | None = None

    @property
    def episodes(self) -> int:
        """The draw's episodes as the episode budget counts them."""
        return max(self.ledger.episode_count, self.saved_episodes)


## -- Tree engine (Stage 1): the coordinator


class BranchTreeEngine:
    """Stage 1::

    WRS draws one derived-from node, with its focus tasks, for each free slot (``proposal_concurrency`` slots)
      ↓
    one asyncio task per draw                    (on one thread: they take turns, not parallel)
      proposer writes a candidate
      → sends its episodes to the :class:`EpisodeRunner`
      → pool worker x K runs them                (OS processes; the only place CPU cores are used)
      → the task waits for all of them
      ↓
    ``results`` queue (one finished candidate per draw, in the order they finish)
      ↓
    placement step                               (one candidate at a time; the only code that edits the tree)
      ↓
    the slot is free → draw again → save state → start the new draw

    """

    def __init__(
        self,
        config: AutoCoordinatingHarnessConfig,
        *,
        branching: BranchingConfig | None = None,
        evaluator: Any | None = None,
        proposer: Proposer | None = None,
        episode_runner: EpisodeRunner | None = None,
        task_backend: TaskBackend = "iterative",
    ) -> None:
        if config.evaluator.backend != "single_harness":
            raise ValueError("BranchTreeEngine requires config.evaluator.backend='single_harness'")
        config.scheduling.validate()
        self.config = config
        self.branching = branching or BranchingConfig()
        # Every step of a run is saved: the proposers read the agent's replies and tool calls.
        self.evaluator = evaluator or TeamEvaluator(self.config.evaluator, record_agent_steps=True)
        self._injected_proposer = proposer
        self._injected_episode_runner = episode_runner
        self.task_backend = TaskBackendSelector(
            task_backend,
            branching=self.branching,
            evaluator=self.evaluator,
            evaluator_config=self.config.evaluator,
            concurrency=self.config.scheduling.full_evaluation_concurrency,
        )

    # -- public entry point ---------------------------------------------------

    async def run(
        self,
        request: BranchEngineRequest,
        *,
        on_event: OnEvent | None = None,
    ) -> BranchEngineResult:
        """Observe usage for the whole run and persist a durable final status.

        Same contract as the single-harness orchestrator: a worker-initiated
        termination cancels this coroutine, and the state file must still say
        ``terminated`` so a restart does not resurrect the run.
        """
        async with ModelUsageObserver(on_event).observe() as observer:
            cancelled = False
            failed = False
            try:
                return await self._run(request, on_event=on_event)
            except asyncio.CancelledError:
                cancelled = True
                raise
            except Exception:
                failed = True
                if observer.state is not None:
                    observer.state["status"] = "failed"
                raise
            finally:
                asyncio_task = asyncio.current_task()
                cancelled = cancelled or (asyncio_task is not None and asyncio_task.cancelling() > 0)
                if cancelled and observer.state is not None:
                    observer.state["status"] = "terminated"
                await observer.finish_pending()
                if observer.state is not None:
                    directory = Path(request.output_dir).expanduser().resolve()
                    _write_yaml_atomic(directory / _STATE_FILENAME, observer.state)
                    # The report is written before the last usage lands; same
                    # reconciliation as the single-harness orchestrator.
                    report_path = directory / _REPORT_FILENAME
                    if report_path.is_file():
                        report = _read_yaml(report_path)
                        report["usage"] = observer.state.get("usage")
                        report["model_calls_path"] = observer.state.get("model_calls_path", "")
                        report["status"] = observer.state.get("status", report.get("status"))
                        _write_yaml_atomic(report_path, report)
                if cancelled or failed:
                    try:
                        await emit(on_event, EventStatus(status="terminated" if cancelled else "failed"))
                    except Exception:  # noqa: BLE001 - delivery must not mask the original error
                        pass

    # -- one Wallace run ----------------------------------------------------------

    async def _run(
        self,
        request: BranchEngineRequest,
        *,
        on_event: OnEvent | None = None,
    ) -> BranchEngineResult:
        source_refs = str(Path(request.harness_refs_path).expanduser().resolve())
        _validate_single_harness_refs(source_refs)
        # Imported here: the proposer package still imports single-harness code.
        # A seed that no candidate could be stops the run before anything else is done.  Its checks are the
        # candidates': an injected proposer's ``agent_proposer.unsafe_code`` applies to them.
        from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import check_options  # noqa: PLC0415
        from library.algorithms.wallace.operators._shared.wallace.proposer_core.surfaces import check_seed  # noqa: PLC0415

        agent_config = getattr(self._injected_proposer, "agent_config", None)
        await asyncio.to_thread(check_seed, source_refs, **check_options(agent_config))
        output_dir = Path(request.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        state_path = output_dir / _STATE_FILENAME
        report_path = output_dir / _REPORT_FILENAME

        tasks = load_cases([str(Path(path).expanduser().resolve()) for path in request.dataset_files])
        dataset = _dataset_artifact(request, tasks)
        index = TaskIndex(str(task["case_id"]) for task in tasks)
        tasks_by_id = {str(task["case_id"]): task for task in tasks}
        held_out_by_id = load_held_out_tasks(request.held_out_dataset_files, tasks_by_id)

        state = _load_or_create_state(
            state_path=state_path,
            resume=request.resume,
            fingerprint=_request_fingerprint(
                request, source_refs, branching=self.branching, task_backend=self.task_backend.task_backend
            ),
            source_harness_refs_path=source_refs,
            dataset=dataset,
        )
        # "task_id" is the shared usage ledger's key for the run's own id (openjiuwen/rsi/usage.py).
        state["task_id"] = request.rsi_task_id or str(state.get("task_id", "") or "")
        max_draws = self.branching.max_draws if request.max_draws is None else request.max_draws
        state["max_iteration"] = max_draws
        await bind_model_usage(state, output_dir)
        if request.resume and state.get("status") == "completed":
            # A finished run is a record, not a run to continue: re-running the
            # held-out check would spend its whole episode bill a second time.
            finished = HarnessTree(index, self.branching)
            finished.restore(state.get("tree") or {})
            return _result_from_state(state, finished, state_path=state_path, report_path=report_path)
        state["status"] = "running"
        state["branching"] = asdict(self.branching)
        _write_yaml_atomic(state_path, state)

        ledger = EpisodeLedger()
        if request.resume and isinstance(state.get("episode_ledger"), dict):
            ledger.restore(state["episode_ledger"])
        tree = HarnessTree(index, self.branching)
        # Only the episode runner knows the held-out tasks: the proposer and its
        # evidence are built from ``tasks_by_id`` alone, so no candidate sees them.
        episode_runner = self._build_episode_runner(
            dataset=dataset,
            tasks_by_id={**tasks_by_id, **held_out_by_id},
            rsi_task_id=str(state.get("task_id", "") or ""),
        )
        placer = _Placer(tree, self.branching)
        proposer = self._injected_proposer or self._default_proposer(tasks_by_id)
        evidence = _EvidenceBuilder(
            tasks_by_id=tasks_by_id,
            evaluator_config=self.config.evaluator,
            root=output_dir / "evidence",
        )

        try:
            if request.resume and isinstance(state.get("tree"), dict) and state["tree"].get("nodes"):
                tree.restore(state["tree"])
            else:
                await self._plant_seed(
                    tree=tree,
                    ledger=ledger,
                    episode_runner=episode_runner,
                    source_refs=source_refs,
                    index=index,
                    output_dir=output_dir,
                    on_event=on_event,
                )
            await self._grow(
                tree=tree,
                ledger=ledger,
                max_draws=max_draws,
                placer=placer,
                proposer=proposer,
                episode_runner=episode_runner,
                evidence=evidence,
                index=index,
                output_dir=output_dir,
                on_event=on_event,
                state=state,
                state_path=state_path,
            )
            final = await self._held_out_check(
                tree=tree,
                episode_runner=episode_runner,
                held_out_task_ids=sorted(held_out_by_id),
                output_dir=output_dir,
            )
        finally:
            await episode_runner.close()

        state.pop("final_check", None)  # a state written before the held-out check replaced it
        state["held_out_check"] = final
        state["episode_ledger"] = ledger.to_state()
        state["tree"] = tree.to_state()
        result_node_id = str(final.get("result_node_id", "") or "")
        result_node = tree.nodes_by_id.get(result_node_id) or tree.seed
        state["best_harness_refs_path"] = result_node.harness_refs_path if result_node else source_refs
        state["current_harness_refs_path"] = state["best_harness_refs_path"]
        state["best_score"] = final.get("result_score")
        state["result_node_id"] = result_node_id
        _publish_harness(state=state, output_dir=output_dir)
        state["status"] = "completed"
        _write_yaml_atomic(state_path, state)
        _write_yaml_atomic(report_path, _build_report(state, dataset, tree))
        await emit(on_event, _progress_event(state, tree, total_iterations=max_draws))
        return _result_from_state(state, tree, state_path=state_path, report_path=report_path)

    # -- the draw loop --------------------------------------------------------

    async def _grow(
        self,
        *,
        tree: HarnessTree,
        ledger: EpisodeLedger,
        max_draws: int,
        placer: _Placer,
        proposer: Proposer,
        episode_runner: EpisodeRunner,
        evidence: _EvidenceBuilder,
        index: TaskIndex,
        output_dir: Path,
        on_event: OnEvent | None,
        state: dict[str, Any],
        state_path: Path,
    ) -> None:
        """Grow the tree with up to ``proposal_concurrency`` draws open at once, until growth stops.

        Each turn draws a derived-from node for every free slot, saves the state with the
        open draws in it, starts the new draws, then waits for any one draw to
        finish and places its candidate, or keeps why it was rejected.  So no
        draw waits for another, and each draw sees every candidate placed
        before it was made.  A draw measures into a ledger of its own, merged
        into ``ledger`` when it is resolved: the saved ledger never holds part
        of an open draw, and a resumed run starts each saved open draw again
        with the same id, derived-from node and focus tasks (the agent
        proposer gives back a candidate it had finished, and the episode
        runners finished episodes).

        No new draw is made once ``max_draws`` were made, the episode budget is
        spent (the open draws' episodes included), or ``stall_draw_limit``
        draws in a row added no live node; the open draws still finish, and a
        live node among them ends the stall.  When no node can be drawn, the
        free slots wait for an open draw to finish; with none open, growth stops.
        """
        branching = self.branching
        open_draws: dict[str, _OpenDraw] = {}
        for saved in state.get("open_draws") or []:  # a resumed run first starts its open draws again
            assignment = tree.reissue(
                draw=int(saved["draw"]),
                node_id=str(saved["node_id"]),
                focus_tasks=[str(task_id) for task_id in saved["focus_task_ids"]],
                priority=float(saved["priority"]),
            )
            open_draws[assignment.candidate_id] = _OpenDraw(assignment, saved_episodes=int(saved.get("episodes", 0)))
        draws_made = int(state.get("draws_made", 0) or 0)
        stalled = int(state.get("stalled_draws", 0) or 0)
        results: asyncio.Queue[CandidateResult | RejectedCandidate] = asyncio.Queue()
        resolved: CandidateResult | RejectedCandidate | None = None
        placement: Placement | None = None

        async def produce(draw: _OpenDraw) -> None:
            """One draw's task: propose and measure, then hand exactly one result to the loop.

            Even a cancel hands one over: on a stop the loop no longer reads
            it, and a cancel leaked out of the proposer must not leave the draw
            open forever.
            """
            assignment = draw.assignment
            try:
                produced = await self._produce_candidate(
                    assignment=assignment,
                    proposer=proposer,
                    episode_runner=episode_runner,
                    ledger=draw.ledger,
                    evidence=evidence,
                    index=index,
                    output_dir=output_dir,
                    on_event=on_event,
                )
            except BaseException as exc:  # noqa: BLE001 - one dead draw is not a dead run
                results.put_nowait(
                    RejectedCandidate(
                        candidate_id=assignment.candidate_id,
                        derived_from_id=assignment.node_id,
                        draw=assignment.draw,
                        reason="candidate_production_error",
                        detail=_safe_candidate_error(exc)["message"] or type(exc).__name__,
                    )
                )
                if not isinstance(exc, Exception):
                    raise
                return
            results.put_nowait(produced)

        try:
            while True:
                _raise_if_cancelled()
                spent = ledger.episode_count + sum(draw.episodes for draw in open_draws.values())
                budget = branching.episode_budget
                limit = branching.stall_draw_limit
                while (
                    len(open_draws) < branching.proposal_concurrency
                    and draws_made < max_draws
                    and not (budget and spent >= budget)
                    and not (limit and stalled >= limit)
                ):
                    # One generator per draw, seeded by (run seed, draw number).
                    rng = random.Random(f"{branching.random_seed}:{draws_made + 1}")
                    assignment = tree.draw_node(rng, draw=draws_made + 1)
                    if assignment is None:
                        break  # no node can be drawn now; one may be once an open draw is resolved
                    draws_made += 1
                    open_draws[assignment.candidate_id] = _OpenDraw(assignment)
                # The state changes only here, at once, and is saved before the new draws start: a stop at any
                # point leaves placements, tree, open draws and ledger that agree, and no draw number twice.
                if isinstance(resolved, RejectedCandidate):
                    state["rejected_candidates"].append(resolved.to_state())
                if placement is not None:
                    state["placements"].append(placement.to_state())
                state.update(
                    {
                        "draws_made": draws_made,
                        "stalled_draws": stalled,
                        "open_draws": [
                            {
                                "draw": draw.assignment.draw,
                                "node_id": draw.assignment.node_id,
                                "focus_task_ids": list(draw.assignment.focus_task_ids),
                                "priority": draw.assignment.priority,
                                "episodes": draw.episodes,
                            }
                            for draw in open_draws.values()
                        ],
                        "tree": tree.to_state(),
                        "episode_ledger": ledger.to_state(),
                    }
                )
                _write_yaml_atomic(state_path, state)
                if placement is not None:
                    await emit(on_event, _placement_event(tree, placement))
                await emit(on_event, _progress_event(state, tree, total_iterations=max_draws))
                for draw in open_draws.values():
                    if draw.task is None:
                        draw.task = asyncio.create_task(produce(draw))
                if not open_draws:
                    return
                resolved = await results.get()
                ledger.merge(open_draws.pop(resolved.candidate_id).ledger)
                placement = None
                if isinstance(resolved, CandidateResult) and resolved.placeable:
                    placement = await placer.place(resolved)
                # Before the next draw, so the next priorities count the commit instead.
                tree.resolve_draw(resolved.derived_from_id)
                stalled = 0 if placement is not None and not placement.dead else stalled + 1
                await self.refresh_reference_nodes(tree=tree, ledger=ledger, episode_runner=episode_runner)
        except BaseException:
            started = [draw.task for draw in open_draws.values() if draw.task is not None]
            for task in started:
                task.cancel()
            await asyncio.gather(*started, return_exceptions=True)
            raise

    async def _produce_candidate(
        self,
        *,
        assignment: Draw,
        proposer: Proposer,
        episode_runner: EpisodeRunner,
        ledger: EpisodeLedger,
        evidence: _EvidenceBuilder,
        index: TaskIndex,
        output_dir: Path,
        on_event: OnEvent | None,
    ) -> CandidateResult | RejectedCandidate:
        """Propose one candidate and measure it: its focus tasks ``task_episodes`` times, every other task by triage.

        ``ledger`` is the draw's own: every episode it runs is pooled there.
        """
        _raise_if_cancelled()
        set_usage_node(assignment.node_ref)
        candidate_dir = output_dir / "candidates" / assignment.candidate_id
        assignment = replace(
            assignment,
            eval_ref_path=await evidence.for_harness(
                key=assignment.node_id,
                harness_refs_path=assignment.harness_refs_path,
                episode_eval_ref_paths=assignment.evidence_eval_ref_paths,
            ),
        )
        await emit(
            on_event,
            NodeStageEvent(
                node_ref=assignment.node_ref,
                stage={
                    "id": "propose.candidate",
                    "name": f"Draw {assignment.draw}: writing candidate from {assignment.node_id}",
                    "status": "running",
                    "draw": assignment.draw,
                    "derived_from_id": assignment.node_id,
                    "priority": assignment.priority,
                },
            ),
        )
        with busy("proposal"):
            proposal = await proposer.propose(assignment, output_dir=candidate_dir)
        if not proposal.usable:
            return RejectedCandidate(
                candidate_id=assignment.candidate_id,
                derived_from_id=assignment.node_id,
                draw=assignment.draw,
                reason=f"proposal_{proposal.status}",
                detail=proposal.error,
                member_optimization_ref_path=proposal.member_optimization_ref_path,
            )
        outcomes, kept = await self._measure(
            harness_refs_path=proposal.harness_refs_path,
            episode_runner=episode_runner,
            ledger=ledger,
            index=index,
            episode_dir=candidate_dir / "episodes",
            node_ref=assignment.node_ref,
            purpose="measurement",
            triage=_triage_counts(assignment),
        )
        if outcomes and all(outcome.inconclusive for outcome in outcomes):
            # Every episode errored: nothing was measured, so there is nothing to place (as for the seed).
            return RejectedCandidate(
                candidate_id=assignment.candidate_id,
                derived_from_id=assignment.node_id,
                draw=assignment.draw,
                reason="no_measurement",
                detail=next((outcome.error for outcome in outcomes if outcome.error), ""),
            )
        # A kept count is backed by the runs of the node it came from.  C's own
        # first episodes of that task are not counted, but C's proposer evidence is
        # built from them (``_own_runs``), as from all its own episodes.
        own_refs = {item.eval_ref_path for item in outcomes if item.eval_ref_path and item.task_id not in kept}
        kept_refs = await asyncio.to_thread(eval_refs_of_tasks, assignment.episode_eval_ref_paths, kept)
        eval_refs = tuple(sorted(own_refs.union(kept_refs)))
        await emit(
            on_event,
            NodeStageEvent(
                node_ref=assignment.node_ref,
                stage={
                    "id": "evaluate.candidate",
                    "name": f"Draw {assignment.draw}: {len(outcomes)} episodes measured",
                    "status": "done",
                    "draw": assignment.draw,
                    "episode_count": len(outcomes),
                },
            ),
        )
        own_runs = _own_runs(outcomes)
        # C's own episodes of its focus tasks are digested into the research database before it is placed, whether it
        # will be live or dead: later draws' subagents can then see what the agent did with this change, not only
        # how it scored.  Only a proposer with digesters has the step (``ProposerBase.digest_candidate``).
        digest_candidate = getattr(proposer, "digest_candidate", None)
        if digest_candidate is not None:
            await digest_candidate(
                replace(
                    assignment,
                    node_id=assignment.candidate_id,
                    harness_refs_path=proposal.harness_refs_path,
                    own_eval_ref_paths=own_runs,
                    eval_ref_path="",
                    lineage=None,
                )
            )
        return CandidateResult(
            candidate_id=assignment.candidate_id,
            derived_from_id=assignment.node_id,
            draw=assignment.draw,
            harness_refs_path=proposal.harness_refs_path,
            counts={**ledger.snapshot(proposal.harness_refs_path), **kept},
            eval_ref_paths=eval_refs,
            member_optimization_ref_path=proposal.member_optimization_ref_path,
            analysis_ref_path=proposal.analysis_ref_path,
            episodes=len(outcomes),
            hypothesis=proposal.hypothesis,
            explanation=proposal.explanation,
            focus_task_ids=assignment.focus_task_ids,
            own_eval_ref_paths=own_runs,
        )

    # -- measuring a harness --------------------------------------------------

    async def _measure(
        self,
        *,
        harness_refs_path: str,
        episode_runner: EpisodeRunner,
        ledger: EpisodeLedger,
        index: TaskIndex,
        episode_dir: Path,
        node_ref: str,
        purpose: str,
        triage: Mapping[str, TaskEpisodes] | None = None,
    ) -> tuple[list[EpisodeOutcome], dict[str, TaskEpisodes]]:
        """Run every task ``task_episodes`` times, or triage it; re-run inconclusive episodes.

        ``triage`` holds B's count of each task outside C's focus tasks.  Such a
        task is run up to its first checkpoint of 1, 2, 4, ... runs
        (:func:`triage_checkpoint`).  At each checkpoint C keeps B's count when its
        pass rate is close to B's (:func:`triage_keeps`); otherwise runs are added up
        to the next checkpoint, and at ``task_episodes`` runs C records its own count.

        An inconclusive episode (a sandbox or harness error) is no measurement.
        A task's re-runs and top-ups go out as soon as that task's own episodes
        are back, until it has the runs it needs or has used ``rerun_limit`` extra
        episodes (``task_episodes`` when unset); a task still short keeps the runs it
        has.  Every episode, re-runs included, is pooled into ``ledger``.

        Returns every episode, and the counts of B that triage kept.
        """
        gap_rule = self.branching.gap_rule
        triage = triage or {}
        # Until a triaged task is decided, it needs only the runs of its next checkpoint.
        needed = {
            task_id: triage_checkpoint(triage[task_id], 0, 0, gap_rule) if task_id in triage else gap_rule.task_episodes
            for task_id in index.task_ids
        }
        # Numbered by what was requested, not by what came back: a lost outcome
        # must not make a re-run reuse a run index (and its output directory).
        sent = dict.fromkeys(index.task_ids, 0)
        kept: dict[str, TaskEpisodes] = {}
        outcomes: list[EpisodeOutcome] = []

        extra = gap_rule.task_episodes if self.branching.rerun_limit is None else self.branching.rerun_limit

        def missing(task_id: str, tally: TaskEpisodes) -> int:
            """Runs still to request: those not measured yet, within ``extra`` extra episodes."""
            return min(needed[task_id] - tally.episodes, needed[task_id] + extra - sent[task_id])

        async def measure_task(task_id: str) -> None:
            """One task's episodes: its next batch goes out as soon as its own last batch is back."""
            while True:
                tally = ledger.snapshot(harness_refs_path).get(task_id, TaskEpisodes(task_id=task_id))
                count = missing(task_id, tally)
                if count <= 0 and needed[task_id] < gap_rule.task_episodes:
                    # A triaged task's checkpoint runs are in (or out of re-runs): judge it there.
                    checkpoint = needed[task_id]
                    if triage_keeps(triage[task_id], tally.passes, checkpoint, gap_rule):
                        kept[task_id] = triage[task_id]
                        return
                    needed[task_id] = triage_checkpoint(triage[task_id], tally.passes, checkpoint, gap_rule)
                    continue
                if count <= 0:
                    return
                requests = [
                    EpisodeRequest(
                        harness_refs_path=harness_refs_path,
                        task_id=task_id,
                        run_index=sent[task_id] + offset,
                        output_dir=str(episode_dir / task_id),
                        node_ref=node_ref,
                        purpose=purpose,
                    )
                    for offset in range(1, count + 1)
                ]
                sent[task_id] += count
                more = await episode_runner.run(requests)
                ledger.pool(more)
                outcomes.extend(more)

        _raise_if_cancelled()  # here, on the draw's own task: a stop swallowed by a tool must not start episodes
        # In index order: each task submits its first batch before it first waits, so the
        # first episodes reach the pool in the same order as one list of all tasks would.
        measuring = [asyncio.create_task(measure_task(task_id)) for task_id in index.task_ids]
        try:
            await asyncio.gather(*measuring)
        except BaseException:
            for task in measuring:
                task.cancel()
            await asyncio.gather(*measuring, return_exceptions=True)
            raise
        return outcomes, kept

    # -- seed, references, held-out check ------------------------------------

    async def _plant_seed(
        self,
        *,
        tree: HarnessTree,
        ledger: EpisodeLedger,
        episode_runner: EpisodeRunner,
        source_refs: str,
        index: TaskIndex,
        output_dir: Path,
        on_event: OnEvent | None,
    ) -> _Node:
        """Measure the seed ``task_episodes`` times per task and attach it under the Blank root."""
        set_usage_node(_SEED_ID)
        outcomes, _ = await self._measure(
            harness_refs_path=source_refs,
            episode_runner=episode_runner,
            ledger=ledger,
            index=index,
            episode_dir=output_dir / "episodes" / "seed",
            node_ref=_SEED_ID,
            purpose="seed",
        )
        if outcomes and all(outcome.inconclusive for outcome in outcomes):
            # Every episode errored (a sandbox or harness error): the seed does not run on the benchmark at all.
            errors = sorted({outcome.error for outcome in outcomes if outcome.error})
            raise RuntimeError(f"the seed harness ran no task to the end: {'; '.join(errors[:3]) or 'no error given'}")
        counts = ledger.snapshot(source_refs)
        pass_mask = stored_pass_mask(counts, index, self.branching.gap_rule)
        seed = tree.plant_seed(
            source_refs,
            pass_mask,
            eval_ref_paths=tuple(sorted({outcome.eval_ref_path for outcome in outcomes if outcome.eval_ref_path})),
            commit=Commit.freeze(
                node_id=_SEED_ID,
                parent_id=tree.blank_root.node_id,
                harness_refs_path=source_refs,
                pass_task_ids=index.task_ids_of(pass_mask),
                counts=counts,
            ),
            own_eval_ref_paths=_own_runs(outcomes),
        )
        await emit(on_event, _seed_event(tree, seed))
        return seed

    async def refresh_reference_nodes(
        self,
        *,
        tree: HarnessTree,
        ledger: EpisodeLedger,
        episode_runner: EpisodeRunner,
    ) -> list[EpisodeOutcome]:
        """Placeholder, kept on purpose.  Does nothing."""
        return []

    async def _held_out_check(
        self,
        *,
        tree: HarnessTree,
        episode_runner: EpisodeRunner,
        held_out_task_ids: Sequence[str],
        output_dir: Path,
    ) -> dict[str, Any]:
        """Pick stage 1's single result from the seed and the top K nodes (``ingredient/held_out.py``).

        The seed and the ``held_out_top_k`` largest pass sets run every held-out
        task ``held_out_episodes`` times, all as one batch so they meet the same
        server conditions; no training task is run again.  The result is the
        largest gain over the seed, the training and held-out gains weighted by
        ``held_out_training_weight`` (:func:`pick_held_out_result`); no gate.  Episodes lost to a dead pool end the
        run as failed, so that a resume measures them instead of a result being
        picked without them.  This never writes to a pass set or to the run
        ledger.
        """
        if tree.seed is None:
            return {"status": "no_seed", "result_node_id": "", "result_score": None}
        seed, contenders = held_out_entrants(tree, self.branching.held_out_top_k)
        entrants = [seed, *contenders]
        task_episodes = self.branching.held_out_episodes
        requests = held_out_requests(entrants, held_out_task_ids, task_episodes=task_episodes, output_dir=output_dir)
        outcomes: list[EpisodeOutcome] = []
        if requests:
            set_usage_node(HELD_OUT_NODE_REF)
            outcomes = await episode_runner.run(requests)
        if any(outcome.status == "lost" for outcome in outcomes):
            raise RuntimeError("the held-out check lost episodes to a dead worker pool; resume the run to finish it")
        return pick_held_out_result(
            seed,
            contenders,
            tally_held_out(entrants, outcomes),
            held_out_task_ids=held_out_task_ids,
            task_episodes=task_episodes,
            episodes=len(outcomes),
            training_weight=self.branching.held_out_training_weight,
        )

    # -- plumbing -------------------------------------------------------------

    def _default_proposer(self, tasks_by_id: dict[str, dict[str, Any]]) -> Proposer:
        """The agent proposer, with the member optimizer's model, default settings and no digesters.

        ``run_wallace.py`` builds a configured one (YAML blocks, digesters, database) and injects it.
        """
        # Imported here: the proposer package still imports single-harness code.
        from library.algorithms.wallace.operators._shared.wallace.agent_proposer import AgentProposer  # noqa: PLC0415
        from library.algorithms.wallace.operators._shared.wallace.proposer_core.config import (  # noqa: PLC0415
            AgentProposerConfig,
        )
        from library.algorithms.wallace.operators._shared.wallace.subagent_core.config import (  # noqa: PLC0415
            ResearchSubagentConfig,
        )

        return AgentProposer(
            agent_config=AgentProposerConfig(model_config_ref=self.config.member_optimizer.model_config_ref),
            research_config=ResearchSubagentConfig(),
            tasks_by_id=tasks_by_id,
        )

    def _build_episode_runner(
        self,
        *,
        dataset: DatasetArtifact,
        tasks_by_id: dict[str, dict[str, Any]],
        rsi_task_id: str,
    ) -> EpisodeRunner:
        if self._injected_episode_runner is not None:
            return self._injected_episode_runner
        return self.task_backend.build(dataset=dataset, tasks_by_id=tasks_by_id, rsi_task_id=rsi_task_id)


## -- Merge engine (Stage 2)


class MergeEngine:
    """Stage 2: Placeholder for now"""

    def __init__(self) -> None:
        raise NotImplementedError(
            "stage 2 needs algorithm X; stage 1's leaves are available as BranchEngineResult.leaf_harness_refs_paths"
        )


# Importable from here as before, although most of these now live in ``ingredient``.
__all__ = [
    "BranchEngineRequest",
    "BranchEngineResult",
    "BranchTreeEngine",
    "BranchingConfig",
    "CandidateResult",
    "Comparison",
    "EpisodeOutcome",
    "EpisodeRequest",
    "EpisodeRunner",
    "EpisodeWorkerConfig",
    "GapRuleConfig",
    "HarnessTree",
    "InProcessEpisodeRunner",
    "MergeEngine",
    "Draw",
    "Placement",
    "ProcessPoolEpisodeRunner",
    "Proposal",
    "Proposer",
    "RejectedCandidate",
    "ScriptedEpisodeRunner",
    "TaskBackend",
    "TaskBackendSelector",
    "TaskIndex",
    "TaskEpisodes",
    "classify_task",
    "load_branching_config",
    "materialize_evidence",
    "stored_pass_mask",
]
