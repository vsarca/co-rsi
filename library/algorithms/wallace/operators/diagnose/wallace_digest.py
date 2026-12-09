# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's Diagnose: the digests of a node's episodes, and the draw's hypothesis.

A Wallace draw starts from its derived-from node B: Wallace's digesters turn the first failed episode of each focus
task into a digest (and up to two passed episodes into digests for the research database), and one call writes the
hypothesis about what B gets wrong.  This is that part of a draw (``ProposerBase.propose`` before ``_propose``); the
agent proposer, which writes the candidate from it, is the Optimize (``wallace_agent_proposer``).

Called with ``mode: candidate``, it digests a measured candidate's own episodes for the research database instead,
as Wallace does before it places the candidate (``ProposerBase.digest_candidate``): later draws' research subagents
read what the agent did with the change.

Every digest it saves goes into the orchestrator's research database at once (``corsi.run_state``), visible to the
other draws' calls as they run; the report's plan returns them too, so a resumed run rebuilds the database.

Inputs, from the Wallace orchestrator (``ctx.inputs["wallace"]``): the draw (``draw``, ``node_id``,
``focus_task_ids``, ``priority``) and the episodes to digest (``evidence``: node id -> ``snapshot`` and its
``episodes`` as ``[evaluation id, run id]``).  The plan (format ``wallace.v1``) holds ``digests`` (task id -> the
proposer's digest), ``hypothesis``, the draw's ``record`` so far and the database ``rows`` saved.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from corsi.contracts.interfaces import DiagnoseOperator
from corsi.contracts.models import DiagnosisReport
from corsi.substrate.configuration import fields
from library.algorithms.wallace.operators._shared.wallace.corsi.call import WallaceCall, candidate_draw
from library.algorithms.wallace.operators._shared.wallace.proposer_core.records import _RECORD_VERSION  # noqa: PLC2701

PLAN_FORMAT = "wallace.v1"


class WallaceDigest(DiagnoseOperator):
    provided_plan_formats = (PLAN_FORMAT,)
    required_capabilities = ("model",)

    @classmethod
    def normalize_config(cls, config, *, base_dir):  # noqa: ARG003 - Wallace's settings are the orchestrator's
        return fields(config, {})

    def diagnose(self, parent, rollout, ctx):  # noqa: ARG002 - the episodes come by id, through the run state
        spec = dict(ctx.inputs["wallace"])
        plan = asyncio.run(_diagnose(spec, ctx))
        ctx.record("wallace-digests", dict(mode=spec["mode"], digests=plan["digests"]))
        if spec["mode"] == "candidate":
            summary = f"Digested candidate {spec['candidate_id']}'s own episodes for the research database."
        else:
            summary = plan["hypothesis"] or "No hypothesis: no focus task has a digest."
        return DiagnosisReport(
            parent_snapshot_id=parent.snapshot_id, summary=summary, plan=json.dumps(plan, ensure_ascii=False)
        )


async def _diagnose(spec: dict[str, Any], ctx: Any) -> dict[str, Any]:
    call = WallaceCall(ctx)
    try:
        draw = await asyncio.to_thread(call.draw, spec)
        episodes = await asyncio.to_thread(call.episodes, spec["evidence"])
        swarm = call.swarm(episodes)
        proposer = call.proposer(swarm)
        digests, hypothesis = {}, ""
        record: dict[str, Any] = {}
        if spec["mode"] == "candidate":
            harness = await asyncio.to_thread(call.mirror.harness, spec["evidence"][spec["candidate_id"]]["snapshot"])
            await proposer.digest_candidate(
                candidate_draw(draw, candidate_id=spec["candidate_id"], harness_refs_path=harness, own=())
            )
        else:
            # As ProposerBase.propose begins a draw's record.
            record = {
                "version": _RECORD_VERSION,
                "candidate_id": draw.candidate_id,
                "derived_from_id": draw.node_id,
                "derived_from_harness_refs_path": draw.harness_refs_path,
                "model_config_ref": call.agent_config.model_config_ref,
            }
            digests = await proposer.draw_digests(draw, record)
            hypothesis = await proposer.notes.hypothesis(
                draw,
                digests,
                folder=call.candidate_dir(draw) / "proposer",
                record=record,
                wrapper=proposer.task_wrapper,
            )
        return dict(
            format=PLAN_FORMAT,
            mode=spec["mode"],
            digests=digests,
            hypothesis=hypothesis,
            record=json.loads(json.dumps(record, default=str)),
            rows=call.db.rows,
        )
    finally:
        call.close()
