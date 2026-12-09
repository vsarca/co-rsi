# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A small world for the Wallace orchestrator: a harness is a level, and task ``t<K>`` passes at level K or more.

The Target answers with the snapshot's ``level.txt``; the Benchmark scores 1 when the level reaches the task's
number.  The test Diagnose and Optimize stand in for Wallace's own (digests and the agent proposer) on the same run
state: the Diagnose saves a digest of each focus task in the research database, the Optimize raises the level (by one
in draws 1 and 2, by two later) and claims its content with the run-wide duplicate rule.

Run as a module (``python -m tests.support.wallace_search <recipe> <run dir> <n>``), it starts the recipe's run and
kills its process once the run has committed ``n`` search decisions.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

from corsi.contracts.models import DiagnosisReport
from corsi.substrate.configuration import fields
from corsi.substrate.storage.snapshot_store import FileRules, SnapshotStore
from tests.support.recipe_components import Benchmark as BaseBenchmark
from tests.support.recipe_components import Target as BaseTarget

TRAIN = ("t1", "t2", "t3", "t4")
HELD_OUT = ("v2", "v3")


class Benchmark(BaseBenchmark):
    @classmethod
    def prepare(cls, config, context):
        result = super().prepare(config, context)
        template = next(task for task in result["tasks"] if task["split"] == "train")
        tasks = [
            dict(
                template,
                task_id=task_id,
                content_id=f"c-{task_id}",
                split=split,
                public_input=dict(prompt=f"Reach level {task_id[1:]}."),
            )
            for split, ids in (("train", TRAIN), ("val", HELD_OUT), ("test", ("x3",)))
            for task_id in ids
        ]
        result["tasks"] = tasks
        return result

    def grade(self, task, output, *, timeout):
        answer = output["payload"]["answer"]
        return dict(scores={"score": int(int(answer) >= int(task.task_id[1:]))}, artifacts=[])


class Target(BaseTarget):
    def execute(self, snapshot_id, task, *, timeout):
        directory = Path(self.runtime["directory"])
        level = SnapshotStore(directory, FileRules(lambda _: True, "test")).load(snapshot_id).files["level.txt"]
        answer = level.content.decode().strip()
        with (directory / "target-calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(snapshot=snapshot_id, task=task.task_id, level=answer)) + "\n")
        return dict(
            status="completed",
            output=dict(task_prompt=f"Reach level {task.task_id[1:]}.", answer=answer, trace=[], error=None),
            elapsed=0.01,
        )


class Diagnose:
    """Digests through the run state, as Wallace's Diagnose saves them; the plan Wallace's Optimize reads."""

    provided_plan_formats = ("wallace.v1",)

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        return fields(config, {})

    def diagnose(self, parent, rollout, ctx):
        spec = ctx.inputs["wallace"]
        settings = ctx.run_state(dict(op="settings"))
        tasks = ctx.run_state(dict(op="tasks"))
        if "metric" not in settings or not tasks["task_ids"]:
            raise AssertionError("The run state serves Wallace's settings and tasks")
        node = spec["candidate_id"] if spec["mode"] == "candidate" else spec["node_id"]
        evaluations = [item for item in spec["evidence"][node]["episodes"]]
        reports = ctx.run_state(dict(op="reports", ids=[evaluation for evaluation, _ in evaluations]))["reports"]
        rows, digests = [], {}
        for task_id in spec["focus_task_ids"]:
            digest = f"{node}/{task_id}: {len(reports)} episodes read"
            row = dict(
                method="put",
                args=[node, task_id, digest],
                kwargs=dict(digest_summary=digest, digest_type="failed", episode_id=""),
            )
            answer = ctx.run_state(dict(op="db", **row))
            if "error" in answer:
                raise AssertionError(answer["error"])
            rows.append(row)
            digests[task_id] = digest
        seen = ctx.run_state(
            dict(op="db", method="query", args=["SELECT COUNT(*) FROM FailedEpisodeDigests;"], kwargs={})
        )["value"]
        plan = dict(
            format="wallace.v1",
            mode=spec["mode"],
            digests=digests,
            hypothesis="The level is too low.",
            record=dict(digests_seen=seen),
            rows=rows,
        )
        return DiagnosisReport(parent_snapshot_id=parent.snapshot_id, summary="digested", plan=json.dumps(plan))


class Optimize:
    """Raise the level, unless another draw already wrote that harness (Wallace's duplicate rule).

    Draws 1 and 2 both start from the seed and raise it by one: one of them is a duplicate.  Later draws raise by two,
    so a later draw writes a new harness whichever node it is drawn from, in whatever order the draws end.
    """

    required_plan_format = "wallace.v1"

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        return fields(config, {})

    def optimize(self, candidate, diagnosis, ctx):
        spec = ctx.inputs["wallace"]
        candidate_id = f"c{spec['draw']:04d}"
        before = candidate.read_bytes("level.txt")
        after = str(int(before.decode().strip()) + (1 if spec["draw"] <= 2 else 2)).encode()
        parent_sha, sha = hashlib.sha256(before).hexdigest(), hashlib.sha256(after).hexdigest()
        ctx.run_state(dict(op="seen_note", sha=parent_sha, owner=spec["node_id"]))
        earlier = ctx.run_state(dict(op="seen_claim", sha=sha, owner=candidate_id))["earlier"]
        plan = json.loads(diagnosis.plan)
        status = "duplicate" if earlier else "success"
        ctx.record("wallace-record", dict(plan["record"], status=status, edits=[]))
        ctx.record(
            "wallace-proposal",
            dict(
                status=status,
                error=f"same harness as {earlier}" if earlier else "",
                hypothesis=plan["hypothesis"],
                explanation="Raised the level by one." if not earlier else "",
                parent_content_sha256=parent_sha,
                content_sha256=sha,
            ),
        )
        if not earlier:
            candidate.write_bytes("level.txt", after)


def run_until_killed(recipe_file, run_dir, decisions):
    """Start the run and end its process (exit 82) right after its ``decisions``-th committed search decision."""
    from corsi.kernel.assembly import create_run
    from corsi.kernel.recipe import load_recipe

    committed = 0
    with create_run(load_recipe(recipe_file), run_dir=Path(run_dir)) as run:
        checkpoint = run._kernel.checkpoint

        def kill_after_the_decision(label):
            nonlocal committed
            checkpoint(label)
            if label == "search:decision-committed":
                committed += 1
                if committed == decisions:
                    os._exit(82)

        run._kernel.checkpoint = kill_after_the_decision
        run.run()


if __name__ == "__main__":
    run_until_killed(sys.argv[1], sys.argv[2], int(sys.argv[3]))
