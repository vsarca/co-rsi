# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run state an orchestrator owns, read and updated by Optimize and Diagnose while they run.

Some methods keep run-wide state that their steps share while it changes: a
research database that one step's agent reads while another step adds to it.
The orchestrator owns that state and passes ``run_state=`` to ``runtime.call``:
a handler taking one JSON request and returning one JSON answer. The step
reaches it as ``ctx.run_state(request)``; the handler may read the state or
update it, and the step waits for the answer, so an update is visible to every
request answered after it.

Requests and answers are files in the execution directory, like history and
probe requests, and the coordinator answers pending requests on each tick.
They are not part of the call's identity and are never replayed: a call reused
on resume sends none, and a call executed again sends them again. So state the
run must keep across a resume has to be rebuildable from committed results; a
step that updates run state should also return those updates in its result,
and the orchestrator applies them again when it replays that result.
"""

import json
import threading
import time
from pathlib import Path


class RunStateService:
    """Answer an execution's pending run-state requests with the orchestrator's handler."""

    def __init__(self, handler):
        if not callable(handler):
            raise TypeError("run_state must be callable")
        self.handler = handler

    def __call__(self, directory):
        from corsi.kernel.execution.supervisor import publish, read

        for path in sorted((Path(directory) / "run-state").glob("*.request.json")):
            response = path.with_name(path.name.replace(".request.json", ".response.json"))
            if response.exists():
                continue
            try:
                request = read(path)
            except FileNotFoundError:  # answered, read and removed by the step since the listing
                continue
            try:
                value = self.handler(request)
                if not isinstance(value, dict):
                    raise TypeError("Run-state answers must be JSON objects")
                value = json.loads(json.dumps(value, allow_nan=False))
            except Exception as exc:  # noqa: BLE001 - the step sees the failure, the run goes on
                value = dict(error=f"{type(exc).__name__}: {exc}")
            publish(response, value)


class WorkerRunState:
    """``ctx.run_state`` inside the worker: send one request and wait for its answer.

    Safe to call from several threads at once (a step's concurrent agents): each
    request gets its own number. A request and its answer are removed once the
    answer is read, so the coordinator's scan stays as short as the open requests.
    """

    def __init__(self, directory, deadline):
        self.directory = Path(directory) / "run-state"
        self.directory.mkdir(exist_ok=True)
        self.deadline = deadline
        self.sequence = 0
        self._lock = threading.Lock()

    def __call__(self, request):
        from corsi.kernel.execution.supervisor import publish, read

        if not isinstance(request, dict):
            raise TypeError("A run-state request is a JSON object")
        with self._lock:
            self.sequence += 1
            number = self.sequence
        path = self.directory / f"{number:08d}.request.json"
        response = self.directory / f"{number:08d}.response.json"
        publish(path, json.loads(json.dumps(request, allow_nan=False)))
        while not response.exists():
            if time.time() >= self.deadline:
                raise TimeoutError("Run-state request stage deadline expired")
            time.sleep(0.02)
        answer = read(response)
        path.unlink(missing_ok=True)
        response.unlink(missing_ok=True)
        return answer
