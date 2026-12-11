# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""ctx.run_state from several threads of one step: each request its own answer, none left behind."""

import threading
import time

from corsi.kernel.execution.run_state import RunStateService, WorkerRunState


def test_concurrent_requests_of_one_step_each_get_their_own_answer(tmp_path):
    worker = WorkerRunState(tmp_path, time.time() + 30)
    service = RunStateService(lambda request: dict(echo=request["n"]))
    stop = threading.Event()

    def coordinator():
        while not stop.is_set():
            service(tmp_path)
            time.sleep(0.005)

    answers = {}

    def ask(n):
        answers[n] = worker(dict(n=n))["echo"]

    ticking = threading.Thread(target=coordinator)
    ticking.start()
    try:
        askers = [threading.Thread(target=ask, args=(n,)) for n in range(16)]
        for thread in askers:
            thread.start()
        for thread in askers:
            thread.join()
    finally:
        stop.set()
        ticking.join()

    assert answers == {n: n for n in range(16)}
    assert list((tmp_path / "run-state").iterdir()) == [], "Each request and answer is removed once read"
