# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Marker files that say what a run is doing right now, for ``scripts/rsi/wallace/monitor.py``.

While a candidate is being written or an episode runs, one empty file named
``<kind>.<pid>.<number>`` lies in the folder ``$WALLACE_BUSY_DIR``.  The monitor
counts the files of the run's live processes.  Without the variable nothing is
written; ``run_wallace.py`` sets it, and the episode worker processes inherit it.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

BUSY_DIR_ENV = "WALLACE_BUSY_DIR"

# With the pid, a name no other marker has: each file is made and removed by one owner, and only read by others.
_numbers = itertools.count()


@contextmanager
def busy(kind: str) -> Iterator[None]:
    """Keep a marker file of ``kind`` ("proposal" or "episode") for as long as the block runs."""
    folder = os.environ.get(BUSY_DIR_ENV)
    if not folder:
        yield
        return
    marker = Path(folder, f"{kind}.{os.getpid()}.{next(_numbers)}")
    with suppress(OSError):  # the graph must never cost a measurement
        marker.touch()
    try:
        yield
    finally:
        with suppress(OSError):
            marker.unlink()
