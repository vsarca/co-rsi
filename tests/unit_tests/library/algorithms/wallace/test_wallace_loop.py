# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Wallace's loop check: the run's draws and episodes go out at once, so ``loop.concurrency`` has to hold them."""

import pytest

from library.algorithms.wallace.config import normalize_config, validate_loop


def _config(**branching):
    return normalize_config(dict(metric="score", branching=branching))


def test_the_loop_holds_the_draws_and_the_episodes():
    config = _config(proposal_concurrency=2, episode_workers=3)
    validate_loop(config, dict(concurrency=dict(max_operator_calls=5, max_active_workers=3)))
    validate_loop(config, dict(concurrency=dict(max_operator_calls=9, max_active_workers=9)))


@pytest.mark.parametrize(
    "loop",
    [
        {},
        dict(concurrency={}),
        dict(concurrency=dict(max_operator_calls=4, max_active_workers=3)),
        dict(concurrency=dict(max_operator_calls=5, max_active_workers=2)),
    ],
    ids=["serial-by-default", "serial", "too-few-calls", "too-few-workers"],
)
def test_a_loop_that_cannot_hold_them_is_refused(loop):
    with pytest.raises(ValueError, match="2 draws and 3 episodes"):
        validate_loop(_config(proposal_concurrency=2, episode_workers=3), loop)


def test_one_draw_and_one_episode_run_on_the_default_loop():
    validate_loop(_config(proposal_concurrency=1, episode_workers=1), {})


def test_episodes_per_core_count_as_one_episode():
    """``episode_workers: 0`` is the machine's cores: the check asks for one, and says to name a number."""
    validate_loop(_config(proposal_concurrency=1, episode_workers=0), {})
    with pytest.raises(ValueError, match="one episode per core"):
        validate_loop(_config(proposal_concurrency=2, episode_workers=0), {})
