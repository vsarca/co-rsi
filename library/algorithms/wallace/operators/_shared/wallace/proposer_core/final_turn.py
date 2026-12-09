# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""``FinalTurnRail``: "Turn X of Y" before every turn, then a countdown with a wrap-up warning, and a last turn
with no tools."""

from __future__ import annotations

from openjiuwen.core.foundation.llm import UserMessage
from openjiuwen.core.single_agent.rail.base import AgentCallbackContext, AgentRail

_TURN_KEY = "_wallace_model_turn"
#: The ReAct iteration of the last counted turn, so a second model call on it is not a new turn.
_ITERATION_KEY = "_wallace_model_turn_iteration"

#: Added before every model turn until the countdown starts.  Fields: ``turn`` and ``max_iterations``.
TURN_NOTE = "Turn {turn} of {max_iterations}."
#: Added instead from the countdown's first turn on, while two or more turns with tools are left.
#: Field: ``turns_left`` (the turns with tools left, this one included).
COUNTDOWN_NOTE = "{turns_left} turns with tools left, this one included."
#: Added instead on the last turn with tools.
LAST_TOOL_TURN_NOTE = "This is your last turn with tools."


def system_reminder(text: str) -> str:
    """``text`` as a note from the harness rather than a user turn.

    Context compaction keeps the last real user message (the agent's request) and its round
    whole; user messages that start with ``<system-reminder>`` are internal and do not count.
    """
    return f"<system-reminder>\n{text}\n</system-reminder>"


class FinalTurnRail(AgentRail):
    """Show the turn count, count down the last ``warning_turns`` turns with tools, and end with a tool-less turn.

    - Every model turn before the countdown gets ``TURN_NOTE`` ("Turn X of Y").
    - From model turn ``max_iterations - warning_turns`` on, when ``warning_turns`` turns with tools
      are left (this one included), each turn with tools gets ``COUNTDOWN_NOTE`` ("N turns with tools
      left") instead, and the last of them ``LAST_TOOL_TURN_NOTE``.  ``warning``, when given, follows
      the countdown's first note, once.  ``warning_turns`` 0: no countdown and no warning.
    - On model turn ``max_iterations``, the tools are taken away and ``note``, which asks for the
      final reply, is the turn's only note.
    """

    def __init__(self, max_iterations: int, note: str, *, warning_turns: int = 0, warning: str = "") -> None:
        self._max_iterations = max_iterations
        self._note = note
        self._countdown_turn = _countdown_turn(max_iterations, warning_turns)
        self._warning = warning

    def set_limits(self, max_iterations: int, *, warning_turns: int = 0, note: str | None = None) -> None:
        """Change the turn limit, the warning and, when ``note`` is given, the last-turn note for the agent's next run.

        A run on the same session starts counting at turn 1 again, so a later run (a repair
        round) can have a smaller budget, and ask for a different final reply, than the first.
        Call it between runs, not during one.
        """
        self._max_iterations = max_iterations
        if note is not None:
            self._note = note
        self._countdown_turn = _countdown_turn(max_iterations, warning_turns)

    async def before_model_call(self, ctx: AgentCallbackContext) -> None:
        iteration = int(getattr(ctx.inputs, "react_iteration", 0) or 0)
        # A retry of the same model call: the same turn, already counted and noted.  Either a
        # rail asked for it (``WallaceAnomalyRail``: ``retry_attempt`` > 0), or the context was
        # compacted after the provider rejected it as too long, which runs the rails again
        # with ``retry_attempt`` 0 but on the same ReAct iteration.
        repeat = ctx.retry_attempt > 0 or (iteration > 0 and ctx.extra.get(_ITERATION_KEY) == iteration)
        if repeat:
            # The last turn stays without tools.
            if int(ctx.extra.get(_TURN_KEY, 0)) >= self._max_iterations:
                ctx.inputs.tools = None
            return
        ctx.extra[_ITERATION_KEY] = iteration
        turn = int(ctx.extra.get(_TURN_KEY, 0)) + 1
        ctx.extra[_TURN_KEY] = turn
        turns_left = self._max_iterations - turn
        if turns_left <= 0:
            ctx.inputs.tools = None
            text = self._note
        elif self._countdown_turn and turn >= self._countdown_turn:
            text = COUNTDOWN_NOTE.format(turns_left=turns_left) if turns_left > 1 else LAST_TOOL_TURN_NOTE
            if turn == self._countdown_turn and self._warning:
                text = f"{text}\n{self._warning}"
        else:
            text = TURN_NOTE.format(turn=turn, max_iterations=self._max_iterations)
        # The model window is rebuilt after rails; modifying its preview loses the note.
        await ctx.context.add_messages(UserMessage(content=system_reminder(text)))


def _countdown_turn(max_iterations: int, warning_turns: int) -> int:
    """The first turn of the countdown: the turn with ``warning_turns`` turns with tools left; 0 for none.

    Never before turn 1, so a budget smaller than the warning counts down from its first turn.
    """
    return max(1, max_iterations - warning_turns) if warning_turns > 0 else 0
