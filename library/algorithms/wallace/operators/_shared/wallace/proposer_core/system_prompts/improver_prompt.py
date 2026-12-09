# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The fixed pieces of the user messages every proposer call shares: the harness, results and lineage blocks.

The ``proposer_core`` modules ``prompt`` and ``lineage`` fill their ``{name}`` fields with ``str.format``
(``proposer_core/helper.py`` fills ``CUT_MARKER``) and add the tags and the run data; nothing here reads a file
or a node.  The agent proposer and the hypothesis and explanation calls show these blocks; the agent proposer's
own texts are in ``agent_prompt.py``, the hypothesis and explanation calls' in ``hypothesis_prompt.py`` and
``explanation_prompt.py``.

Its agent-facing text uses prompt language, whose words can differ from the code's: see
``wallace_harness/PROMPT_TERMS.md``.
"""

from __future__ import annotations

### --- Blocks of the user messages

#: Header of a harness block.  Fields: ``label`` (one of the two below) and ``node_id``.
HARNESS_HEADER = "## {label} (node {node_id})"
PARENT_HARNESS_LABEL = "Parent harness"
SEED_HARNESS_LABEL = "Lineage root harness"
#: Field: ``count``.
PROMPT_SECTIONS_HEADER = "### Prompt sections ({count})"
#: Field: ``count``.
SKILLS_HEADER = "### Skills ({count})"
#: Field: ``count``.
TOOLS_HEADER = "### Tools ({count})"
#: Field: ``count``.
RAILS_HEADER = "### Rails ({count})"
#: Shown under an empty prompt-section or skill list.
NONE_LISTED = "(none)"
#: In place of a skill file that is not text.  Field: ``size`` (bytes).
SKILL_FILE_NOT_TEXT = "(not text, {size} bytes: it cannot be shown or edited)"
#: In place of a skill file past the skill's room in the prompt.  Field: ``chars``.
SKILL_FILE_NOT_SHOWN = "({chars} characters, not shown here: read it with your read tool)"

PARENT_RESULTS_HEADER = """\
## Parent results
The counts were fixed when the parent was placed. Some are its own parent's: where a task's first one or two \
episodes agreed with its parent's count, that count was kept."""

LINEAGE_HEADER = """\
## Lineage
The parent's lineage, oldest first and the parent last. Each block holds the node's results on the tasks it lists \
and, except for the seed, what made it: the hypothesis its draw started from (claims about what was wrong with its \
parent, which is not always the node above it here), its explanation (how its change tried to fix that, and why), \
and the diff of the changed files against the node above it."""

#: One task of one node, after its task id: its frozen run counts.  Fields: ``passes`` and ``episodes``.
EPISODE_COUNT = "passed {passes} of {episodes} episodes"
#: ... or this, for a task the node has no tested episode of.
NO_EPISODES = "no result (not run, or every episode ended in an error)"

#: Shown in a change block whose diff is empty.
NO_DIFF = "(no diff recorded)"
#: Shown in the change block of a lineage root, which has no parent to diff against.
ROOT_NO_DIFF = "(a lineage root: no node above it to diff against)"

#: Put after the lineage header when the oldest ancestors did not fit.  Fields: ``count`` and ``nodes``.
LINEAGE_TRIMMED = """\
## Lineage trimmed
The {count} oldest nodes of the lineage ({nodes}) did not fit in the prompt and are left out. The lineage below \
starts at a later node."""

#: Put where text was cut to fit.  Field: ``omitted``, the characters cut.
CUT_MARKER = "\n...[{omitted} characters cut]...\n"
