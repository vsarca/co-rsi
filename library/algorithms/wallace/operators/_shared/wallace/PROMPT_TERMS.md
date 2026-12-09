# Prompt terms

Wallace has two vocabularies, and this file maps one to the other.

## The rule

- **Code language** is for us, the developers. It is precise. It is used in code, docstrings, comments and docs,
  and its terms are defined in `proposer_core/README.md` (Terms).
- **Prompt language** is for the agents: the proposer and its research subagents. They have little
  understanding of Wallace and little context. Their text must be easy to understand and must never confuse,
  which does not mean precise or complete. Use the word that is natural to that agent, even where it differs from
  the code's term or simplifies what Wallace does. Never pick a prompt word because it is the code's term.

Prompt language covers every text an agent reads:
- its system prompt;
- its user message's blocks, such as the search tree, the lineage, the database overview and the surface
  history;
- its tool descriptions and replies;
- its turn notes;
- the digests and summaries;
- the research database's schema comments.

That text lives in `proposer_core/system_prompts/`, `proposer_core/` (`search_tree.py`, `lineage.py`,
`prompt.py`, `edit_tools.py`, `final_turn.py`), `subagent_core/` and `digester_core/` (`cleaner.py`,
`digesters.py`, `database.py`).

Only decided terms are listed. Where a code term is not listed, the prompts may use it as it is.

## Terms

| Code term | Prompt term | Why |
|---|---|---|
| derived-from node (B): the node a draw started from; `derived_from_id`, `derivedFromNodeID` | **parent**: this draw's node is "the parent", and another node's is "its parent". | The candidate starts as a copy of it, so "parent" is the natural word for it. |
| tree parent: the node a node is placed under | **"the node above it"**, or "placed under"; never "parent". | "Parent" already means the node a draw started from. |
| derived-from children, derived-from siblings; tree children and siblings | **child**: a node made from this one; **sibling**: a node with the same parent. Tree children and siblings are not named. | The family words follow "parent", as a reader expects. |
| ancestors: the nodes above a node in the tree | **"the nodes above it"**; never "ancestors". | Next to "parent", "ancestor" reads as a parent's parent. |
| measured | **tested** | The plainer word, and the one the prompts already use. |
| episode: one run of the target agent on one task | **episode**, as in the code; never "run". Defined where the prompts explain how a node's scores and digests come from its episodes. | One word for it everywhere, matching the research database's names (`FailedEpisodeDigests`, `episodeID`, …). "Run" stays a verb. |
| target agent; its role name "solver" | **the agent**. "Solver" is never shown: not in check names, not in digest notes. | The proposer and the researcher are "you", so no other agent needs telling apart. "Solver" is never explained to them. |
| change (a node's whole set), item change (one item's), edit (one edit-tool call) | **change** for both a node's whole set and one item's change; "edit" as plain English. | Deliberately vague: the context always tells which, and one short word reads better than two precise ones. |
| proposer session: the proposer's own work on one draw | Never "run". | The proposer does not need a name for its own session, and "run" would read as an episode. |
| Wallace run: one end-to-end execution of Wallace | Never named. | No agent needs it, and "run" would read as an episode. |
| an episode's files: the trajectory (`tr/solver.jsonl`, written by the recorder), the command log, `result.json` | **the agent's message record**, **the command record**, **the outcome record** (or "kept with the outcome"). | The agents never see these files; digest notes say what is missing in plain words. |
| host: the framework that runs the agent and calls its rails | Never named: a rule about it states the fact without saying who is behind it. | The proposer needs the rules, not who enforces them. |
| runtime surface: the solver's own loop, `runtime/<module>.py` (`surfaces.RUNTIME_SURFACE`), when `agent_proposer.surfaces` has it | **runtime**: the surface; **runtime module**: one item, named by its module name; "the agent's own loop" for what they are. | Named like the other surfaces, by what the proposer edits. "Loop" says what the files do without naming the framework that runs them. |
