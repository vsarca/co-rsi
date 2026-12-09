# proposer_core

The proposer writes one candidate per draw. It lives in two places:

- `wallace_harness/agent_proposer.py` holds `AgentProposer`: one main agent, helped by research
  subagents, writes the candidate with edit tools.
- This folder holds everything it uses, one job per module, including `ProposerBase`
  (`base.py`), the draw steps around the writing: resume, digests, the hypothesis and
  explanation calls, reading B, the checks and the record.

This page shows the files, how one draw runs through them (with each function's
signature), which module imports which, where the digester fits, and then the agent
proposer and its research subagent in detail.

## Terms

These are the code's terms. The prompts use other words for some of them: see
[`../PROMPT_TERMS.md`](../PROMPT_TERMS.md).

| Term | Meaning here |
|---|---|
| draw | One cycle of the search: the WRS draw (plan section 3) picks a derived-from node and its focus tasks, then a candidate is written from it, measured and placed. It arrives as a `Draw` (`ingredient/tree.py`). "Draw" names the cycle only, never the node it made. |
| derived-from node (B) | The node a draw picked; the candidate is written from it. It stays the candidate's derived-from node wherever placement puts it. |
| tree parent (A) | The node a node is placed under. Tree words ("parent", "child", "sibling", "ancestor") always mean the tree; the other structure is named with "derived-from" ("derived-from sibling": a node with the same derived-from node). |
| candidate (C) | The harness a draw writes. Once measured and placed it is a node, with the same id. |
| N | A node a candidate is compared against during placement. |
| seed, lineage root | The seed is the Wallace run's starting node. A lineage root is any direct child of the Blank root: the seed, or a node that started a new lineage. |
| climbed | A node climbed when it is not placed under its derived-from node, wherever it went: a higher ancestor, a new lineage, or dead under the Blank root. |
| target agent | The agent the harness is for, short "target", never just "agent". "Solver", its role name in a harness package, is the deprecated name for it. |
| Wallace run, episode, proposer session | A Wallace run is one end-to-end execution of Wallace. An episode is one run of the target agent on one task, with its own folder and `eval_ref.yaml`. A proposer session is the proposer's own work on one draw. |
| task | One benchmark question with its correct answer, e.g. `{"case_id": "multiply", "input": "Compute 17 * 23.", "reference_answer": "391"}`. Wallace's code and prompts say "task". agent-core's shared code says "case" (the dataset files, `case_id`, the evaluator's `cases/` folders), so those names stay where Wallace reads them. |
| failed tasks, focus tasks | A node's failed tasks are those a candidate can still gain on (`task_eval.failed_task_ids`). A draw's focus tasks are the failed tasks chosen for it, which the proposer is asked to improve (`assignment.focus_task_ids`). "Focus group" is a near-deprecated name for them. |
| change, item change, edit | A node's change is its whole set of item changes. An item change is one item's net change (a `Changes` row; `HarnessChange` in `reply.py` is one edit's change as the edit tools write it). An edit is one edit-tool call (`record["edits"]`). |
| digest | The text the proposer is shown for one focus task: built by code from B's first failed episode of the task, with the cuts the digester's model call chose (`digester_core`). A focus task with no failed episode, or whose digester failed, has none, and its block says so. |
| evidence view | One folder that merges a node's episodes, one episode per task, a failing one when there is one (`ingredient/evidence.py`). `assignment.eval_ref_path` points at its `eval_ref.yaml`. |
| harness, package | The folder of extra guidance the agent gets. The proposer sees it as flat items (prompt sections, skills, tools, rails), read by the plugin loader in `surfaces.py`, each kind in its own folder; the package's own file names are never shown. |
| surface | A kind of harness item: prompt sections, skills, tools or rails; `agent_proposer.surfaces` names the ones the proposer may change. |
| lineage | The nodes from B's lineage root down to B, through tree parents. Each node has its frozen pass counts; every node below the root also has its diff against its parent, and every node a draw made has that draw's hypothesis and explanation. |
| hypothesis | Claims about what B gets wrong, written for one draw from its focus tasks' digests, before the candidate is written; no plan. It belongs to the candidate the draw makes. Its node is the derived-from node, which is not the candidate's tree parent when the candidate climbed. |
| explanation | How a candidate's change tried to fix what its hypothesis found, and why, written from its diff against B and the proposer's notes on its edits and summaries of its change, before it is tested. It belongs to the candidate. |
| notes | A draw's hypothesis and its candidate's explanation, written by `notes.NoteWriter`. |
| hypothesis call, explanation call | `ProposerBase`'s two model calls, through its `NoteWriter`: the hypothesis call before the main agent starts, the explanation call after the candidate passed its checks (made a second time when it fails). The hypothesis call needs at least one digest. A digester swarm adds one call per focus task not digested yet, plus one or two for its summary when the digest is over `summary_chars`, and the draw waits for them. |
| block | One named piece of a user message, a `ContextSection`: for example "Parent harness" or "Focus tasks". |
| record | `proposer/record.json` in the candidate's folder: what the draw did. A resumed run reads it back. |

## Files

```text
wallace_harness/
├── agent_proposer.py       AgentProposer: an agent with research subagents writes the candidate (see "The agent proposer")
├── proposer_core/
│   ├── README.md           this page
│   ├── __init__.py         the module list
│   ├── base.py             ProposerBase: the draw steps around the writing (resume, digests, hypothesis and
│   │                       explanation calls, reading B, checks, record)
│   ├── config.py           AgentProposerConfig, load_agent_proposer_config: the agent_proposer: YAML block
│   ├── agent_log.py        AgentLog, AgentLogRail: proposer/agent_log.jsonl, every model reply and tool call
│   ├── model_retry.py      WallaceAnomalyRail: the harness's anomaly rail, with a bigger, capped retry budget
│   ├── react.py            build_react_agent, release_rails: a Wallace agent as a plain ReActAgent
│   ├── compaction.py       CompactionRail: the harness's context compaction, one instance per spawned subagent
│   ├── final_turn.py       FinalTurnRail: a warning before an agent's turn limit, and a last turn with no tools
│   ├── research_cap.py     ResearchCapRail: at most max_research_calls research subagents per draw
│   ├── edit_tools.py       CandidateEditor: the write, edit and commit draft, remove and read tools
│   ├── api_reference.py    the openjiuwen API the proposer is shown when it may write tools or rails, and its
│   │                       lookup tool; examples/ holds the example tool and rail
│   ├── repair.py           failed_static_checks, render_repair_message: the repair of a failing candidate
│   ├── search_tree.py      the "Search tree" block: the Wallace tree as seen from one draw
│   ├── model_call.py       ChatModel, ConfiguredChatModel, call_chat_model
│   ├── model_loader.py     load_model: a Model from a model config file, with RSI's request policy (provider
│   │                       output length, reasoning never off, no client retries)
│   ├── surfaces.py         the virtual package: items, HarnessSurfaces, read_harness_surfaces, harness_files, check_seed
│   ├── prompt.py           ContextSection, render_task_wrapper, render_harness, render_skill, render_results,
│   │                       _result_line
│   ├── lineage.py          LineageDetail, read_lineage_detail, render_lineage_sections,
│   │                       render_lineage_node, render_change, trim_lineage
│   ├── notes.py            NoteWriter: the hypothesis and explanation calls of a draw
│   ├── hypothesis.py       build_hypothesis_messages, parse_hypothesis
│   ├── explanation.py      build_explanation_messages, render_notes, render_summaries, parse_explanation
│   ├── reply.py            HarnessChange, ChangeRules, the item-name rules (_change_name)
│   ├── apply_changes.py    apply_harness_changes: changes written into the candidate package and its manifest
│   ├── records.py          the candidate folder's file names, _SeenHarnesses, _reusable_proposal,
│   │                       _recorded_text, _recorded_owners, _rejected
│   ├── helper.py           files, text (parse_reply_mapping), packages (read_refs, candidate_static_checks),
│   │                       SKILL.md, frozen run counts
│   ├── static_checks.py    VerificationCheck, package_checks, rail_contract_check: files parse, the loader loads,
│   │                       tools, rails and skills pass the unsafe-code scans, then resolve with object input schemas
│   └── system_prompts/
│       ├── __init__.py
│       ├── agent_prompt.py      every fixed text the main agent gets
│       ├── improver_prompt.py   the harness, results and lineage blocks every proposer call shows
│       ├── hypothesis_prompt.py the hypothesis call's fixed text
│       └── explanation_prompt.py the explanation call's fixed text
├── digester_core/
│   ├── __init__.py
│   ├── cleaner.py          clean_run, render_run, find_wrapper, ...: one episode without its noise, as text
│   ├── assemble.py         number_record, parse_reply, build_digest: the run's numbered lines, the model's cuts, the digest
│   ├── database.py         TaskDatabase: proposer.db, SQLite (each node's attempt and own results, and the digests)
│   ├── digesters.py        DigesterSwarm: the focus tasks' digests
│   ├── raw_evidence.py     RawEvidenceReader: a node's episodes by task and then by run, as folder paths
│   └── system_prompt.py    the digester's system prompts (digest, digest summary, passed-episode summary)
├── subagent_core/          the main agent's subagents (see "The research subagent" below)
│   ├── __init__.py
│   ├── config.py           ResearchSubagentConfig, load_research_subagent_config: the research_subagent: YAML block
│   ├── research.py         build_research_subagent → ResearchSubagent, RESEARCH_SUBAGENT_NAME, CandidateChangesRail
│   ├── task_tool.py        ResearchTaskTool: the main agent's task_tool, one fresh research subagent per call
│   └── system_prompt.py    the research subagent's system prompt, its description, its final-turn note
└── benchmarks/             what each benchmark's logs look like, for the cleaner (see "The cleaner and its rules" below)
    ├── __init__.py
    ├── README.md           the cleaner and its rules in plain words, and how to use them
    ├── runners.py          the rules for test programs: pytest, unittest, Django, sympy, shell
    └── swebench.py         the rules for SWE-bench's judge; LOG_RULES is the list a run's configuration names
```

A draw's folder, `candidates/<candidate id>/`, ends up holding:

```text
harness/<package dir>/     the candidate package: a copy of B's package with the agent's commits and removes
lineage_root_harness/<dir>/ a copy of the lineage root's package, read for the "Lineage root harness" block (only when B is not the root)
harness_refs.yaml          points at harness/<package dir>; written only for a usable candidate
proposer/record.json       the record
proposer/prompt.json       the main agent's instructions (system prompt and user message); proposer/reply.txt, its final reply
proposer/agent_log.jsonl   every model reply and tool call of the main agent and its subagents
proposer/harness_with_drafts/  the package as the agent left it, drafts included (only when it made drafts)
proposer/hypothesis_prompt.json   the hypothesis call's messages; hypothesis_reply.txt (and _reply_2.txt), its replies
proposer/explanation_prompt.json  the explanation call's messages; explanation_reply.txt (and _reply_2.txt), its replies
proposer/explanation_round_2_*    the explanation call's files again, when its first round failed
change.diff                the candidate's one diff, against B, which the explanation call explains; placement
                           writes it again against the ancestor the candidate climbed to, if it climbed
episodes/                  written later by the engine, when the candidate is run
```

## One draw, step by step

`tree_engine.py` calls `AgentProposer.propose` once per draw (a node with no focus task is
never drawn, and no draw is made once the episode budget is spent), with up to
`proposal_concurrency` draws running at the same time. Solid arrows are the normal path.
Dotted arrows to the red box end the draw early, with the status on the arrow. Each box
names its module and its signature.

```mermaid
flowchart TD
    engine["tree_engine.py<br/>BranchTreeEngine._produce_candidate(*, assignment, proposer, ...)<br/>sets assignment.eval_ref_path to B's evidence view, then calls"]
    propose["proposer_core/base.py<br/>ProposerBase.propose(assignment: Draw, *, output_dir: Path) → Proposal"]
    engine --> propose

    subgraph resume ["0 · resume: records.py"]
        reusable["_reusable_proposal(record: dict[str, Any]) → Proposal #124; None<br/>a success comes back with its hypothesis and explanation"]
    end
    propose -->|"reads proposer/record.json"| reusable

    subgraph hypo ["1 · digests and hypothesis: base.py"]
        digests["ProposerBase.draw_digests(assignment, record) → dict[str, str]<br/>DigesterSwarm.run; none without digesters or when it raises"]
        hyp["notes.NoteWriter.hypothesis(assignment, digests, *, folder, record, wrapper) → str<br/>hypothesis.build_hypothesis_messages(...), stage hypothesize<br/>hypothesis.parse_hypothesis(text) → str; skipped with no digest"]
    end
    reusable -->|"None"| digests --> hyp

    subgraph readparent ["2 · read B: ProposerBase._read_derived_from(assignment, *, output_dir, record)"]
        prep["helper._prepare_package(harness_refs_path: str, destination: Path) → tuple[str, Path]<br/>copies B's package to output_dir/harness/"]
        surf["surfaces.read_harness_surfaces(package: Path) → HarnessSurfaces"]
        seen["helper.package_sha256(package: Path) → str<br/>records._SeenHarnesses.note(candidates_root, content_sha256, owner) → None"]
        lin["lineage.read_lineage_detail(assignment: Draw, output_dir: Path) → LineageDetail"]
        prep --> surf --> seen --> lin
    end
    hyp -->|"the hypothesis, or none"| prep

    subgraph instructions ["3 · instructions: agent_proposer.py, AgentProposer._propose"]
        ctx["_search_tree, _overview (TaskDatabase.overview), _surface_history<br/>focus_order(assignment, focus_task_ids) → list[str]"]
        msgs["build_agent_messages(assignment, surfaces, focus, digests, *, detail, overview, hypothesis, history, tree)<br/>→ (messages, stats), saved as proposer/prompt.json"]
        brief["build_briefing(...) → str<br/>the research subagents' briefing: each long digest as its summary"]
        ctx --> msgs --> brief
    end
    lin --> ctx

    subgraph agentrun ["4 · the main agent writes the candidate"]
        build["_build_agent(...): a ReActAgent (react.build_react_agent) with the edit tools (edit_tools.CandidateEditor), task_tool for research<br/>subagents, web search and fetch; rails: AgentLogRail, WallaceAnomalyRail, FinalTurnRail, ResearchCapRail, CompactionRail"]
        run["_run_with_repairs(agent, final_turn, editor, user_message, ...) → str<br/>its final reply, saved as proposer/reply.txt; repair rounds only while FINAL_CHECKS is on"]
        finish["CandidateEditor.finish(saved: Path) → None<br/>saves proposer/harness_with_drafts, then takes the drafts out of the candidate"]
        build --> run --> finish
    end
    brief --> build

    subgraph checkcand ["5 · check the candidate: ProposerBase._finish_candidate(...)"]
        checks["helper._static_check_failures(role, package, rail_files) → list[str]<br/>skipped while FINAL_CHECKS is off: every commit and remove was checked already"]
        dedup["helper.package_sha256(package: Path) → str<br/>records._SeenHarnesses.claim(candidates_root, content_sha256, owner) → str"]
        refs["helper._write_refs(path: Path, *, role: str, package: Path, source_refs: str) → str<br/>writes output_dir/harness_refs.yaml"]
        checks --> dedup --> refs
    end
    finish -->|"record.json gets edits, drafts, research_calls"| checks

    subgraph explaincall ["6 · explanation call: a usable candidate only, before it is tested"]
        explain["notes.NoteWriter.explanation(assignment, candidate_refs, hypothesis, notes, summaries, *, folder, record) → str<br/>made a second time when it fails<br/>ingredient.placement._package_diff(B, C) → change.diff, written once, before the first round<br/>explanation.build_explanation_messages(...), stage explain<br/>notes: ProposerBase.proposer_notes(record), from record['edits']<br/>summaries: ProposerBase.proposer_summaries(record), from record['summaries']<br/>explanation.parse_explanation(text) → str"]
    end
    refs -->|"success"| explain

    done["Proposal(harness_refs_path, status, error, hypothesis, explanation)<br/>propose() writes proposer/record.json (not for a reused candidate) and returns it to the engine;<br/>the engine saves hypothesis and explanation in C's commit when it places C"]
    explain --> done
    reusable -->|"a success already on disk: no model call"| done

    stop["Proposal with no harness and a status that says why<br/>records._rejected(status: str, exc: Exception) → Proposal, or a Proposal built in place"]
    prep -.->|"package_error"| stop
    surf -.->|"package_error"| stop
    seen -.->|"package_error"| stop
    lin -.->|"package_error"| stop
    run -.->|"agent_failed"| stop
    finish -.->|"no_change: the agent wrote no change"| stop
    checks -.->|"invalid_harness_refs"| stop
    dedup -.->|"no_change, duplicate"| stop
    propose -.->|"proposer_error: any other Exception raised inside _propose"| stop
    stop --> done

    classDef fail fill:#fde2e1,stroke:#c0392b,color:#222
    class stop fail
```

The hypothesis and explanation calls run `model_call.call_chat_model(chat: ChatModel, messages:
list[dict[str, str]], *, stage: str, operation_name: str, max_retries: int) -> str`, through
`ProposerBase._call` (named `agent_proposer.<stage>`). It retries short-lived failures
(timeouts, rate limits, server errors) with a growing wait, and empty or garbled replies at once;
when the retries run out it raises the last error, so it never returns an empty reply. It counts
the call's usage under `stage`. `chat` is `ProposerBase.chat` (a `ConfiguredChatModel`, unless a
test passes its own `ChatModel`); `ConfiguredChatModel.__call__(messages) -> str` runs
`load_model(model_config_ref).invoke(messages=..., tools=None)`. It adds no time limit of its
own: the model client's `timeout` ends a stalled call. The main agent and its subagents call
their model through the harness, with `WallaceAnomalyRail` for retries (see "The agent proposer").

## Which module imports which

An arrow means "imports". To keep the drawing readable, three kinds of arrows are
left out:

- the arrows into `helper.py`, `surfaces.py` and the prompt text: nearly every module here
  imports them;
- the arrows from `agent_proposer.py` into the rails (`agent_log`, `model_retry`, `compaction`,
  `final_turn`, `research_cap`), `api_reference`, `search_tree`, `model_loader` and `records`;
- the imports of the `ingredient` modules (`_schema`, `tree`, `config`, `proposal`, `placement`).

Two rules keep the imports free of loops:

- No module in this folder imports `agent_proposer.py` when it loads. `config.py` imports its
  `FINAL_CHECKS` inside `AgentProposerConfig.from_dict` only.
- `helper.py` imports nothing from this folder but the prompt text and `static_checks.py`.

Importing the package `library.algorithms.wallace.operators._shared.wallace` does not import
`agent_proposer.py`; `run_wallace.py` imports it, and the digester, at its top.

```mermaid
flowchart TD
    agent["agent_proposer.py<br/>AgentProposer"]
    research["subagent_core/research.py"]
    tasktool["subagent_core/task_tool.py"]
    digest["digester_core/digesters.py<br/>DigesterSwarm"]
    database["digester_core/database.py<br/>TaskDatabase"]
    subgraph core ["proposer_core/"]
        base["base.py"]
        config["config.py"]
        edit["edit_tools.py"]
        repair["repair.py"]
        applych["apply_changes.py"]
        reply["reply.py"]
        notes["notes.py"]
        hypothesis["hypothesis.py"]
        explanation["explanation.py"]
        lineage["lineage.py"]
        prompt["prompt.py"]
        modelcall["model_call.py"]
        static["static_checks.py"]
        react["react.py"]
    end
    agent --> base & config & edit & repair & lineage & prompt & modelcall & research & tasktool & react & database
    research --> react
    tasktool --> react
    base --> notes & lineage & modelcall
    notes --> hypothesis & explanation
    hypothesis --> prompt
    explanation --> prompt
    lineage --> prompt
    edit --> applych & reply & prompt & repair & static
    applych --> reply
    repair --> static
    digest --> modelcall
```

## Where the digester fits

`DigesterSwarm` in `digester_core/digesters.py` (2026-10-29) and its `TaskDatabase` in
`digester_core/database.py` (2026-10-30; SQLite since 2026-11-04). `run_wallace.py` gives every
run both (`build_digesters`).

### The swarm

- `DigesterSwarm(*, chat, db_conn: TaskDatabase, log_dir: Path, wrapper: Wrapper = Wrapper(), log_rules: Sequence[LogRules] = (),
  references: Mapping[str, str] | None = None, max_calls: int = 8, summary_chars: int = 5_000)`,
  then
  `await swarm.run(assignment) -> dict[str, str]`: the digests of `assignment.focus_task_ids`, by task.
  It lists the runs of those tasks (`RawEvidenceReader`, from each run's `eval_ref.yaml`), keeps each task's
  first failed episode and its first two passed episodes (`_failed_and_passed_episodes`: the failed episode is the one the
  evidence view shows, both judged by `_passing_task_ids` as the run counts are), and starts one
  `digester(node_id, task)` per failed episode and one `digester(node_id, task, passed_episode="r003")` per passed episode in
  an `asyncio.TaskGroup`. A task with no failed episode, or whose digester failed, is left out of the answer.
- `run` is called twice for a node, and each digest is made once, whichever call comes first. At the start of a
  draw the node is B, and the answer is the proposer's package. At the end of a draw the node is the
  measured candidate (`ProposerBase.digest_candidate`, called by `tree_engine._produce_candidate` before the
  candidate is placed): its own episodes of the draw's focus tasks go to the database only, whether it then joins
  the tree live or dead. Later draws' subagents can so see what the agent did with a change that was tried, not
  only how it scored, and a candidate that is drawn later finds its digests already made. A failure of this
  step is logged and costs the candidate nothing.
- The answer holds the failed episodes only: the proposer's package is unchanged. A passed episode's digest goes to the
  database only (`PassedEpisodeDigests`, below), for the research subagents to compare with the failed episode of the
  same node and task: a task is in focus only while its node passes it in few runs (0 to 2 of 4 by default), so
  such a pass may be luck, and the subagents report what the passed episode did that the failed one did not. Its
  files are in `<log_dir>/<node>/<task>/passed_<run>/`, and its summary, when the digest is over the limit, is
  written with `PASSED_DIGEST_SUMMARY_PROMPT`: how the run worked, with the reference answer and its own. The
  passed digests are saved before `run` returns, so the draw's database overview counts them.
- Each digester holds one lock per (node, task) and makes the digest once: later draws get it from
  memory, and a restarted run from `db_conn.get`. To make it, it cleans that one episode in a worker thread
  (`cleaner.clean_run(task_dir, rules=log_rules, wrapper=..., reference_answer=...)`, then `_without_harness`: the prompt sections of the harness named
  in the run's `eval_ref.yaml`, and the skills it pinned or returned, become sized marks; the rest of the agent's
  system prompt, such as the solver's opening lines, stays), numbers the lines the model may cut
  (`assemble.number_record`), and makes one `call_chat_model` call (`stage="digest"`, system prompt
  `system_prompt.DIGESTER_PROMPT`, user message the numbered run) that replies with the cuts as JSON
  (`assemble.parse_reply`; an unreadable reply gets one more call, then nothing is cut). Code builds the
  digest from the run and the cuts (`assemble.build_digest`) and saves it at once with
  `db_conn.put(node_id, task_id, digest, digest_summary=_clip(digest, summary_chars))`: the digest cut
  to fit stands in for its summary until `db_conn.update_summary(node_id, task_id, summary)` replaces it, so a run
  stopped during the summary call keeps the digest it paid for. The call's messages, its replies and the
  digest are written to `<log_dir>/<node>/<task>/prompt.json`, `reply.txt` (`reply_2.txt`) and `digest.txt`.
- The summary is the digest in at most `summary_chars` characters, for the research subagents (`_summarize`): the
  digest itself when it fits, else one `call_chat_model` call (`stage="digest_summary"`, system prompt
  `system_prompt.DIGEST_SUMMARY_PROMPT`, user message the digest and the limit) that writes it. A summary over the
  limit gets one more call that says so, and one still over it is cut to fit (`helper._clip`, start and end kept);
  after a failed call, the last summary that came back, or the digest when none did, is cut to fit. Code puts the
  run outcome's tool and skill lines (`CleanedRun.harness_use`) before a written summary, each as a
  `⟦Harness use⟧` line, and the model gets the room they leave; a digest that stands in as its own summary
  already starts with them. A written
  summary is checked against the digest (`check_digest_summary`): each exact copy (in double quotes, or in
  backticks when it holds a double quote) must be in the digest word for word, and each step id it cites must be
  one of the digest's; a miss logs a warning, and `simulate_digest.py` prints both counts. Its files go next to
  the digest's: `digest_summary_prompt.json`, `digest_summary_reply.txt` (`digest_summary_reply_2.txt`) and
  `digest_summary.txt`. The proposer still gets the digest, never the summary.
- A failure before the reply (the database's `get`, the cleaning, the call) leaves the task out and
  logs a warning with the error's type and reason (keys blanked); a later draw tries again. A failure
  after it (writing the log files, `put`, `update_summary`) is logged too, and the digest is still used and kept
  in memory; a failed `put` also skips the summary call. The other tasks go on either way.
- `max_calls` (`agent_proposer.digester_concurrency`, 8 by default)
  caps the digester's model calls in flight over every draw of the run, since one swarm serves them all: each
  attempt of a call waits for a free slot, and the waits between retries hold none.
- A focus task with no failed episode (or no recorded run) gets no failed-run digester and no warning. A missing or unreadable
  `eval_ref.yaml` makes `run` raise (`OSError`, `yaml.YAMLError`) for the whole draw; nothing else in a run
  folder is opened until the cleaner reads the one episode it cleans.

### The cleaner and its rules

`digester_core/cleaner.py` is one engine for every benchmark, and it knows no benchmark. What one benchmark's logs
look like comes from outside, as rules in `benchmarks/`. A run names its rules in its configuration, and that name is
the switch between benchmarks:

```yaml
agent_proposer:
  log_rules: [library.algorithms.wallace.operators._shared.wallace.benchmarks.swebench:LOG_RULES]
```

Naming none means general-only cleaning, which `run_wallace.py` refuses at start for SWE-bench tasks (any task with a
`swebench` block). It loads the named rules at start, stops on a bad name, and
prints which it is using (`digester cleaner: log rules [...]` or `digester cleaner: NO log rules, general-only cleaning`).
`benchmarks/README.md` explains the rules in plain words: what they
are, how to use them for SWE-bench or for general output, what to change to delete more or less, and how to add a
benchmark.

### The database

`TaskDatabase(path)` in `digester_core/database.py`: one SQLite file, `<output>/proposer_db/proposer.db`
(`wallace_v3.md`, part [3], in the RnD workspace). The run holds one connection (WAL, foreign keys on),
shared by worker threads under one lock, and each write is one transaction.
- `FailedEpisodeDigests(taskID, nodeID, digest, digest_summary)`, keyed by task and node: a node's first failed episode of a task.
  `put(node_id, task_id, digest, *, digest_summary)` adds a row once (`INSERT OR IGNORE`);
  `get(node_id, task_id)` reads the digest back, or None, and `get_summary(node_id, task_id)` its
  summary; `update_summary(node_id, task_id,
  digest_summary)` replaces a row's summary and keeps its digest. `digest_summary` is the digest's short version
  for the subagents (see the swarm above). A `proposer.db` made before the `digest_summary` column has no such column,
  so a run started before it cannot be resumed after it.
- `PassedEpisodeDigests(taskID, nodeID, episodeID, digest, digest_summary)`, keyed by task, node and run: the first two
  passed episodes of a node on a task its digests are made for, so that a passed and a failed episode of the same harness
  on the same task can be read side by side (`FailedEpisodeDigests f JOIN PassedEpisodeDigests p USING (taskID, nodeID)`).
  `put(..., digest_type="passed", episode_id="r003")` adds a row once; `digest_type` is "failed" (the default) or
  "passed", and anything else is refused. `get(node_id, task_id, episode_id=...)` and
  `update_summary(node_id, task_id, digest_summary, episode_id=...)` read and update a passed episode's row, and
  `passed_episodes(node_id)` gives a node's saved passed episodes by task. Every digest of a task with a reference answer
  gives that answer in its run outcome, and a passed digest also holds the answer or patch the judge accepted:
  the proposer's rule 1 forbids answers in a harness, and no code checks it. A `proposer.db` made before this table gets it,
  empty, when a run is resumed.
- `Nodes(nodeID, derivedFromNodeID, status, hypothesis, explanation, placed)`: one row per placed node (`placed` is
  the order nodes joined the tree, 0 for the seed), with the node it
  was drawn from (NULL for the seed), its `status` (`live`, or `dead: <why>`: passes too few tasks more than the node it was
  drawn from, or lost too many tasks when `enforce_loss_limit` is on; runs before 2026-11-16 also say no gain
  over that node or the seed), and its draw's hypothesis (about the derived-from node) and
  explanation, read from its commit in `tree_state.yaml`; either is NULL when its call failed or was skipped. A
  `proposer.db` made before the `status` column cannot be refilled, so a run started before it cannot be resumed
  after it.
- `Changes(nodeID, name, operation, surface, targetTasks)`: one row per item the node's change touched, read
  from its `record.json`: the agent proposer's edit calls (`edits`), with each item's net operation (an item
  added and removed again is left out). `targetTasks` is the JSON list of the
  `target_task_ids`. A node whose record is missing or unreadable gets no rows, and a warning.
- `Counts(taskID, nodeID, passCount, episodeCount)`: only the counts the node measured itself (their runs lie in
  `candidates/<node>/episodes/`; every task, for the seed). A count triage kept is left out, and so is a
  task whose runs all gave no result (0 runs).
- `sync_on_progress(event, *, run_dir)` is the engine's `on_event` (`run_wallace.py`). On each
  `EventProgress` (after the seed, after each placed or rejected draw, and at the end, each right after `tree_state.yaml` is
  saved) it refills Nodes, Changes and Counts from `tree_state.yaml` and each `record.json`, in one
  transaction, so a reader sees the old rows or the new ones. A failed refill only logs a warning, because
  the engine does not catch a callback's error. `run_wallace.py` calls `close()` when the run ends.
- `layouts` holds the four tables' `CREATE TABLE` texts with their SQL comments, which say what each table and
  column means: read from `sqlite_master` once when the database opens, for the research subagents' prompt.
- `await query(sql)` runs one SQL statement of a research subagent and returns the answer as text: "showing N of M
  rows", then one block per row (each column on its own line; a value with line breaks indented below its
  column's name; NULL spelled out), each cell cut to 200,000 characters and the answer to 230,000 (`_CELL_CHARS`, `_ANSWER_CHARS`: sized for
  GPT-6 Luna's window, see `context_window` in `models/gpt6_luna_high.yaml`). It opens a
  read-only connection of its own for each query (`mode=ro`, so no lock and no writes), refuses `ATTACH` and
  `VACUUM INTO` (`SQLITE_LIMIT_ATTACHED` 0: they would write other files) and stops the query after 10 seconds.
  A `sqlite3.Error` comes back as the answer, so the subagent can fix its query. There is no cut: a draw sees the
  nodes and digests other draws add while it runs.

### How the proposer uses it

- `ProposerBase.draw_digests(assignment, record)` calls `swarm.run(assignment)` at the start of every draw. The
  digests go to the hypothesis call, the main agent's focus blocks and its subagents' briefing. `proposer/record.json`
  gets `"digests": {"task_ids": [...], "missing_task_ids": [...]}`: the focus tasks that got a digest, and those
  that did not (no failed episode, or their digester failed).
- When `run` raises, the draw goes on with no digests, and the record gets `"digests": {"status": "failed", "error": ...}`.
- `ProposerBase.digest_candidate(candidate)` calls it again at the end of the draw, for the database only (see the swarm above).
- `run_wallace.py`'s `build_digesters` builds the swarm with the improver model,
  `TaskDatabase(<output>/proposer_db)`, `log_dir=<output>/digests`,
  `cleaner.find_wrapper` over every task's `input`, and each task's reference answer (`references`).
- What a digest's "⟦Run outcome⟧" entry tells the proposer and the subagents about the judging, all written by
  code (`cleaner.render_run`): `Reference answer:` (the task's, for a task that has one) and `Judge:` (a script
  that needs the final message to equal it exactly, or a model that compares the answer and not the exact text).
  Until 2026-11-12 neither was shown: a proposer saw only "response does not match reference", and wrote
  harness text asking for proofs in the final answer, which an exact-match judge fails.
- The same entry says which tools and skills the agent was given and which it used, written by code
  (`cleaner._harness_use`) from the run's records, never by a model:
  - `Tools given:` the tool list of the agent's first model call (`tr/solver.jsonl`, the llm step's `tools`);
    `not recorded` when the run kept none, or kept one that cannot be read.
  - `Tool calls:` each tool it called, how often and at which steps (of more than four, the first three and the
    last), then `never called:` the ones it was given and did not call. When the record holds only part of the
    run (rebuilt from the command log, which keeps shell commands only), it says so and claims nothing as unused.
  - `Skills given:` the harness's skills (`_clean_task` reads them from the harness its `eval_ref.yaml` names).
  - `Skill use:` per skill, `pinned by the evaluator into every model call from the start` (a model picks it
    from the task's text before the first turn: `skill_triggers` in `result.json`, `RSISkillUseRail`), `opened
    by the agent at S004` (a `skill_tool` call that worked), `the agent's call to open it failed at S004`, or
    `not pinned, and never opened by the agent`.
  For example, smoke-5's c0007 r001: `Tool calls: check_injective_assignment ×1 (S003); never called: skill_tool,
  read_file, bash, ...`. Until 2026-11-16 a digest showed only the calls, so a tool or skill the agent was given
  and never used was invisible. The evaluator saved the tool list as JSON text of about 14,000 characters per
  model call, cut in the middle past 16,000; it now reads it back into a list, which `_bound_llm_detail` cuts to
  the names (`evaluator/trajectory_paths.py`).
- The task wrapper, the lines every task's statement shares, is often the rule on how an answer must be written.
  The cleaner cuts it from each run's task (`⟪2 lines of the task wrapper cut, shown once before all the
  digests⟫`) and no digest holds it. The "Focus tasks" block of the agent proposer's input (and of its subagents'
  briefing) and of the hypothesis call's input shows it once, as "### Task wrapper: part of every episode, shown
  once", before the first digest (`prompt.render_task_wrapper`, from `ProposerBase.task_wrapper`, the swarm's
  `wrapper`). Digests saved before this change still hold their copy in the run outcome.

The rest of this section maps what exists, for you to build on.

### Its input: the runs of the focus tasks

- `digester_core/raw_evidence.py` lists them:
  `await RawEvidenceReader().read(assignment, *, task_ids=None) -> RawEvidence`. It gives
  `RawEvidence.tasks[task_id].episodes[i]`, a `RawEpisode(episode_dir, eval_ref_path)`, sorted so that `r001` comes
  before `r002`. It reads only each run's `eval_ref.yaml`, to learn which tasks the run is of, and opens
  nothing else in a run folder. It lists the runs given below.
- `assignment.focus_task_ids`: the draw's focus tasks.
- `assignment.evidence_eval_ref_paths`: B's own episodes, one `eval_ref.yaml` per run.
  For a node from a tree saved before own episodes were recorded, or an assignment built
  by hand (tests), it falls back to the runs behind B's counts, which for a
  copied count are another node's.
- `ingredient.evidence.eval_refs_of_tasks(episode_eval_ref_paths, task_ids) -> tuple[str, ...]`
  picks the runs of the given tasks. The swarm reads its runs with `RawEvidenceReader` instead.
- One run's folder, a real one from `runs/wallace/compare_1`:

```text
episodes/seed/multiply/r001/
├── eval_ref.yaml          the run's index: cases (case_id, result_path, trace_path, status, score, ...), case_results_dir, ...
├── evaluation_input.json
├── summary.json
├── model_calls.jsonl
└── cases/c001_07fcd2c2/
    ├── result.json        status, score, evaluation, result, error, ...
    ├── trace.json         input (the task), response (the agent's reply), behavior_trace, evaluation, ...
    ├── tr/solver.jsonl, tr/trajectory_events.jsonl
    └── judge/normalized_trace.json
```

### Pieces to reuse

| You need | Use |
|---|---|
| settings | the pattern of `config.AgentProposerConfig`: a frozen dataclass, checks in `__post_init__`, `from_dict`, and a `load_..._config` function that reads one YAML block |
| a model call | `model_call.ConfiguredChatModel(model_config_ref)`, then `await call_chat_model(chat, messages, stage=..., operation_name=..., max_retries=...)`. `stage` is free text; the run's usage counts the call's tokens under it. It never returns an empty reply: it retries, then raises, so a fallback for a failed or empty call goes in an `except`. Tests pass a fake `ChatModel`. |
| messages | `[{"role": "system", "content": ...}, {"role": "user", "content": ...}]`, the user message made of `prompt.ContextSection(name, text)` blocks joined by a blank line |
| fixed text | a new module beside `system_prompts/agent_prompt.py` |
| cutting text to a length | `helper._clip(text, limit)`. It keeps two thirds from the start and one third from the end. |
| logging each call | `helper._write_json(path, {"messages": messages})` and `helper._write_text(path, reply)`, as the hypothesis and explanation calls do |
| one result per key while draws run at the same time | the lock per (node, task) of the swarm's digesters (and `_EvidenceBuilder` in `ingredient/evidence.py`) |
| a proposer for a test | `_ScriptedProposer` in `tests/unit_tests/rsi/_wallace_proposer_helpers.py`: one scripted call replies with the changes, and `ProposerBase` does the rest |

## The agent proposer

Built 2026-10-30: one main agent that follows a fixed procedure, sends research subagents to read
the digest database, and writes the candidate. `run_wallace.py` builds it (`proposer: agent`, the
default and only value of its YAML). The digesters (`digester_core`) run in the draw and their digests go straight into the
instructions; the same digests go to the digest database, which the research subagents read for the
rest of the tree with their two tools (`research_tools`, see "The research subagent").

- `AgentProposer(ProposerBase)`, in `wallace_harness/agent_proposer.py`. `ProposerBase`
  (`proposer_core/base.py`) holds
  `propose` (resume, the digests, the hypothesis and explanation calls through `notes.NoteWriter`,
  the record), `_read_derived_from` (copy and read B's package and
  lineage), `_finish_candidate` (static checks, no change, duplicate, refs) and `focus_order`.
  `AgentProposer` writes the candidate in its own `_propose`.
- Settings: only its own `agent_proposer:` block (`AgentProposerConfig`, also `self.config`):
  `model_config_ref` (`run_wallace.py` sets the improver model), `max_prompt_chars`,
  `max_item_chars`, `max_skill_chars` (36,000), `surfaces`, `max_transport_retries` (every model call's retries:
  the hypothesis and explanation calls' and the agents'), `random_seed`,
  `max_iterations` (60), `warning_turns` (5), `max_research_calls` (12), `max_repair_rounds` (2) and
  `repair_max_iterations` (8) (the YAML loader rejects both while `FINAL_CHECKS` is off), `log_rules` (none; see "The cleaner and its rules") and `web_tools` (true: the web search and page fetch below; false: neither, and the system prompt does not name them); and `research_subagent:` (below).
  There is no time limit: the turn limits bound a draw, and the model client's `timeout` ends a stalled call.
- The research cap (`research_cap.ResearchCapRail`, on the main agent): at most
  `max_research_calls` `task_tool` calls per draw run; a call past it is not run, and the agent gets
  `agent_prompt.RESEARCH_CAP_REACHED` as its result. The system prompt states the cap.
- Model-call retries (`model_retry.WallaceAnomalyRail`, on the main agent and its subagents): the
  harness's `ModelAnomalyDetectionRail`, which retries a transiently failed model call in place, so
  the agent keeps its conversation and its edits. It decides from the status code and headers
  (`Retry-After`, `x-should-retry`), never retries quota errors, and never retries a reply that was
  already partly streamed. Wallace's subclass replaces the default instance and changes two things:
  `max_transport_retries` transient retries per agent run (the default is 3; the count starts again
  once it runs out), and its own doubling wait capped at 30 s (a server's `Retry-After`, up to 60 s,
  is still waited out). The subagents' rail list is shared, so `fork_for_agent` gives each spawned
  subagent its own instance. `FinalTurnRail` skips a retried call, so a retry is not a new turn.
  (It replaced `ModelRetryRail`, a second retry rail beside the default one, on 2026-11-11: that rail
  overrode core's `Retry-After` waits and "do not retry" answers, and could retry a partly streamed
  reply.)
- The log (`agent_log.AgentLogRail`, on the main agent and its subagents): `proposer/agent_log.jsonl`,
  one JSON line per model reply (text, reasoning, tool calls) and per tool call (args and the
  result the agent saw), and per failed call, tagged `agent` (`main` or `task_researcher`),
  `session` and `turn`. The main agent's `task_tool` lines hold each research question and report.
- No other rails, no workspace: the agents are plain `ReActAgent`s (`react.build_react_agent`, since
  2026-12-07; they were `DeepAgent`s before), so they get only the rails above, no files on disk and no
  `sys_operation`. The system prompt the model sees is `prompt.json`'s, whole. The rails of an agent
  live in the process-wide `Runner.callback_framework` until `react.release_rails` takes them out: the
  main agent's at the end of the draw, a subagent's when its `task_tool` call ends.
  Written as the agents work, so a failed draw keeps its log; a resumed draw starts it again.
  `record.json` names it in `agent_log`.
- Its instructions (`build_agent_messages`, text in `system_prompts/agent_prompt.py`):
  - system: the rules, its tools, that the digests are its evidence about B, that its
    research subagents are its only source for the rest of the tree, and the procedure (one step per focus
    task in `focus_order`, then a step to read back and check every changed item), there because only the
    system prompt is sure to survive compaction; that every candidate names the agent's field in a section
    called `added_by_proposer_identity` at priority 15, right after the solver's generic opening line (`[THE AGENT'S FIELD]`);
  - brackets, explained by a `[BRACKETS]` section in the proposer's, hypothesis, explanation and research
    subagents' system prompts: `[CAPITALS]` are sections of a system prompt, a `<system-reminder>` message is a
    note on a turn, `##` headings and `<tags>` hold the data, and `⟦ ⟧` and `⟪ ⟫` are marks inside a digest;
  - user: B's harness, B's results on the focus tasks, the lineage (seed harness,
    every ancestor's results on the focus tasks, one block per node, oldest first: its results and what made it, its draw's
    hypothesis, its explanation and its diff; the oldest nodes are left out, one at a time, when over `max_prompt_chars`,
    with a note naming them), the database overview, this draw's hypothesis, one block per focus task (B's
    result and, in `<digest task_id="...">`, the digest of B's runs on it). It never sees raw task data.
  - the research subagents' briefing (`build_briefing`): the same user message,
    each focus task's digest replaced by its summary in the database with a note that the digest
    is there too (`_briefing_digests`; a digest that is its own summary stays, and a failed read leaves the
    digests, noted in `record.json` as `briefing_summaries`),
    within `research_subagent.max_briefing_chars` (the oldest ancestors left out first, then
    B's harness cut, or replaced by a note pointing to `read_node_harness` when less room is left than the
    note takes; the results, the hypothesis and the focus tasks are never cut). `record.json`'s `prompt` gets
    `briefing_chars`.
- Its tools: the edit tools (`edit_tools.CandidateEditor`), `task_tool` for the research
  subagents, and the harness's web search (only while a free search engine is on: `FREE_SEARCH_DDG_ENABLED` or `FREE_SEARCH_BING_ENABLED`; the system prompt then names `fetch_webpage` alone) and page fetch unless `web_tools` is false. No file, shell or database tool, no
  general-purpose subagent. The edit tools that write (all but `read_harness_item`) are not
  `parallel_safe`: the agent runs them one at a time. An item is `(surface, name)`, a skill's file
  `(surface, name, path)` with its path in the skill's folder; each file of a skill is an item of its
  own.
  - `write_draft` takes an item's whole text, a new item included, and writes it as a draft: a real
    file of the candidate's package, next to the file it would become, named
    `<that file>.draft-<id>` and listed in `wallace_drafts.json` at the package's root
    (`surfaces.DRAFT_MANIFEST`). The agent never sees those names, only the item's virtual path, and
    the items it reads leave the drafts out.
  - `edit_draft` makes a new draft from an earlier one by replacing one exact piece of its text
    (`EditFileTool`'s matching: unique unless `replace_all`, quote tolerance). A draft made by
    `edit_draft` cannot be edited: no two edits in a row, so a mistake is fixed in one edit or by
    writing the whole text again. The reply that refuses such an edit says so, and names the draft
    the edited one was made from, which can still be edited.
  - Each new draft is checked at once: on a copy of the candidate with the draft committed and every
    draft taken out, the static checks the finished candidate gets (`failed_static_checks`, with the
    rail contract on the changed rails and the draft's). The reply gives the draft's id (`d1`, `d2`,
    ...), each check that fails, paths as the agent knows them, and how it may be fixed. A draft
    never changes, and the same text twice is refused. The prompt's `[RIGHT THE FIRST TIME]` orders
    the agent to write each draft correct and final the first time, and to fix a draft only for a
    real mistake, once.
  - Only the system prompt's `[YOUR TOOLS]` names and describes the edit tools (and `[INPUT]` points
    to the read tool). Everywhere else, the repair message and the turn-limit warning included, the
    prompts speak of drafts, commits and "your edit tools", so a change to the edit tools changes
    `[YOUR TOOLS]` and `edit_tools.py` only; the tests check it. `[YOUR TOOLS]` and the read tool's
    description tell the agent to read only text it does not have (an item its instructions cut, or
    a draft no longer in its context) and never to read back what it just made: it wrote the text,
    and the reply says what was done.
  - A new skill starts with a draft of its `SKILL.md`, which makes the skill's folder, not yet in the
    manifest; its other files are drafted into that folder. Its files and its `SKILL.md` are then
    drafted and committed in any order; a committed file gets its real name in the folder, and the
    committed `SKILL.md` lists the folder in the manifest. A file of such a skill is checked in the
    skill, with its last `SKILL.md` draft (the last that passed, if one did).
  - `commit_draft` writes a draft that passed into the candidate; `remove_harness_item` removes an
    item. Each item is changed once a round, by one of these two calls (removing a whole
    skill counts for all its files): the agent iterates in drafts, never in the candidate. The
    agent's run is round 0 and each repair round has its own count, in which the agent may change
    any item, the ones it changed before included. Both calls run the checks again, on a copy of the
    candidate as it is with the change, and refuse a change that makes any check fail: the seed is
    checked before the run (`surfaces.check_seed`) and only candidates that pass join the tree, so
    B always passes, and the candidate does too.
  - `read_harness_item` gives an item's full text, a skill's files all at once unless `path` names
    one, or a draft's text by its id.

  One draft gives at most `max_item_chars` characters of new text (a whole text, or an edit's
  `new_string`); items have no size limit. A draft of a new
  prompt section may give its `priority` (else 30, `apply_changes.DEFAULT_SECTION_PRIORITY`); the
  diffs show each section's priority in their file headers. A new item's name and a new skill file's
  path become paths in the package: each part may hold only ASCII letters, digits, `_`, `-` and `.`,
  not a Windows device name, and a tool's or rail's name must be a Python class name. The agent is told to start a new
  prompt section's name with `added_by_proposer_`, and the tool refuses `identity` and `skills`,
  which the solver's own system prompt uses. Every path
  written is checked to stay inside the package, and the replies replace every package path, the
  temporary copies' included, by the path the agent knows.

  When the agent is done (repair rounds included), `CandidateEditor.finish` saves the package as it
  is, drafts included, to `proposer/harness_with_drafts`, then takes the drafts out
  (`edit_tools.clean_drafts`): their files, the folders of new skills whose `SKILL.md` was never
  committed, and the draft list. Only then is the candidate hashed and written for testing. The calls
  to a skill that went with its folder move from `record.json`'s `edits` to `dropped_edits`.
  `record.json` gets `drafts`: each draft's id, item, file, size and failed checks, without its text
  (the agent log has the text, in each draft call's arguments).
- Skills (`prompt.render_skill`, in the instructions and from `read_harness_item`): a skill is its
  files, `SKILL.md` first and as it is (frontmatter included), then the others by path. In the
  instructions each file is cut to `max_item_chars`, and the files past `max_skill_chars` of one
  skill are named with their size only. A file that is not text is always named with its size; it
  can be removed, not read or written. The static checks add `skill_md:` per skill: `SKILL.md` needs
  a YAML frontmatter whose `name` is the skill's folder name, a one-line `description`, and
  instructions after it.
- It ends with a summary (`proposer/reply.txt`). `FinalTurnRail` warns it once when
  `warning_turns` turns with tools are left (`agent_prompt.TURN_LIMIT_WARNING`: stop researching,
  make the remaining changes, commit the drafts it wants, reply), and takes its tools away on turn
  `max_iterations`, so it always ends with a reply, which explains the candidate as a whole.
  `record.json` gets `changes`, every commit and remove done, in order, and `summaries`: this reply
  whole (`round` 0), then each repair round's (`round` N), for the explanation call.
- The final checks, off: `agent_proposer.FINAL_CHECKS` is False. Every commit and remove is already
  checked on the whole candidate as it will be tested, so these checks of the finished candidate
  would always pass. Keep their code up to date and do not remove it; the tests turn it on to keep it
  working. With it on:
  - The repair (`repair.py`, run by `AgentProposer._run_with_repairs`), like the old system's
    verify-then-repair: when the agent has finished and wrote changes, the static checks
    (`CandidateEditor.failed_checks`, on a copy without the drafts) run on the candidate. If any
    fail, the agent is sent back in the same session, so it keeps its conversation, with
    `agent_prompt.REPAIR_MESSAGE`: the failed checks, the package's files and the contents of the
    files the checks name (the old repair agent's helpers). The turn counter restarts at 1 with
    `repair_max_iterations` turns (`FinalTurnRail.set_limits`; no wrap-up warning), the research cap
    still counts, and its model calls are counted under the stage `repair`. Each round has its own
    count of changes (`CandidateEditor.round`). The checks run again after each round, for at most
    `max_repair_rounds` rounds (0: no repair, a failing candidate is dropped as before). A
    candidate that still fails is rejected by `_finish_candidate` as `invalid_harness_refs`.
  - `_finish_candidate` runs the static checks too (`static_checks=FINAL_CHECKS`).

  `record.json` gets `repair`: `max_rounds` (0 while the final checks are off), `status` (`not_needed`, `repaired`, `unrepaired` or
  `disabled`, which it is while the final checks are off) and `rounds` (each round's failed checks
  and the start of the agent's reply); the agent log gets a `repair` line per round.
- Statuses besides `ProposerBase`'s: `agent_failed` (the agent run raised, timed out, or a model call
  still failed after its retries) and
  `no_change` with "the agent wrote no change".
- The digests: `digesters` (a `DigesterSwarm`; `run_wallace.py` builds it) digests B's runs on the focus tasks, in `ProposerBase.draw_digests`. The
  digests go to the hypothesis call, and are shown in the focus blocks and in the subagents' briefing. A
  failure is recorded in `record.json`'s `digests` and the draw goes on without them; a task with no
  digest says so, and the agent sends a subagent about it only where the "Research database" block shows data on it.
- The hypothesis: `ProposerBase`'s hypothesis call, before the agent starts, writes claims about what
  B gets wrong from the digests (no plan); it is shown in its own block before the focus tasks, and
  in the briefing. The agent is told to weigh it against the digests. Without a digest there is none, and
  the block says so.
- The explanations: each commit and remove must carry an `explanation` (why the change is made, the failure it
  answers and the evidence it rests on, and what it should make the agent do differently). The schema
  requires it, so the framework refuses a call without it, and a blank one is refused as "Not committed" or "Not removed". They
  are kept in `record.json`'s
  `changes` (`CandidateEditor.edits`), and are the proposer's notes the explanation call reads, after the
  repair and the checks, with the agent's `summaries`: the call takes what changed from the diff and the
  reasons from the notes and the summaries, and its
  explanation is what the database and the lineage keep.
- The database, through the swarm's `digesters.db_conn` (a `TaskDatabase`); none without digesters:
  - `research_tools(assignment, tree_state) -> list[Tool]`: the research subagents' two tools (see "The research
    subagent"); `tree_state` is the run's `tree_state.yaml` (`<run>/`, two folders above the candidate's).
  - `database_overview(assignment) -> str`: `TaskDatabase.overview(node_id, focus_task_ids)`, the tree's totals,
    what the other nodes hold on each focus task (own results, digests of failed and of passed episodes, changes aimed
    at it), how many digests of B's own passed episodes of it the database has (the proposer was given only
    its failed episode), and B's results and digests on its other tasks, shown to the agent and the
    subagents; with no database, `agent_prompt.NO_DATABASE_OVERVIEW`. A failed overview shows as `NO_OVERVIEW`.
  - `record.json`'s `prompt.passed_episode_digests`: B's passed episodes of the draw's focus tasks that had a
    digest (task id -> run ids), so the draws that had a passed episode to learn from can be told from the rest.
    The subagents are told the same list, as what the proposer has not read (`KNOWS_NOT_PASSED`).
- Tests: `tests/unit_tests/rsi/test_wallace_agent_proposer.py`.

## The research subagent

Built 2026-10-30, for the agent proposer; its two tools, 2026-11-07.
The research database holds the whole tree: every node's digested task runs, and every attempted fix
with its draw's hypothesis and its explanation. The proposer reads B's own failed-run digests
itself, so its subagents fetch the rest: B's passed episodes of the focus tasks, which they compare with
those failed episodes (`[PASSED AND FAILED RUNS]` in their prompt: the step where the two part, whether the pass
looks like luck, and never the answer), and the rest of the tree (other nodes' runs, fixes tried elsewhere and
their explanations); the main proposer decides what each one researches.

- `build_research_subagent(config, *, node_id, focus_task_ids, tools, briefing, proposer_knows, database_layout,
  candidate_changes, rails) -> ResearchSubagent`, one per draw: the subagent's card, system prompt, tools,
  model (`None`: the main proposer's) and rails. The main proposer's `task_tool`
  (`subagent_core/task_tool.ResearchTaskTool`) keeps the harness's name, parameters, results and error texts;
  each call `{"subagent_type": "task_researcher", "task_description": <its question>}` spawns a fresh
  `ReActAgent` (`ResearchSubagent.spawn`, each rail forked with `fork_for_agent`), and the subagent's last
  reply, a free-text report, is the tool's result ("Subagent finished without output." for an empty one).
  Calls of one turn run at once. A call may take `OPENJIUWEN_SUBAGENT_TASK_TIMEOUT_S` seconds (720), as the
  harness's did. `ResearchSubagent.release` takes the subagents' tools out of `Runner.resource_mgr` at the
  end of the draw.
- Its only tools are `tools`, which `AgentProposer.research_tools` gives it:
  - `query_research_database(sql)` (`subagent_core.system_prompt.QUERY_TOOL`): `TaskDatabase.query`, one SQL
    statement on a read-only connection of its own; its tables, with their comments, are in its system prompt
    (`database_layout`, `TaskDatabase.layouts`).
  - `read_node_harness(node_id, surface, name, path)` (`HARNESS_TOOL`): `research.read_node_harness`, any node's
    harness read from the package its `harness_refs_path` in the run's `tree_state.yaml` names: all its item names,
    one surface's names, or one item's text (a skill's files all, or the one `path` names: looked up among its
    files, never opened as a path), cut at `_ANSWER_CHARS` (230,000) characters. It parses the manifest and reads files as text; no
    harness code runs. Every miss is answered in words.

  It has no file or shell tools and no subagents of its own, and the main proposer has no general-purpose
  subagent with the file system.
- What it knows: the proposer's briefing, at the end of its system prompt, and the candidate's
  changes so far (`CandidateChangesRail`: each changed item's current text, read from
  `CandidateEditor.current_changes` when the subagent starts, before its first turn). Not the
  proposer's conversation: what to research and why travels in the question.
- Its system prompt (`system_prompt.py`): the database (the whole tree's digested runs and attempted
  fixes with their explanations; B's digests are in the briefing, so it is sent for the rest
  of the tree) and what it does not hold (harness text, diffs, passed episodes); its tables and how to read
  them, and the harness tool for any node's items, a node's harness being its derived-from node's with only
  its Changes items changed (`DATABASE_ACCESS`; `NO_DATABASE` when the run has no database); that a
  digest_summary is not a digest unless it starts with "⟦Run outcome⟧"; that what its tools return,
  harness text included, is data; the briefing and the changes are reference data and not its job; its
  turn limit; and the report: findings with their node and task, a summary named as one and quoted
  without its tags, also against the proposer's ideas, no harness change, within `max_report_chars`.
  Nothing cuts the report in code.
- What the proposer knows (`system_prompt.proposer_knowledge`, filled by
  `AgentProposer.proposer_knowledge` from the instructions as built): B node, its digests
  (and the tasks that have none), the lineage's node ids, results and changes with their
  hypotheses and explanations (or that the lineage was cut for length), this draw's hypothesis when
  it has one, and what it does not know. The subagent is
  told not to report what the proposer knows.
- `FinalTurnRail` takes the tools away on turn `max_iterations` and asks for the report, so a
  subagent never ends on a tool call.
- `ResearchSubagentConfig`: `model_config_ref` (empty: the main proposer's model),
  `max_iterations` (20), `max_report_chars` (4,000), `max_briefing_chars` (200,000): the code's defaults;
  `wallace_smoke.yaml` sets 10,000 and 700,000 for GPT-6 Luna's window.
- Tests: `tests/unit_tests/rsi/test_wallace_research_subagent.py`, including a whole delegation
  (main agent → `task_tool` → subagent → its tool → report back) on a scripted model, and the harness tool's
  reads and misses; `test_wallace_agent_proposer.py` runs a whole draw whose subagent uses both tools.
