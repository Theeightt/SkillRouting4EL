# SkillRouting4EL

**State-Aware Skill Routing for Runtime Entity Linking**

Accepted at **AAAI 2027**.

[Technical Appendix](docs/SkillRouting4EL_appendix.pdf)

Given a mention and its surrounding text, SkillRouting4EL selects a Wikipedia entity. A shared *Linking State* carries the mention, evidence, candidate list and rankings. The router reads that state to decide which skill to invoke next.

![Figure 1 from the paper showing the state-aware router, shared Linking State and four entity-linking skills](docs/overview.png)

## The four skills

| Skill | What it contributes |
| --- | --- |
| [SR · Conservative repair](skills/el-conservative-repair/SKILL.md) | Expands an abbreviated mention when the local context supports a specific reading. |
| [SC · Candidate construction](skills/el-candidate-construction/SKILL.md) | Retrieves a bounded list of Wikipedia candidates from the mention and its aliases. |
| [SE · Context evidence](skills/el-context-evidence/SKILL.md) | Extracts clues such as a role, event or relationship from the surrounding text. |
| [SA · Agreement arbitration](skills/el-agreement-arbitration/SKILL.md) | Reranks candidates with BGE and Jina. When their first choices disagree, a judge selects from the full shortlist. |

## Try the first routing round

From the repository root, run the following with Python 3.10 or later and a fresh run directory. This example uses the bundled ACE2004 mentions and requires only the Python standard library.

```sh
python3 router/route.py init --input examples/ace2004/mentions.jsonl --run-dir runs/ace-demo
python3 router/route.py plan --run-dir runs/ace-demo --round 1
```

Open `runs/ace-demo/round-1/decisions.jsonl` to see the next action and its reason for each mention. To continue, execute the requested skill on its input file, merge its outputs and plan the next round. The router guide includes the file conventions and model endpoint configuration. [Router guide](router/README.md)

## Offline replay & tests (no GPU or API key)

The core router and offline replay require only Python 3.10+ standard library (for live NER4EL candidate retrieval and BGE/Jina reranking, see [requirements.txt](requirements.txt) and [.env.example](.env.example)):

```sh
python3 router/replay.py
python3 -m unittest discover -s tests
```

`router/replay.py` replays all five rounds of the recorded ACE2004 run, verifies every round's routing decisions, and checks the final prediction SHA256 against [evaluation.json](examples/ace2004/evaluation.json).

> **Note on recorded metrics & routing policies:** [evaluation.json](examples/ace2004/evaluation.json) records the bundled deterministic three-gate replay snapshot (`title_micro_f1`: `93.15`, `title_accuracy`: `92.61`, 257 mentions), whereas Tables 2 and 6 in the paper report `93.0` Micro-F1 under the main backbone evaluation. See [Router guide](router/README.md) for how `policy.py` (deterministic three-gate), `llm_policy.py` (OpenAI-compatible LLM backbone $M$ from the paper), and `jev_policy.py` (optional TypeSafe Choice adapter) map to the paper.

## Follow a mention through ACE2004

Pick a `query_id` from the [input mentions](examples/ace2004/mentions.jsonl) and follow it through the [recorded run](examples/ace2004/run). Each round contains routing decisions and traces. The skill input files contain the mentions selected for that action.

| Round | Files to explore |
| --- | --- |
| 1 · Repair | [Mention repair outputs](examples/ace2004/run/round-1/run_sr.output.jsonl) |
| 2 · Retrieve | [Candidate lists and scores](examples/ace2004/run/round-2/run_candidate.output.jsonl) |
| 3 · Enhance | [Context evidence](examples/ace2004/run/round-3/run_enhance.output.jsonl) |
| 4 · Rank | [BGE rankings](examples/ace2004/run/round-4/bge.jsonl) · [Jina rankings](examples/ace2004/run/round-4/jina.jsonl) · [Disagreements](examples/ace2004/run/round-4/conflicts.jsonl) |
| 5 · Adjudicate | [Judge decisions](examples/ace2004/run/round-5/run_arbitration.output.jsonl) · [Final predictions for all mentions](examples/ace2004/predictions.jsonl) |

## License

Released under the [MIT License](LICENSE).
