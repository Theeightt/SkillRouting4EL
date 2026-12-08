<div align="center">

# SkillRouting4EL

**State-Aware Skill Routing for Runtime Entity Linking**

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue?style=flat-square)](docs/SkillRouting4EL_appendix.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Agent Guide](https://img.shields.io/badge/Agent--First-AGENTS.md-6E56CF?style=flat-square)](AGENTS.md)

[Technical Appendix](docs/SkillRouting4EL_appendix.pdf) ·
[Agent Guide (`AGENTS.md`)](AGENTS.md) ·
[LLM Index (`llms.txt`)](llms.txt) ·
[Quickstart](#quickstart) ·
[Resource Hub](#external-resource-hub) ·
[Router Guide](router/README.md)

</div>

---

**SkillRouting4EL** organizes runtime mention-level Entity Linking (EL) into four independent, typed skills coordinated over a shared **Linking State**. Instead of running a fixed, expensive pipeline on every mention, a lightweight state-aware router invokes mention repair, context enhancement, and LLM adjudication **only when the current state signals uncertainty or conflict**.

- **81.6 Avg. Micro-F1** across six standard EL benchmarks (`AIDA`, `MSNBC`, `AQUAINT`, `ACE2004`, `CWEB`, `WIKI`).
- **+8.5 Micro-F1** over Budget-matched Random routing under the same skill invocation budget.
- **43.7% Fewer Skill Calls** (`2.251` vs. `4.000` calls/mention) and **77.3% Fewer LLM Judge Calls** (`22.4%` trigger rate) relative to Full Composition.

<div align="center">
  <img src="docs/overview.png" alt="SkillRouting4EL Overview: State-aware router, shared Linking State, and four typed EL skills" width="92%">
</div>

---

## Benchmark Results (AAAI 2027)

Main paper results across the six evaluation benchmarks (Micro-F1, %):

| Dataset | AIDA | MSNBC | AQUAINT | ACE2004 | CWEB | WIKI | **Avg.** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Candidate R@10** | 93.0 | 95.4 | 84.7 | 95.7 | 86.3 | 79.5 | **89.1** |
| **SkillRouting4EL** | **84.9** | **91.3** | **78.4** | **93.0** | **73.3** | **68.9** | **81.6** |

> **Note on the bundled ACE2004 snapshot:** [examples/ace2004/evaluation.json](examples/ace2004/evaluation.json) records the deterministic three-gate replay snapshot (`title_micro_f1`: `93.15`, `title_accuracy`: `92.61`, 257 mentions), whereas the paper tables report `93.0` Micro-F1 under the main backbone evaluation.

---

## Architecture & Four Typed Skills

The router reads three state-derived signals — **mention deficiency** (`g_R`), **top-2 candidate score margin** (`g_E`: `ΔC < 0.5`), and **reranker disagreement** (`g_A`: `e_b ≠ e_j`) — to choose the next legal action while enforcing gold-label isolation and closed-world candidate constraints.

| Skill | Paper Unit | Responsibility | Implementation |
| --- | :---: | --- | --- |
| **Conservative Repair** | `SR` | Expands abbreviated/clipped mentions when local context supports it (`conf ≥ 0.65`). | [`skills/el-conservative-repair`](skills/el-conservative-repair/SKILL.md) |
| **Candidate Construction** | `SC` | Retrieves bounded Wikipedia candidates (`|N| ≤ 10`) from NER4EL or JSONL KB; retries `original_mention` on empty recall. | [`skills/el-candidate-construction`](skills/el-candidate-construction/SKILL.md) |
| **Context Evidence** | `SE` | Extracts concise disambiguation clues (roles, events, dates) when `ΔC < 0.5`. | [`skills/el-context-evidence`](skills/el-context-evidence/SKILL.md) |
| **Agreement Arbitration** | `SA` | Dual reranks with `BGE-reranker-v2-m3` and `Jina-reranker-v3`; invokes LLM Judge only on rank-1 conflict (with BGE top-1 fallback). | [`skills/el-agreement-arbitration`](skills/el-agreement-arbitration/SKILL.md) |

<details>
<summary><strong>Walkthrough: A real 5-round trace from ACE2004 (<code>NYT20001217.2241.016:11</code> — "JFK")</strong></summary>

Context: `...or use Westchester County Airport instead of [JFK] in New York. Avoid electronic tickets...`

1. **Round 1 (`run_sr`)** — `mention_deficiency_detected` (`abbreviation_like`): SR inspects `JFK` and keeps the surface form unchanged.
2. **Round 2 (`run_candidate`)** — `candidate_retrieval_required`: SC retrieves `JFK (film)` (`1.79`), `John F. Kennedy` (`1.50`), and `John F. Kennedy International Airport` (`1.19`).
3. **Round 3 (`run_enhance`)** — `candidate_margin_ambiguous` (`ΔC = 1.79 - 1.50 = 0.29 < 0.5`): SE extracts airport/travel evidence from local context.
4. **Round 4 (`run_reranker`)** — `final_ranking_required`: BGE and Jina disagree on rank-1 (`decision_conflict_detected`).
5. **Round 5 (`run_arbitration`)** — `bge_jina_disagreement`: Judge selects `John F. Kennedy International Airport` (`entity_id: 97218`) within the closed-world shortlist.

Explore all 257 recorded trajectories in [`examples/ace2004/run`](examples/ace2004/run).

</details>

---

## Quickstart

### 1. Offline Replay & Tests (5 Seconds, No GPU, No API Key)

The core router and offline replay require **only Python 3.10+ standard library**:

```bash
git clone https://github.com/Theeightt/SkillRouting4EL.git
cd SkillRouting4EL

# Replay all 5 rounds of ACE2004 and verify prediction SHA256
python3 router/replay.py

# Run unit tests (mention gate, 0.65 SR threshold, BGE fallback, invariants)
python3 -m unittest discover -s tests -v
```

### 2. Live Inference on a New Host

```bash
# Install optional dependencies for NER4EL pickles and BGE/Jina rerankers
pip install -r requirements.txt

# Configure OpenAI-compatible endpoints (Judge / optional LLM router)
cp .env.example .env

# Initialize and plan round 1 on your own mentions JSONL
python3 router/route.py init --input examples/ace2004/mentions.jsonl --run-dir runs/live
python3 router/route.py plan --run-dir runs/live --round 1
```

See [router/README.md](router/README.md) for `--policy rules` (deterministic), `--policy rules --router-model ...` (`llm_policy.py`, OpenAI-compatible backbone $M$), and `--policy jev` (`jev_policy.py`), and [AGENTS.md](AGENTS.md) for the complete agent runbook.

### 3. Use as Standalone Agent Skills

Each directory under `skills/` follows the standard `SKILL.md` contract (`SKILL.md` + `references/` + `scripts/`). You can mount `el-conservative-repair`, `el-candidate-construction`, `el-context-evidence`, and `el-agreement-arbitration` directly in any `SKILL.md`-compatible agent framework while keeping `router/` as the state coordinator.

---

## External Resource Hub

Large datasets, KB tables, and model weights are not bundled in Git. Use the links below to fetch them on a new machine:

| Resource | Purpose | Source / Link | Notes |
| --- | --- | --- | --- |
| **EL Benchmarks** | `AIDA`, `MSNBC`, `AQUAINT`, `ACE2004`, `CWEB`, `WIKI` | [U-Alberta/wned](https://github.com/U-Alberta/wned) | Follow Guo & Barbosa (2018) preprocessing; format inputs as `{query_id, mention, context_left, context_right}`. |
| **NER4EL KB** | Default `SC` (`apply_candidates.py`) | [Babelscape/ner4el](https://github.com/Babelscape/ner4el) | Needs `alias_table.pickle`, `title_dict.pickle`, `item_counts_dict.csv`, `descriptions_dict.csv` (or use `run_spacy_recall.py` with a custom `entities.jsonl`). |
| **BGE Reranker** | `SA` pointwise scorer (~0.6B) | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Run via `run_bge_reranker.py --device auto`. |
| **Jina Reranker** | `SA` listwise scorer (~0.6B) | [jinaai/jina-reranker-v3](https://huggingface.co/jinaai/jina-reranker-v3) | Run via `run_jina_v3_reranker.py --device auto`. |

> **Tip for restricted networks:** Set `HF_ENDPOINT=https://hf-mirror.com` before running `run_bge_reranker.py` or `run_jina_v3_reranker.py` if HuggingFace Hub is slow or unreachable.

---

## Citation & License

If you find **SkillRouting4EL** helpful, please cite our AAAI 2027 paper (see also [CITATION.cff](CITATION.cff)):

```bibtex
@inproceedings{zhang2027skillrouting4el,
  title     = {SkillRouting4EL: State-Aware Skill Routing for Runtime Entity Linking},
  author    = {Zhang, Lingyu and others},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

Released under the [MIT License](LICENSE).
