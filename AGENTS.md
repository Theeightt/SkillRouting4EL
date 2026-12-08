# AGENTS.md — Agent-First Guide to SkillRouting4EL

This file is the machine-oriented entry point for coding agents and automated workflows inspecting, verifying, or running **SkillRouting4EL** (*State-Aware Skill Routing for Runtime Entity Linking*, AAAI 2027).

## 1. Fast Verification (No GPU, No API Key, Stdlib Only)

Run these two commands from the repository root first to confirm the environment and router invariants:

```bash
python3 router/replay.py
python3 -m unittest discover -s tests -v
```

Expected: `sha256_verified: true` (`26d8ddfb3288714b596a3339fdebf6626181a97a54633a83fdfb7c2282304744`, 257/257 mentions finished) and all unit tests passing.

## 2. Repository Map

| Path | Role |
| --- | --- |
| `router/route.py` | CLI entrypoint (`init`, `plan`, `merge`) for round-by-round orchestration. |
| `router/router_core.py` | Pure Linking State transitions, `accept_sr_output` (0.65 gate), closed-world & invariant checks, cost tracking. |
| `router/policy.py` | Deterministic three-gate policy (`mention_deficiency`, `candidate_ambiguity < 0.5`, `decision_conflict`). |
| `router/mention_gate.py` | Acronym/abbreviation gate backed by SHA256-verified `router/data/english_words_4_5.txt`. |
| `router/llm_policy.py` | OpenAI-compatible LLM router (`--policy rules --router-model ... --router-base-url ...`). |
| `router/jev_policy.py` | Optional TypeSafe Choice router adapter (`--policy jev`). |
| `router/replay.py` | Deterministic offline replay & SHA256 verifier for `examples/ace2004/run`. |
| `skills/el-conservative-repair/` | **SR**: Conservative mention repair (`SKILL.md`, `references/schema.md`, `scripts/`). |
| `skills/el-candidate-construction/` | **SC**: Candidate retrieval via NER4EL pickle tables (`apply_candidates.py`) or JSONL KB (`run_spacy_recall.py`). |
| `skills/el-context-evidence/` | **SE**: Local context clue extraction (`SKILL.md`, `references/schema.md`, `scripts/`). |
| `skills/el-agreement-arbitration/` | **SA**: Dual reranking (`run_bge_reranker.py`, `run_jina_v3_reranker.py`) + disagreement arbitration (`resolve_jina_bge_disagreements.py`). |
| `examples/ace2004/` | Complete 5-round recorded run (257 mentions, `state-0..5.jsonl`, `evaluation.json`). |
| `tests/test_router.py` | Standard-library unit tests for gates, SR confidence, BGE fallback, invariants, and replay. |

## 3. Linking State & Skill Contracts

- **Identity & Gold Isolation**: `query_id` and `original_mention` are immutable (`assert_state_invariants` enforces this on every `merge_round`). `route.py plan` uses per-action field whitelists (`SKILL_INPUT_WHITELISTS`) so gold fields never reach skills or router prompts.
- **SR (`run_sr`)**: Only updates `mention` when context supports it and `confidence >= 0.65` (supports both nested `meta.sr[-1].details.parsed.confidence` and flat `meta.confidence`).
- **SC (`run_candidate`, `retry_candidate_original`)**: Returns bounded `candidates` (`entity_id`, `title`, `desc`, `score`). Keep retrieval order intact (`candidate_ambiguity` compares `candidates[0]` vs `candidates[1]`). If SR changed the mention and SC returns `[]`, the router retries once with `original_mention`.
- **SE (`run_enhance`)**: Writes `enhanced_context` without modifying `mention`, `candidates`, or `original_context`.
- **SA (`run_reranker`, `run_arbitration`)**: Closed-world constraint — predicted `Wikipedia_ID` must belong to `state["candidates"]`. If `run_arbitration` returns an invalid/empty prediction, `apply_arbitration_fallback` falls back to BGE's rank-1 candidate.

## 4. Running Live Inference on a New Host

1. Install optional dependencies from `requirements.txt` (`numpy` for NER4EL pickles; `torch`, `transformers`, `FlagEmbedding`, `einops` for BGE/Jina rerankers).
2. Copy `.env.example` to `.env` and set `JUDGE_BASE_URL` / `JUDGE_MODEL` / `JUDGE_API_KEY` (and `ROUTER_*` if using `llm_policy.py`).
3. Download external assets (not bundled):
   - **KB**: NER4EL (`https://github.com/Babelscape/ner4el`) or custom `entities.jsonl` for `run_spacy_recall.py`.
   - **Rerankers**: `BAAI/bge-reranker-v2-m3` and `jinaai/jina-reranker-v3` from HuggingFace.
4. Orchestrate rounds with `python3 router/route.py init|plan|merge`.
