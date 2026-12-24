---
name: el-agreement-arbitration
description: Link a mention in context to one of its candidate Wikipedia entities. Use it as a reranker to reorder retrieved candidates by their fit with the local context and select the best match.
---

# EL Agreement Arbitration

## Overview

BGE and Jina each rank the candidates using the mention, its local context, and any available context evidence. If both rank the same entity first, return it directly. If they disagree, an LLM uses the context and both rankings to select an entity from the full candidate list. If its selection index is invalid, return BGE’s first choice.

## Contract

SA must not invent entities outside the candidate set. If BGE and Jina disagree, resolve the disagreement under the closed-world candidate contract.

Required inputs:

- Local context and the current (possibly repaired) mention. Supply Stage 2 evidence when available, or omit `--stage2_input` to use the SC rows directly.
- SC output with `candidates`.
- Stable `query_id` for joining evidence.

Required final fields:

- `query_id`
- `mention`
- `Wikipedia_title`
- `Wikipedia_ID` when available
- `Wikipedia_URL` when available
- reranked candidates or audit metadata

## Workflow

1. Prepare input by joining SE context/evidence with SC candidates on `query_id`:

```bash
python skills/el-agreement-arbitration/scripts/prepare_input.py \
  --stage2_input pipeline/stage2/<dataset>.stage2.jsonl \
  --stage3_input pipeline/stage3/<dataset>.stage3.jsonl \
  --output pipeline/stage4/<dataset>.entity_reranker.input.jsonl \
  --top_k 10 \
  --dedupe_query_ids
```

2. Run BGE pointwise scoring. The default score adds `0.5 / rank` and `0.05 * mention_token_recall` to the raw BGE score. Rank starts at 1. Jina uses its own listwise scores.

```bash
python skills/el-agreement-arbitration/scripts/run_bge_reranker.py \
  --input pipeline/stage4/<dataset>.entity_reranker.input.jsonl \
  --output pipeline/stage4/<dataset>.bge.stage4.jsonl \
  --model-name BAAI/bge-reranker-v2-m3 \
  --device auto \
  --batch-size 32 \
  --max-length 512
```

3. Run Jina listwise scoring:

```bash
python skills/el-agreement-arbitration/scripts/run_jina_v3_reranker.py \
  --input pipeline/stage4/<dataset>.entity_reranker.input.jsonl \
  --output pipeline/stage4/<dataset>.jina.stage4.jsonl \
  --model-name jinaai/jina-reranker-v3 \
  --device auto
```

4. Merge and route agreement/disagreement rows:

```bash
sa=skills/el-agreement-arbitration/scripts
run="pipeline/stage4/${DATASET:?set DATASET to the dataset name}"
python "$sa/merge_jina_bge_outputs.py" --bge "$run.bge.stage4.jsonl" --jina "$run.jina.stage4.jsonl" -o "$run.merged.jsonl"
python "$sa/route_jina_bge_disagreements.py" -i "$run.merged.jsonl" --final-output "$run.agreed.jsonl" --disagreement-output "$run.disagreements.jsonl"
python "$sa/resolve_jina_bge_disagreements.py" -i "$run.disagreements.jsonl" -o "$run.judged.jsonl" --model "$JUDGE_MODEL" --base-url "$JUDGE_BASE_URL"
cat "$run.agreed.jsonl" "$run.judged.jsonl" > "$run.final.jsonl"
```

Set `JUDGE_MODEL` and `JUDGE_BASE_URL` to an OpenAI-compatible model and its API base URL. For authenticated endpoints, pass `--api-key-env` with the name of the credential environment variable. The Judge sees local context, optional enhanced evidence, and both complete rankings over the bounded candidate set. Its 1-based index selects the entity. An invalid or missing index returns the BGE first choice (Algorithm 1).

## Quality Bar

- Agreement rows use the agreed candidate prediction.
- Disagreement rows must remain constrained to candidates in `N`.
- Duplicate `query_id` values must be deduped or failed loudly.
- Stage 4 input and output paths must differ.
- Record BGE/Jina model paths, device, batch size, agreement rate, disagreement count, and final accuracy.

## Resources

- `scripts/prepare_input.py` - Join SE evidence and SC candidates.
- `scripts/run_bge_reranker.py` - BGE scorer.
- `scripts/run_jina_v3_reranker.py` - Jina scorer.
- `scripts/merge_jina_bge_outputs.py` - Merge model outputs.
- `scripts/route_jina_bge_disagreements.py` - Split agreement and disagreement rows.
- `scripts/resolve_jina_bge_disagreements.py` - Closed-world disagreement resolver.
