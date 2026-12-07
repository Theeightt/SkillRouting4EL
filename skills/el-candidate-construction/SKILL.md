---
name: el-candidate-construction
description: Retrieve candidate Wikipedia entities for a mention. Use when a linker or reranker needs a shortlist with entity IDs, titles, descriptions, and retrieval scores.
---

# EL Candidate Construction

## Overview

Look up the mention in the NER4EL alias table, including its original spelling and repair aliases when available. Collect distinct entity IDs in retrieval order, keep up to ten by default, and attach titles, descriptions, and scores based on retrieval rank and page views.

## Backend Choice

| theta | Backend | Role |
| --- | --- | --- |
| `ner4el_alias` | NER4EL alias and title tables with page statistics | Default AAAI retrieval. |
| `alias_spacy` | Lightweight JSONL entity KB | Optional sparse retrieval. |
| `dense_blink` | External BLINK biencoder and adapter | Optional dense retrieval. |

## Default workflow

Run from the repository root on the rows supplied to SC:

```bash
python skills/el-candidate-construction/scripts/apply_candidates.py \
  --input "$INPUT_JSONL" --output "$OUTPUT_JSONL" --kb-dir "$KB_DIR"
```

Look up the current mention and available SR surfaces. Keep the first ten distinct
page IDs by default. Attach the KB title, description and prior score for each.
Use `--top-k` to set another budget. Return an empty list for a lookup with no hits.

## Output contract

The default backend preserves input fields and writes `candidates` and retrieval
metadata. Each candidate contains `entity_id`, `item_id`, `title`, `desc`,
`score`, `rank`, `views` and `counts`. Use the retained order when passing
candidates downstream. See [backend resources](references/candidate-backends.md).

## Run alias_spacy

```bash
python skills/el-candidate-construction/scripts/run_spacy_recall.py \
  -i pipeline/stage1/<dataset>.stage1.jsonl \
  -o pipeline/stage3/<dataset>.stage3.alias_spacy.jsonl \
  --kb-jsonl <KB_DIR>/entities.jsonl \
  -k 20
```

If SE has already materialized evidence in Stage 2 paths for compatibility, use that file as input only when it does not cause SCtheta to depend on candidate-aware information.

## Run dense_blink

The dense BLINK backend is a supplementary backend in the paper. This anonymous
review skeleton documents the shared schema but does not ship BLINK assets or
the dense adapter. A replacement adapter is valid if it reads label-safe SR rows
and writes the same SCtheta output contract.

## Quality Bar

- Keep `|N| <= top_k`.
- Treat BLINK as candidate construction, not final prediction.
- Keep the final decision for `$el-agreement-arbitration`.
- Record theta, top_k, model/resource paths, candidate non-empty rate, and average candidate count.

## Resources

- `scripts/run_spacy_recall.py` - Lightweight alias candidate constructor for review setup.
- `references/candidate-backends.md` - Backend dependencies, source notes, and contract details.
- `references/spacy-service-setup.md` - spaCy/NER4EL setup notes.
