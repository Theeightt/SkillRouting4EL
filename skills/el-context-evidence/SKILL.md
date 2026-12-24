---
name: el-context-evidence
description: Extract concise disambiguation clues from the text around an entity mention. Use when a later linking step needs a short account of the local evidence.
---

# EL Context Evidence

## Overview

Read the mention with its left and right context. Write a short passage that preserves useful clues such as a role, date, event, or relationship. Ground each clue in the supplied text and keep the mention and row identifier intact.

## Contract

Input rows come from SR and preserve:

```python
{
    "query_id": str,
    "mention": str,
    "context_left": str,
    "context_right": str,
}
```

Allowed change: context evidence only. This can be represented as rewritten `context_left` / `context_right` in the existing pipeline contract, or as an added `enhanced_context` / `expansions` field when a downstream preparer expects it.

Forbidden access: candidate lists, gold labels, Wikipedia answer fields, final prediction fields.

## Workflow

1. Slice large inputs with `scripts/slice_jsonl.py` when needed.
2. For each row, read only local context and repaired mention.
3. Preserve entity type clues, roles, events, dates, and nearby relations that help distinguish same-surface entities.
4. Keep evidence short; do not inflate context with generic background.
5. Keep `query_id` and `mention` unchanged.
6. Add audit metadata:
   - `meta.stage = "SE"`
   - `meta.source_stage = "SR"`
   - `meta.context_updated`
   - `meta.source_context_left`
   - `meta.source_context_right`
7. Merge shards with `scripts/merge_evidence_outputs.py`.

## Quality Bar

- Stay faithful to local evidence.
- Prefer concise discriminative evidence over long summaries.
- Do not decide the entity in SE.
- Do not mention candidates or gold answers in prompts, outputs, or metadata.

## Resources

- `references/schema.md` - SE evidence schema, path-compatible with the old Stage 2 folder layout.
- `scripts/slice_jsonl.py` - JSONL sharding.
- `scripts/merge_evidence_outputs.py` - Shard merge helper.
