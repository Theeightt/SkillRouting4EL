---
name: el-conservative-repair
description: Expand an abbreviated or clipped entity mention when the surrounding text supports a specific reading. Use before looking up an ambiguous surface form.
---

# EL Conservative Repair

## Overview

Read the mention in its sentence and look for a supported expansion. Keep the original wording when the evidence is weak or a reported confidence is below 0.65. Return the row with the chosen mention and record the original form so it can still be used for retrieval.

## Contract

Input and output are flat JSONL rows with stable identity fields:

```python
{
    "query_id": str,
    "mention": str,
    "context_left": str,
    "context_right": str,
}
```

Allowed change: `mention` only.

Forbidden changes: `query_id`, `context_left`, `context_right`, labels, candidates, gold fields, final prediction fields.

## Workflow

1. Slice large inputs with `scripts/slice_jsonl.py` when needed.
2. Process one row or shard at a time.
3. Rewrite `mention` only when context clearly licenses the repair. For a proposed rewrite with a numeric confidence below 0.65, return the original mention and set `meta.mention_updated` to false. A confidence of exactly 0.65 passes this check. When confidence is unavailable, use the existing contextual evidence rule.
4. Leave `mention` unchanged when the evidence is weak.
5. Add minimal audit metadata:
   - `meta.stage = "SR"`
   - `meta.source_stage = "stage0"`
   - `meta.mention_updated`
   - `meta.source_mention`
   - `meta.memory_used` when `scripts/memory_lookup.py` is consulted
6. Merge shards with `scripts/merge_repair_outputs.py`.

## Quality Bar

- Keep repairs short, faithful, and easy to audit.
- Use only local context and optional dataset memory as supporting evidence.
- Do not infer the final entity or leak gold labels into the prompt.
- Do not use downstream candidates to justify repair.

## Resources

- `references/schema.md` - SR flat-row schema, path-compatible with the old Stage 1 folder layout.
- `scripts/slice_jsonl.py` - JSONL sharding.
- `scripts/merge_repair_outputs.py` - Shard merge helper.
- `scripts/memory_lookup.py` - Optional dataset memory lookup; supporting evidence only.
