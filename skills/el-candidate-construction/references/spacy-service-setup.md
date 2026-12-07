# Alias Backend Setup

The review skeleton includes a lightweight `alias_spacy` script that reads a
JSONL entity KB directly. It does not require a running service.

## KB JSONL

Each row should contain:

```json
{
  "entity_id": "stable-id",
  "title": "Entity title",
  "desc": "Short description",
  "aliases": ["Alias", "Alternate surface"]
}
```

## Candidate Construction

```bash
python skills/el-candidate-construction/scripts/run_spacy_recall.py \
  --input <RUN_DIR>/stage1/<DATASET>.stage1.jsonl \
  --output <RUN_DIR>/stage3/<DATASET>.stage3.alias_spacy.jsonl \
  --kb-jsonl <KB_DIR>/entities.jsonl \
  --top-k 20
```

This script is intentionally small. For paper-scale reproduction, replace it
with an equivalent NER4EL or Wikipedia alias backend that writes the same
SCtheta output schema.

Use `tools/kb/build_alias_kb.py` to build `<KB_DIR>/entities.jsonl` from an
already extracted public entity dump.
