# Candidate Backend Reference

Use this reference when selecting or auditing `SCtheta`.

## Shared Contract

All backends return a bounded `candidates` list for each mention. Retain stable entity IDs, titles, descriptions and backend scores for downstream ranking.

## theta=ner4el_alias

Use `scripts/apply_candidates.py` with a trusted NER4EL directory containing
`alias_table.pickle`, `title_dict.pickle`, `item_counts_dict.csv` and
`descriptions_dict.csv`. Install NumPy if required by the serialized KB.
Retrieval retains alias-table order and deduplicates page IDs. The score
combines inverse rank with normalized log page views. The default budget is 10.

## theta=alias_spacy

- Script: `scripts/run_spacy_recall.py`.
- Review skeleton resource: `<KB_DIR>/entities.jsonl` with `entity_id`, `title`, `desc`, and `aliases`.
- Full paper resource: an equivalent NER4EL alias table and page-statistics backend.
- Role in paper: optional lightweight alias backend.
- Scoring: context-agnostic candidate prior from alias and page statistics.

## theta=dense_blink

- Role in paper: supplementary dense backend for robustness comparison.
- Status in this review skeleton: documented as an interchangeable backend, but not bundled.
- Required behavior for replacements: read label-safe SR rows and write the shared Stage 3 schema.

## Audit Fields

Record these values for every SCtheta run:

- `theta`
- `top_k`
- input path and output path
- model/resource paths
- row count
- candidate non-empty rate
- average retained candidates
