#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merge Jina and BGE Stage 4 outputs by query_id.

The output keeps a normal Stage 4 row shape while adding explicit bge_* and
jina_* prediction fields for downstream agreement/disagreement routing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Jina and BGE Stage 4 outputs by query_id.")
    parser.add_argument("--jina", required=True, help="Jina Stage 4 output JSONL")
    parser.add_argument("--bge", required=True, help="BGE Stage 4 output JSONL")
    parser.add_argument("-o", "--output", required=True, help="Merged output JSONL")
    return parser.parse_args()


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e


def load_by_query_id(path: str) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    for row in iter_jsonl(path):
        query_id = row.get("query_id")
        if query_id is None:
            continue
        rows[str(query_id)] = row
    return rows


def top_candidate(row: Dict[str, Any]) -> Dict[str, Any]:
    candidates = row.get("candidates", [])
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        return candidates[0]
    return {}


def compact_prediction(row: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    top = top_candidate(row)
    return {
        f"{prefix}_Wikipedia_ID": row.get("Wikipedia_ID"),
        f"{prefix}_Wikipedia_title": row.get("Wikipedia_title"),
        f"{prefix}_Wikipedia_URL": row.get("Wikipedia_URL"),
        f"{prefix}_stage3_rank": row.get("_debug_stage3_rank"),
        f"{prefix}_score_raw": row.get("_debug_bge_score_raw", row.get("_debug_jina_v3_score_raw")),
        f"{prefix}_combined_score_raw": row.get("_debug_combined_score_raw"),
        f"{prefix}_selection_policy": row.get("_debug_selection_policy"),
        f"{prefix}_top_candidate": top,
        f"{prefix}_candidates": row.get("candidates", []),
    }


def merge_row(query_id: str, jina_row: Dict[str, Any], bge_row: Dict[str, Any]) -> Dict[str, Any]:
    # Use Jina as the base because it is currently the stronger single model.
    merged = dict(jina_row)
    merged["query_id"] = query_id
    merged.update(compact_prediction(jina_row, "jina"))
    merged.update(compact_prediction(bge_row, "bge"))
    merged["jina_bge_agree_id"] = str(jina_row.get("Wikipedia_ID")) == str(bge_row.get("Wikipedia_ID"))
    merged["jina_bge_agree_title"] = str(jina_row.get("Wikipedia_title")) == str(bge_row.get("Wikipedia_title"))
    merged["_debug_merge_sources"] = {
        "jina_model": jina_row.get("_debug_reranker_model"),
        "bge_model": bge_row.get("_debug_reranker_model"),
    }
    return merged


def main() -> None:
    args = parse_args()
    jina_rows = load_by_query_id(args.jina)
    bge_rows = load_by_query_id(args.bge)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    missing_bge = 0
    agree_id = 0
    with output_path.open("w", encoding="utf-8") as fout:
        for query_id, jina_row in jina_rows.items():
            bge_row = bge_rows.get(query_id)
            if bge_row is None:
                missing_bge += 1
                continue
            merged = merge_row(query_id, jina_row, bge_row)
            if merged["jina_bge_agree_id"]:
                agree_id += 1
            fout.write(json.dumps(merged, ensure_ascii=False) + "\n")
            written += 1

    print(
        json.dumps(
            {
                "jina_rows": len(jina_rows),
                "bge_rows": len(bge_rows),
                "written": written,
                "missing_bge": missing_bge,
                "agree_id": agree_id,
                "disagree_id": written - agree_id,
                "output": str(output_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
