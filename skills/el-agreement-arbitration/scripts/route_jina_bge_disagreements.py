#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Route merged Jina/BGE rows into direct final predictions and disagreement tasks.

Agreement rows are written directly to the final output. Disagreement rows are
written to a separate JSONL for later LLM/human resolution.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from run_bge_reranker import wiki_url


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split merged Jina/BGE rows into final and disagreement JSONL.")
    parser.add_argument("-i", "--input", required=True, help="Merged Jina/BGE JSONL")
    parser.add_argument("--final-output", required=True, help="Rows with direct final predictions")
    parser.add_argument("--disagreement-output", required=True, help="Rows requiring later decision")
    parser.add_argument(
        "--agreement-key",
        default="id",
        choices=["id", "title", "both"],
        help="How to decide whether Jina and BGE agree",
    )
    parser.add_argument(
        "--agreement-source",
        default="jina",
        choices=["jina", "bge"],
        help="Which model's row to use when predictions agree",
    )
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


def agrees(row: Dict[str, Any], agreement_key: str) -> bool:
    agree_id = bool(row.get("jina_bge_agree_id"))
    agree_title = bool(row.get("jina_bge_agree_title"))
    if agreement_key == "id":
        return agree_id
    if agreement_key == "title":
        return agree_title
    return agree_id and agree_title


def prediction_from(row: Dict[str, Any], source: str) -> tuple[Any, str, str]:
    entity_id = row.get(f"{source}_Wikipedia_ID")
    title = row.get(f"{source}_Wikipedia_title")
    if not isinstance(title, str):
        title = ""
    url = row.get(f"{source}_Wikipedia_URL")
    if not isinstance(url, str) or not url:
        url = wiki_url(title)
    return entity_id, title, url


def build_final_row(row: Dict[str, Any], source: str, policy: str) -> Dict[str, Any]:
    entity_id, title, url = prediction_from(row, source)
    output = dict(row)
    output["Wikipedia_ID"] = entity_id
    output["Wikipedia_title"] = title or "NIL"
    output["Wikipedia_URL"] = url or "NIL"
    output["_debug_final_policy"] = policy
    output["_debug_final_source"] = source
    return output


def choice(row: Dict[str, Any], source: str, label: str) -> Dict[str, Any]:
    entity_id, title, url = prediction_from(row, source)
    top = row.get(f"{source}_top_candidate", {})
    if not isinstance(top, dict):
        top = {}
    return {
        "label": label,
        "source": source,
        "entity_id": entity_id,
        "title": title,
        "url": url,
        "stage3_rank": row.get(f"{source}_stage3_rank"),
        "score_raw": row.get(f"{source}_score_raw"),
        "combined_score_raw": row.get(f"{source}_combined_score_raw"),
        "desc": top.get("desc", "") if isinstance(top.get("desc", ""), str) else "",
        "top_candidate": top,
    }


def build_disagreement_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "query_id": row.get("query_id"),
        "doc_id": row.get("doc_id"),
        "mention": row.get("mention"),
        "context": row.get("context", ""),
        "original_context": row.get("original_context", ""),
        "enhanced_context": row.get("enhanced_context", ""),
        "jina_bge_agree_id": row.get("jina_bge_agree_id"),
        "jina_bge_agree_title": row.get("jina_bge_agree_title"),
        "choices": [
            choice(row, "bge", "A"),
            choice(row, "jina", "B"),
        ],
        "bge_candidates": row.get("bge_candidates", []),
        "jina_candidates": row.get("jina_candidates", []),
    }


def main() -> None:
    args = parse_args()
    final_path = Path(args.final_output)
    disagreement_path = Path(args.disagreement_output)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    disagreement_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    direct = 0
    disagreement = 0
    with final_path.open("w", encoding="utf-8") as final_fout, disagreement_path.open(
        "w", encoding="utf-8"
    ) as disagreement_fout:
        for row in iter_jsonl(args.input):
            total += 1
            if agrees(row, args.agreement_key):
                final_row = build_final_row(
                    row=row,
                    source=args.agreement_source,
                    policy=f"agree_{args.agreement_key}_use_{args.agreement_source}",
                )
                final_fout.write(json.dumps(final_row, ensure_ascii=False) + "\n")
                direct += 1
            else:
                disagreement_fout.write(json.dumps(build_disagreement_row(row), ensure_ascii=False) + "\n")
                disagreement += 1

    print(
        json.dumps(
            {
                "total": total,
                "direct_final_rows": direct,
                "disagreement_rows": disagreement,
                "agreement_key": args.agreement_key,
                "agreement_source": args.agreement_source,
                "final_output": str(final_path),
                "disagreement_output": str(disagreement_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
