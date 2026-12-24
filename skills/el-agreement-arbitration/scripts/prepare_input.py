#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize a clean Stage 4 reranker input from Stage 2 expansions + Stage 3 candidates."
    )
    parser.add_argument("--stage2_input", help="Path to stage2 output JSONL")
    parser.add_argument("--stage3_input", required=True, help="Path to stage3 output JSONL")
    parser.add_argument("--output", required=True, help="Path to prepared stage4 input JSONL")
    parser.add_argument("--top_k", type=int, default=10, help="Keep only the first top-k candidates")
    parser.add_argument(
        "--max_context_chars",
        type=int,
        default=4000,
        help="Truncate enhanced context to at most this many chars",
    )
    parser.add_argument(
        "--dedupe_query_ids",
        action="store_true",
        help=(
            "Keep only the first row for duplicate query_id values. "
            "Stage3 duplicate query_id rows are also indexed by first occurrence."
        ),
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


def get_query_id(row: Dict[str, Any]) -> Optional[str]:
    query_id = row.get("query_id")
    if query_id is None:
        query_id = row.get("id")
    if query_id is None:
        return None
    return str(query_id)


def truncate_text(text: str, max_chars: int) -> str:
    if not isinstance(text, str):
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def find_deepseek_expansion_text(stage2_row: Dict[str, Any]) -> str:
    expansions = stage2_row.get("expansions", [])
    if not isinstance(expansions, list):
        return ""

    for item in expansions:
        if not isinstance(item, dict):
            continue
        if item.get("llm") == "deepseek-chat":
            text = item.get("text", "")
            return text if isinstance(text, str) else ""
    return ""


def find_original_context(stage2_row: Dict[str, Any], stage3_row: Dict[str, Any]) -> str:
    original_context = stage2_row.get("original_context", "")
    if isinstance(original_context, str) and original_context:
        return original_context

    fallback_context = stage3_row.get("context", "")
    if isinstance(fallback_context, str) and fallback_context:
        return fallback_context
    return " ".join(str(stage3_row.get(k) or "") for k in ("context_left", "mention", "context_right")).strip()


def load_stage3_index(stage3_path: str, dedupe_query_ids: bool = False) -> tuple[Dict[str, Dict[str, Any]], int]:
    index: Dict[str, Dict[str, Any]] = {}
    duplicate_query_ids = 0
    for row in iter_jsonl(stage3_path):
        query_id = get_query_id(row)
        if query_id is None:
            continue
        if dedupe_query_ids and query_id in index:
            duplicate_query_ids += 1
            continue
        if query_id in index:
            duplicate_query_ids += 1
        index[query_id] = row
    return index, duplicate_query_ids


def clean_candidates(stage3_row: Dict[str, Any], top_k: int) -> List[Dict[str, Any]]:
    candidates = stage3_row.get("candidates", [])
    if not isinstance(candidates, list):
        return []

    cleaned: List[Dict[str, Any]] = []
    for cand in candidates[:top_k]:
        if not isinstance(cand, dict):
            continue
        cleaned.append(
            {
                "entity_id": cand.get("entity_id"),
                "item_id": cand.get("item_id"),
                "title": cand.get("title", "") if isinstance(cand.get("title"), str) else "",
                "desc": cand.get("desc", "") if isinstance(cand.get("desc"), str) else "",
                "score": cand.get("score"),
            }
        )
    return cleaned


def build_output_row(
    query_id: str,
    stage3_row: Dict[str, Any],
    original_context: str,
    enhanced_context: str,
    top_k: int,
) -> Dict[str, Any]:
    doc_id = stage3_row.get("doc_id", "")
    if not isinstance(doc_id, str) or not doc_id:
        doc_id = query_id.split(":")[0] if ":" in query_id else query_id

    mention = stage3_row.get("mention", "")
    if not isinstance(mention, str):
        mention = ""

    no_pos = stage3_row.get("no_pos", False)
    if not isinstance(no_pos, bool):
        no_pos = False

    return {
        "query_id": query_id,
        "doc_id": doc_id,
        "mention": mention,
        "context": enhanced_context,
        "original_context": original_context,
        "enhanced_context": enhanced_context,
        "no_pos": no_pos,
        "candidates": clean_candidates(stage3_row, top_k),
    }


def main() -> None:
    args = parse_args()
    stage3_index, duplicate_stage3_query_ids = load_stage3_index(
        args.stage3_input,
        dedupe_query_ids=args.dedupe_query_ids,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    written = 0
    missing_query_id = 0
    missing_stage3 = 0
    missing_context = 0
    empty_candidates = 0
    duplicate_stage2_query_ids_skipped = 0
    seen_stage2_query_ids: set[str] = set()

    with output_path.open("w", encoding="utf-8") as fout:
        for stage2_row in iter_jsonl(args.stage2_input or args.stage3_input):
            total += 1

            query_id = get_query_id(stage2_row)
            if query_id is None:
                missing_query_id += 1
                continue

            if args.dedupe_query_ids:
                if query_id in seen_stage2_query_ids:
                    duplicate_stage2_query_ids_skipped += 1
                    continue
                seen_stage2_query_ids.add(query_id)

            stage3_row = stage3_index.get(query_id)
            if stage3_row is None:
                missing_stage3 += 1
                continue

            original_context = truncate_text(
                find_original_context(stage2_row, stage3_row),
                args.max_context_chars,
            )
            enhanced_context = truncate_text(
                stage2_row.get("enhanced_context") or find_deepseek_expansion_text(stage2_row),
                args.max_context_chars,
            )
            if not original_context and not enhanced_context:
                missing_context += 1
                continue

            output_row = build_output_row(
                query_id=query_id,
                stage3_row=stage3_row,
                original_context=original_context,
                enhanced_context=enhanced_context,
                top_k=args.top_k,
            )
            if not output_row["candidates"]:
                empty_candidates += 1
                continue

            fout.write(json.dumps(output_row, ensure_ascii=False) + "\n")
            written += 1

    print(
        json.dumps(
            {
                "stage2_rows": total,
                "written_rows": written,
                "missing_query_id": missing_query_id,
                "missing_stage3": missing_stage3,
                "missing_context": missing_context,
                "empty_candidates": empty_candidates,
                "duplicate_stage3_query_ids": duplicate_stage3_query_ids,
                "duplicate_stage2_query_ids_skipped": duplicate_stage2_query_ids_skipped,
                "dedupe_query_ids": args.dedupe_query_ids,
                "output": str(output_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
