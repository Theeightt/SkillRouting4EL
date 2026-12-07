#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from run_bge_reranker import (
    exact_title_match_score,
    lexical_overlap_score,
    phrase_edge_score,
    stage3_rank_bonus,
    wiki_url,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Postprocess an existing BGE Stage 4 output using saved raw scores."
    )
    parser.add_argument("-i", "--input", required=True, help="BGE Stage 4 JSONL with candidate raw scores")
    parser.add_argument("-o", "--output", required=True, help="Postprocessed Stage 4 JSONL")
    parser.add_argument(
        "--stage3-rank-bonus-mode",
        default="inverse",
        choices=["none", "linear", "inverse"],
        help="How much Stage 3 rank should bias the final ranking",
    )
    parser.add_argument(
        "--stage3-rank-bonus",
        type=float,
        default=2.0,
        help="Weight for the Stage 3 rank prior added to the BGE raw score",
    )
    parser.add_argument(
        "--lexical-overlap-bonus",
        type=float,
        default=0.05,
        help="Weight for mention-title lexical overlap added to the BGE raw score",
    )
    parser.add_argument(
        "--exact-title-match-bonus",
        type=float,
        default=1.0,
        help="Bonus added when normalized mention exactly matches normalized candidate title",
    )
    parser.add_argument(
        "--phrase-edge-bonus",
        type=float,
        default=0.2,
        help="Bonus added when normalized candidate title starts or ends with the normalized mention",
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e


def rerank_candidates(row: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:
    mention = row.get("mention", "")
    if not isinstance(mention, str):
        mention = ""

    reranked: List[Dict[str, Any]] = []
    candidates = row.get("candidates", [])
    if not isinstance(candidates, list):
        return reranked

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue

        updated = dict(candidate)
        title = updated.get("title", "")
        if not isinstance(title, str):
            title = ""

        raw_score = float(updated.get("bge_reranker_score_raw", 0.0) or 0.0)
        norm_score = float(updated.get("bge_reranker_score", 0.0) or 0.0)
        stage3_rank = int(updated.get("stage3_rank", -1) or -1)

        lexical_overlap = lexical_overlap_score(mention, title)
        lexical_bonus = args.lexical_overlap_bonus * lexical_overlap
        exact_title_match = exact_title_match_score(mention, title)
        exact_title_match_bonus = args.exact_title_match_bonus * exact_title_match
        phrase_edge = phrase_edge_score(mention, title)
        phrase_edge_bonus = args.phrase_edge_bonus * phrase_edge
        rank_bonus = stage3_rank_bonus(
            stage3_rank=stage3_rank,
            mode=args.stage3_rank_bonus_mode,
            weight=args.stage3_rank_bonus,
        )

        updated["bge_reranker_score_raw"] = raw_score
        updated["bge_reranker_score"] = norm_score
        updated["mention_title_overlap"] = lexical_overlap
        updated["mention_title_lexical_bonus"] = lexical_bonus
        updated["exact_title_match"] = exact_title_match
        updated["exact_title_match_bonus"] = exact_title_match_bonus
        updated["phrase_edge_match"] = phrase_edge
        updated["phrase_edge_bonus"] = phrase_edge_bonus
        updated["stage3_rank_bonus"] = rank_bonus
        updated["combined_reranker_score_raw"] = (
            raw_score
            + lexical_bonus
            + exact_title_match_bonus
            + phrase_edge_bonus
            + rank_bonus
        )
        reranked.append(updated)

    reranked.sort(
        key=lambda item: (
            item.get("combined_reranker_score_raw", 0.0),
            item.get("bge_reranker_score_raw", 0.0),
            item.get("bge_reranker_score", 0.0),
        ),
        reverse=True,
    )
    return reranked


def update_prediction(row: Dict[str, Any], candidates: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    row["candidates"] = candidates
    if not candidates:
        row["Wikipedia_ID"] = "NIL"
        row["Wikipedia_title"] = "NIL"
        row["Wikipedia_URL"] = "NIL"
        row["_debug_selection_policy"] = "postprocess_no_candidates"
        return

    top = candidates[0]
    title = top.get("title", "") if isinstance(top.get("title", ""), str) else ""
    row["Wikipedia_ID"] = top.get("entity_id")
    row["Wikipedia_title"] = title or "NIL"
    row["Wikipedia_URL"] = wiki_url(row["Wikipedia_title"])
    row["_debug_stage3_rank"] = int(top.get("stage3_rank", -1) or -1)
    row["_debug_bge_score"] = float(top.get("bge_reranker_score", 0.0) or 0.0)
    row["_debug_bge_score_raw"] = float(top.get("bge_reranker_score_raw", 0.0) or 0.0)
    row["_debug_combined_score_raw"] = float(top.get("combined_reranker_score_raw", 0.0) or 0.0)
    row["_debug_stage3_rank_bonus"] = float(top.get("stage3_rank_bonus", 0.0) or 0.0)
    row["_debug_mention_title_overlap"] = float(top.get("mention_title_overlap", 0.0) or 0.0)
    row["_debug_exact_title_match"] = float(top.get("exact_title_match", 0.0) or 0.0)
    row["_debug_phrase_edge_match"] = float(top.get("phrase_edge_match", 0.0) or 0.0)
    row["_debug_selection_policy"] = "postprocess_combined_score"
    row["_debug_postprocess_config"] = {
        "stage3_rank_bonus_mode": args.stage3_rank_bonus_mode,
        "stage3_rank_bonus": args.stage3_rank_bonus,
        "lexical_overlap_bonus": args.lexical_overlap_bonus,
        "exact_title_match_bonus": args.exact_title_match_bonus,
        "phrase_edge_bonus": args.phrase_edge_bonus,
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with output_path.open("w", encoding="utf-8") as fout:
        for row in iter_jsonl(input_path):
            updated = dict(row)
            update_prediction(updated, rerank_candidates(updated, args), args)
            fout.write(json.dumps(updated, ensure_ascii=False) + "\n")
            written += 1

    print(
        json.dumps(
            {
                "written": written,
                "output": str(output_path),
                "stage3_rank_bonus_mode": args.stage3_rank_bonus_mode,
                "stage3_rank_bonus": args.stage3_rank_bonus,
                "lexical_overlap_bonus": args.lexical_overlap_bonus,
                "exact_title_match_bonus": args.exact_title_match_bonus,
                "phrase_edge_bonus": args.phrase_edge_bonus,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
