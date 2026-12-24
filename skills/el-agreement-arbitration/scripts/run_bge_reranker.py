#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local BGE cross-encoder reranker over prepared Stage 4 input JSONL."
    )
    parser.add_argument("-i", "--input", required=True, help="Prepared Stage 4 input JSONL")
    parser.add_argument("-o", "--output", required=True, help="Stage 4 output JSONL")
    parser.add_argument("--model-name", default=DEFAULT_MODEL, help="Hugging Face reranker model name")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Pair batch size for scoring")
    parser.add_argument("--max-length", type=int, default=512, help="Tokenizer max length")
    parser.add_argument(
        "--context-source",
        default="original_enhanced",
        choices=["legacy", "original", "enhanced", "original_enhanced"],
        help="Which context fields to include in the query",
    )
    parser.add_argument(
        "--query-mode",
        default="mention_context",
        choices=["mention_context", "mention_only", "context_only"],
        help="How to build the query text",
    )
    parser.add_argument(
        "--query-context-chars",
        type=int,
        default=1600,
        help="Max chars kept from the legacy row context when building the query",
    )
    parser.add_argument(
        "--original-context-chars",
        type=int,
        default=900,
        help="Max chars kept from original/local context when building the query",
    )
    parser.add_argument(
        "--enhanced-context-chars",
        type=int,
        default=450,
        help="Max chars kept from enhanced context when building the query",
    )
    parser.add_argument(
        "--context-window",
        default="centered",
        choices=["centered", "prefix"],
        help=(
            "How to truncate context fields. 'centered' keeps text around the "
            "mention when possible; 'prefix' preserves the old first-N-chars behavior."
        ),
    )
    parser.add_argument(
        "--passage-desc-chars",
        type=int,
        default=400,
        help="Max chars kept from candidate description when building the passage",
    )
    parser.add_argument(
        "--stage3-rank-bonus-mode",
        default="inverse",
        choices=["none", "linear", "inverse"],
        help="How much Stage 3 rank should bias the final ranking",
    )
    parser.add_argument(
        "--stage3-rank-bonus",
        type=float,
        default=0.5,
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
        default=0.0,
        help="Bonus added when normalized mention exactly matches normalized candidate title",
    )
    parser.add_argument(
        "--phrase-edge-bonus",
        type=float,
        default=0.0,
        help="Bonus added when normalized candidate title starts or ends with the normalized mention",
    )
    parser.add_argument(
        "--fallback-non-top1-below",
        type=float,
        default=None,
        help="If set, fallback to Stage 3 top-1 when BGE picks a lower-ranked candidate below this normalized score",
    )
    parser.add_argument(
        "--nil-score-threshold",
        type=float,
        default=None,
        help="If set, output NIL when top normalized score is below this threshold",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Load the model in float16 on CUDA for faster inference",
    )
    parser.add_argument("--log-every", type=int, default=100, help="Log progress every N rows")
    return parser.parse_args()


def load_backend():
    try:
        import torch
    except ImportError as e:
        raise ImportError(
            "Missing dependency 'torch'. Install torch before running the BGE reranker."
        ) from e

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "Missing dependency 'transformers'. Install transformers before running the BGE reranker."
        ) from e

    return torch, AutoModelForSequenceClassification, AutoTokenizer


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


def truncate_text(text: Any, max_chars: int) -> str:
    if not isinstance(text, str):
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def truncate_around_mention(text: Any, mention: str, max_chars: int, mode: str) -> str:
    if not isinstance(text, str):
        return ""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if mode == "prefix" or not mention:
        return text[:max_chars]

    lower_text = text.lower()
    lower_mention = mention.lower().strip()
    index = lower_text.find(lower_mention) if lower_mention else -1
    if index < 0:
        return text[:max_chars]

    mention_end = index + len(mention)
    left_budget = max(0, (max_chars - len(mention)) // 2)
    start = max(0, index - left_budget)
    end = min(len(text), start + max_chars)
    start = max(0, end - max_chars)
    return text[start:end]


def wiki_url(title: str) -> str:
    if not title:
        return ""
    return "en.wikipedia.org/wiki/" + title.replace(" ", "_")


def resolve_device(torch, device_arg: str) -> str:
    if device_arg == "cpu":
        return "cpu"
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda but CUDA is not available")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_text_field(row: Dict[str, Any], field: str) -> str:
    value = row.get(field, "")
    return value if isinstance(value, str) else ""


def build_query_context_sections(
    row: Dict[str, Any],
    mention: str,
    context_source: str,
    query_context_chars: int,
    original_context_chars: int,
    enhanced_context_chars: int,
    context_window: str,
) -> List[Tuple[str, str]]:
    legacy_context = truncate_around_mention(
        get_text_field(row, "context"),
        mention,
        query_context_chars,
        context_window,
    )
    raw_original = get_text_field(row, "original_context")
    if not raw_original:
        raw_original = " ".join(
            get_text_field(row, k).strip()
            for k in ("context_left", "mention", "context_right")
            if get_text_field(row, k).strip()
        )
    original_context = truncate_around_mention(
        raw_original,
        mention,
        original_context_chars,
        context_window,
    )
    enhanced_context = truncate_around_mention(
        get_text_field(row, "enhanced_context"),
        mention,
        enhanced_context_chars,
        context_window,
    )

    sections: List[Tuple[str, str]] = []

    if context_source == "legacy":
        if legacy_context:
            sections.append(("Context", legacy_context))
        return sections

    if not original_context and legacy_context:
        original_context = legacy_context
    if not enhanced_context and context_source in {"enhanced", "original_enhanced"} and legacy_context:
        enhanced_context = legacy_context

    if context_source == "original":
        if original_context:
            sections.append(("Local Context", original_context))
        return sections

    if context_source == "enhanced":
        if enhanced_context:
            sections.append(("Enhanced Context", enhanced_context))
        return sections

    if original_context:
        sections.append(("Local Context", original_context))
    if enhanced_context and enhanced_context != original_context:
        sections.append(("Enhanced Context", enhanced_context))
    return sections


def build_query(
    row: Dict[str, Any],
    context_source: str,
    query_mode: str,
    query_context_chars: int,
    original_context_chars: int,
    enhanced_context_chars: int,
    context_window: str,
) -> str:
    mention = row.get("mention", "")
    if not isinstance(mention, str):
        mention = ""
    context_sections = build_query_context_sections(
        row=row,
        mention=mention,
        context_source=context_source,
        query_context_chars=query_context_chars,
        original_context_chars=original_context_chars,
        enhanced_context_chars=enhanced_context_chars,
        context_window=context_window,
    )

    if query_mode == "mention_only":
        return mention.strip()
    if query_mode == "context_only":
        return "\n".join(f"{label}: {text}" for label, text in context_sections).strip()

    parts = []
    if mention.strip():
        parts.append(f"Mention: {mention.strip()}")
    for label, text in context_sections:
        if text.strip():
            parts.append(f"{label}: {text.strip()}")
    return "\n".join(parts).strip()


def build_passage(candidate: Dict[str, Any], passage_desc_chars: int) -> str:
    title = candidate.get("title", "")
    desc = truncate_text(candidate.get("desc", ""), passage_desc_chars)
    if not isinstance(title, str):
        title = ""

    parts = []
    if title.strip():
        parts.append(f"Title: {title.strip()}")
    if desc.strip():
        parts.append(f"Description: {desc.strip()}")
    return "\n".join(parts).strip()


def normalize_tokens(text: str) -> List[str]:
    normalized = text.lower().replace("–", "-")
    tokens = re.findall(r"[a-z0-9]+", normalized)
    output: List[str] = []
    for token in tokens:
        if len(token) > 3 and token.endswith("ies"):
            output.append(token[:-3] + "y")
        elif len(token) > 3 and token.endswith("s"):
            output.append(token[:-1])
        else:
            output.append(token)
    return output


def lexical_overlap_score(mention: str, title: str) -> float:
    mention_tokens = set(normalize_tokens(mention))
    title_tokens = set(normalize_tokens(title))
    if not mention_tokens or not title_tokens:
        return 0.0
    overlap = len(mention_tokens & title_tokens)
    if overlap == 0:
        return 0.0
    return overlap / len(mention_tokens)


def normalize_for_title_match(text: str) -> str:
    return " ".join(normalize_tokens(text))


def exact_title_match_score(mention: str, title: str) -> float:
    normalized_mention = normalize_for_title_match(mention)
    if not normalized_mention:
        return 0.0
    return 1.0 if normalized_mention == normalize_for_title_match(title) else 0.0


def phrase_edge_score(mention: str, title: str) -> float:
    normalized_mention = normalize_for_title_match(mention)
    normalized_title = normalize_for_title_match(title)
    if not normalized_mention or not normalized_title or normalized_mention == normalized_title:
        return 0.0
    if normalized_title.startswith(normalized_mention + " "):
        return 1.0
    if normalized_title.endswith(" " + normalized_mention):
        return 1.0
    return 0.0


def stage3_rank_bonus(stage3_rank: int, mode: str, weight: float) -> float:
    if weight <= 0.0 or stage3_rank < 1 or mode == "none":
        return 0.0
    if mode == "inverse":
        return weight / stage3_rank
    capped_rank = min(stage3_rank, 10)
    return weight * (11 - capped_rank)


def score_pairs(
    torch,
    tokenizer,
    model,
    pairs: List[List[str]],
    device: str,
    batch_size: int,
    max_length: int,
) -> Tuple[List[float], List[float]]:
    raw_scores: List[float] = []
    norm_scores: List[float] = []

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        with torch.no_grad():
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=max_length,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs, return_dict=True).logits.view(-1).float()
            probs = torch.sigmoid(logits)

        raw_scores.extend(float(x) for x in logits.cpu().tolist())
        norm_scores.extend(float(x) for x in probs.cpu().tolist())

    return raw_scores, norm_scores


def rerank_row(
    torch,
    tokenizer,
    model,
    row: Dict[str, Any],
    args: argparse.Namespace,
    device: str,
) -> Dict[str, Any]:
    query = build_query(
        row=row,
        context_source=args.context_source,
        query_mode=args.query_mode,
        query_context_chars=args.query_context_chars,
        original_context_chars=args.original_context_chars,
        enhanced_context_chars=args.enhanced_context_chars,
        context_window=args.context_window,
    )

    candidates = row.get("candidates", [])
    if not isinstance(candidates, list):
        candidates = []

    if not query or not candidates:
        output_row = dict(row)
        output_row["Wikipedia_ID"] = "NIL"
        output_row["Wikipedia_title"] = "NIL"
        output_row["Wikipedia_URL"] = "NIL"
        output_row["_debug_stage3_rank"] = -1
        output_row["_debug_bge_score"] = 0.0
        output_row["_debug_bge_score_raw"] = 0.0
        output_row["_debug_reranker_model"] = args.model_name
        return output_row

    pairs: List[List[str]] = []
    cleaned_candidates: List[Dict[str, Any]] = []
    for index, candidate in enumerate(candidates, start=1):
        if not isinstance(candidate, dict):
            continue
        passage = build_passage(candidate, args.passage_desc_chars)
        if not passage:
            continue
        cleaned_candidates.append(dict(candidate))
        pairs.append([query, passage])

    output_row = dict(row)
    if not pairs:
        output_row["Wikipedia_ID"] = "NIL"
        output_row["Wikipedia_title"] = "NIL"
        output_row["Wikipedia_URL"] = "NIL"
        output_row["_debug_stage3_rank"] = -1
        output_row["_debug_bge_score"] = 0.0
        output_row["_debug_bge_score_raw"] = 0.0
        output_row["_debug_reranker_model"] = args.model_name
        output_row["candidates"] = []
        return output_row

    raw_scores, norm_scores = score_pairs(
        torch=torch,
        tokenizer=tokenizer,
        model=model,
        pairs=pairs,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    mention = row.get("mention", "")
    if not isinstance(mention, str):
        mention = ""

    reranked_candidates: List[Dict[str, Any]] = []
    for stage3_rank, (candidate, raw_score, norm_score) in enumerate(
        zip(cleaned_candidates, raw_scores, norm_scores),
        start=1,
    ):
        lexical_overlap = lexical_overlap_score(mention, candidate.get("title", ""))
        lexical_bonus = args.lexical_overlap_bonus * lexical_overlap
        exact_title_match = exact_title_match_score(mention, candidate.get("title", ""))
        exact_title_match_bonus = args.exact_title_match_bonus * exact_title_match
        phrase_edge = phrase_edge_score(mention, candidate.get("title", ""))
        phrase_edge_bonus = args.phrase_edge_bonus * phrase_edge
        rank_bonus = stage3_rank_bonus(
            stage3_rank=stage3_rank,
            mode=args.stage3_rank_bonus_mode,
            weight=args.stage3_rank_bonus,
        )
        combined_score = raw_score + lexical_bonus + exact_title_match_bonus + phrase_edge_bonus + rank_bonus
        updated = dict(candidate)
        updated["stage3_rank"] = stage3_rank
        updated["bge_reranker_score_raw"] = raw_score
        updated["bge_reranker_score"] = norm_score
        updated["mention_title_overlap"] = lexical_overlap
        updated["mention_title_lexical_bonus"] = lexical_bonus
        updated["exact_title_match"] = exact_title_match
        updated["exact_title_match_bonus"] = exact_title_match_bonus
        updated["phrase_edge_match"] = phrase_edge
        updated["phrase_edge_bonus"] = phrase_edge_bonus
        updated["stage3_rank_bonus"] = rank_bonus
        updated["combined_reranker_score_raw"] = combined_score
        reranked_candidates.append(updated)

    reranked_candidates.sort(
        key=lambda item: (
            item["combined_reranker_score_raw"],
            item["bge_reranker_score_raw"],
            item["bge_reranker_score"],
        ),
        reverse=True,
    )
    output_row["candidates"] = reranked_candidates

    top_candidate = reranked_candidates[0]
    stage3_top1_candidate = next(
        (candidate for candidate in reranked_candidates if int(candidate.get("stage3_rank", -1) or -1) == 1),
        None,
    )
    final_candidate = top_candidate
    selection_policy = "combined_score"
    top_score = float(top_candidate.get("bge_reranker_score", 0.0) or 0.0)
    if (
        args.fallback_non_top1_below is not None
        and stage3_top1_candidate is not None
        and int(top_candidate.get("stage3_rank", -1) or -1) > 1
        and top_score < args.fallback_non_top1_below
    ):
        final_candidate = stage3_top1_candidate
        selection_policy = "fallback_stage3_top1_low_confidence"

    final_score = float(final_candidate.get("bge_reranker_score", 0.0) or 0.0)
    if args.nil_score_threshold is not None and final_score < args.nil_score_threshold:
        output_row["Wikipedia_ID"] = "NIL"
        output_row["Wikipedia_title"] = "NIL"
        output_row["Wikipedia_URL"] = "NIL"
    else:
        output_row["Wikipedia_ID"] = final_candidate.get("entity_id")
        output_row["Wikipedia_title"] = final_candidate.get("title", "") or "NIL"
        output_row["Wikipedia_URL"] = wiki_url(output_row["Wikipedia_title"])

    output_row["_debug_stage3_rank"] = int(final_candidate.get("stage3_rank", -1) or -1)
    output_row["_debug_bge_score"] = final_score
    output_row["_debug_bge_score_raw"] = float(final_candidate.get("bge_reranker_score_raw", 0.0) or 0.0)
    output_row["_debug_combined_score_raw"] = float(final_candidate.get("combined_reranker_score_raw", 0.0) or 0.0)
    output_row["_debug_stage3_rank_bonus"] = float(final_candidate.get("stage3_rank_bonus", 0.0) or 0.0)
    output_row["_debug_mention_title_overlap"] = float(final_candidate.get("mention_title_overlap", 0.0) or 0.0)
    output_row["_debug_exact_title_match"] = float(final_candidate.get("exact_title_match", 0.0) or 0.0)
    output_row["_debug_phrase_edge_match"] = float(final_candidate.get("phrase_edge_match", 0.0) or 0.0)
    output_row["_debug_selection_policy"] = selection_policy
    output_row["_debug_reranker_model"] = args.model_name
    return output_row


def main() -> None:
    args = parse_args()
    torch, AutoModelForSequenceClassification, AutoTokenizer = load_backend()
    device = resolve_device(torch, args.device)

    model_kwargs = {}
    if args.fp16:
        if device != "cuda":
            raise RuntimeError("--fp16 can only be used with CUDA")
        model_kwargs["torch_dtype"] = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        **model_kwargs,
    )
    model.to(device)
    model.eval()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    nil_count = 0
    with output_path.open("w", encoding="utf-8") as fout:
        for row in iter_jsonl(str(input_path)):
            updated_row = rerank_row(
                torch=torch,
                tokenizer=tokenizer,
                model=model,
                row=row,
                args=args,
                device=device,
            )
            fout.write(json.dumps(updated_row, ensure_ascii=False) + "\n")
            processed += 1
            if updated_row.get("Wikipedia_title") == "NIL":
                nil_count += 1

            if args.log_every > 0 and processed % args.log_every == 0:
                print(
                    json.dumps(
                        {
                            "processed": processed,
                            "nil": nil_count,
                            "device": device,
                            "model": args.model_name,
                        },
                        ensure_ascii=False,
                    )
                )

    print(
        json.dumps(
            {
                "processed": processed,
                "nil": nil_count,
                "device": device,
                "model": args.model_name,
                "output": str(output_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
