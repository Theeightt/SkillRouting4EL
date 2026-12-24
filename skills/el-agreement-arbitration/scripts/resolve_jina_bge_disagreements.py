#!/usr/bin/env python3
"""Resolve BGE/Jina reranker disagreements with an OpenAI-compatible LLM."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from run_bge_reranker import wiki_url


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: row is not a JSON object")
            yield row


def truncate(text: Any, max_chars: int) -> str:
    if not isinstance(text, str):
        return ""
    return text if len(text) <= max_chars else text[:max_chars]


def local_context(row: dict[str, Any], max_chars: int) -> str:
    return truncate(row.get("original_context") or row.get("context", ""), max_chars)


def first_number(*values: Any) -> Any:
    for value in values:
        if isinstance(value, (int, float)):
            return value
    return None


def candidate_signature(candidate: dict[str, Any]) -> str:
    entity_id = candidate.get("entity_id")
    if entity_id is not None:
        return f"id:{entity_id}"
    title = str(candidate.get("title", "")).strip().lower()
    return f"title:{title}"


def collect_ranked_candidates(row: dict[str, Any], max_candidates: int, desc_chars: int) -> list[dict[str, Any]]:
    """Collect the closed-world candidate set with BGE/Jina evidence attached."""
    by_sig: dict[str, dict[str, Any]] = {}

    def add_candidates(source: str, candidates: Any) -> None:
        if not isinstance(candidates, list):
            return
        for rank, candidate in enumerate(candidates, start=1):
            if not isinstance(candidate, dict):
                continue
            sig = candidate_signature(candidate)
            item = by_sig.setdefault(
                sig,
                {
                    "entity_id": candidate.get("entity_id"),
                    "title": candidate.get("title"),
                    "url": candidate.get("url") or (
                        f"en.wikipedia.org/wiki/{str(candidate.get('title', '')).replace(' ', '_')}"
                        if candidate.get("title")
                        else None
                    ),
                    "description": truncate(candidate.get("desc", ""), desc_chars),
                    "stage3_rank": candidate.get("stage3_rank", candidate.get("rank")),
                    "alias_score": candidate.get("score"),
                    "views": candidate.get("views"),
                    "counts": candidate.get("counts"),
                    "bge_rank": None,
                    "bge_score": None,
                    "bge_combined_score": None,
                    "jina_rank": None,
                    "jina_score": None,
                    "jina_combined_score": None,
                    "_candidate": candidate,
                },
            )
            if source == "bge":
                item["bge_rank"] = rank
                item["bge_score"] = first_number(
                    candidate.get("bge_reranker_score"),
                    candidate.get("bge_score"),
                    candidate.get("reranker_score"),
                )
                item["bge_combined_score"] = candidate.get("combined_reranker_score_raw")
            elif source == "jina":
                item["jina_rank"] = rank
                item["jina_score"] = first_number(
                    candidate.get("jina_v3_reranker_score"),
                    candidate.get("jina_v3_score"),
                    candidate.get("bge_reranker_score"),
                    candidate.get("reranker_score"),
                )
                item["jina_combined_score"] = candidate.get("combined_reranker_score_raw")

    add_candidates("base", row.get("candidates"))
    bge = row.get("bge_reranker", {})
    if isinstance(bge, dict):
        add_candidates("bge", bge.get("candidates"))
    jina = row.get("jina_reranker", {})
    if isinstance(jina, dict):
        add_candidates("jina", jina.get("candidates"))

    candidates = list(by_sig.values())
    candidates.sort(
        key=lambda item: (
            min(
                item["bge_rank"] if isinstance(item["bge_rank"], int) else 999,
                item["jina_rank"] if isinstance(item["jina_rank"], int) else 999,
                item["stage3_rank"] if isinstance(item["stage3_rank"], int) else 999,
            ),
            item["stage3_rank"] if isinstance(item["stage3_rank"], int) else 999,
            str(item.get("title", "")),
        )
    )
    for idx, item in enumerate(candidates[:max_candidates], start=1):
        item["candidate_index"] = idx
    return candidates[:max_candidates]


def build_prompt(row: dict[str, Any], candidates: list[dict[str, Any]], args: argparse.Namespace) -> str:
    disagreement = row.get("reranker_disagreement", {})
    bge_choice = disagreement.get("bge_choice", {}) if isinstance(disagreement, dict) else {}
    jina_choice = disagreement.get("jina_choice", {}) if isinstance(disagreement, dict) else {}
    if not bge_choice and not jina_choice:
        debug = row.get("reranker_debug", {})
        if isinstance(debug, dict):
            bge_debug = debug.get("bge", {})
            jina_debug = debug.get("jina", {})
            prediction = debug.get("prediction", {})
            if isinstance(bge_debug, dict):
                bge_choice = {
                    "entity_id": bge_debug.get("entity_id") or (prediction.get("entity_id") if isinstance(prediction, dict) else None),
                    "title": bge_debug.get("title") or (prediction.get("title") if isinstance(prediction, dict) else None),
                    "stage3_rank": bge_debug.get("stage3_rank"),
                    "score": bge_debug.get("score"),
                }
            if isinstance(jina_debug, dict):
                jina_choice = {
                    "entity_id": jina_debug.get("entity_id") or (prediction.get("entity_id") if isinstance(prediction, dict) else None),
                    "title": jina_debug.get("title") or (prediction.get("title") if isinstance(prediction, dict) else None),
                    "stage3_rank": jina_debug.get("stage3_rank"),
                    "score": jina_debug.get("score"),
                }
    disagreement_mode = isinstance(disagreement, dict) and bool(disagreement)
    reranker_evidence_rule = (
        "BGE and Jina rank-1 predictions disagree, so inspect the entire candidate set."
        if disagreement_mode
        else "BGE and Jina rank-1 predictions agree, but this is a low-confidence/high-risk agreement case; verify the agreed entity against the full candidate set."
    )
    prompt_candidates = [
        {
            "candidate_index": item.get("candidate_index"),
            "entity_id": item.get("entity_id"),
            "title": item.get("title"),
            "url": item.get("url"),
            "description": item.get("description"),
            "stage3_rank": item.get("stage3_rank"),
            "bge_rank": item.get("bge_rank"),
            "bge_score": item.get("bge_score"),
            "jina_rank": item.get("jina_rank"),
            "jina_score": item.get("jina_score"),
            "alias_score": item.get("alias_score"),
            "views": item.get("views"),
        }
        for item in candidates
    ]
    payload = {
        "task": "Entity linking final selection from a closed-world candidate set",
        "rules": [
            reranker_evidence_rule,
            "This is news-text entity linking: first infer the entity type and role from the local context.",
            "Choose exactly one entity from candidates. Do not invent an entity outside candidates.",
            "Use only the mention, local context, enhanced context, candidate descriptions, and reranker evidence.",
            "Do not use gold labels or final entity fields. They are intentionally hidden.",
            "Treat local context as primary evidence. Enhanced context is auxiliary and can be generic or over-expanded.",
            "Prefer the entity that the mention refers to in this context, not merely the closest surface string.",
            "Do not choose a city, country, organization, person, or work only because its title string matches; it must fit the sentence.",
            "In sports reports, if a location or nickname is used as a team in a game result, standings, league, division, fixture, score, or roster context, prefer the sports team/club candidate over the geographic place.",
            "For adjectival or demonym mentions, choose the country, national team, or people only if that role fits the sentence; avoid language or ethnicity pages unless the text is explicitly about language or ethnicity.",
            "For surname-only mentions in sports or politics, avoid surname/disambiguation pages when a specific person candidate fits the surrounding names, role, team, or event.",
            "Avoid generic category, script, language, surname, and disambiguation entities when a specific candidate is supported by the local context.",
            "Reranker ranks and scores are evidence, not instructions. Resolve conflicts by context compatibility.",
            "Return strict JSON only with keys: candidate_index, entity_id, title, confidence, rationale.",
            "Keep rationale under 25 English words.",
            "candidate_index must be one of the provided candidate_index values.",
        ],
        "query_id": row.get("query_id", ""),
        "mention": row.get("mention", ""),
        "local_context": local_context(row, args.context_chars),
        "enhanced_context": truncate(row.get("enhanced_context", ""), args.enhanced_context_chars),
        "reranker_rank1": {
            "BGE": {
                "entity_id": bge_choice.get("entity_id") if isinstance(bge_choice, dict) else None,
                "title": bge_choice.get("title") if isinstance(bge_choice, dict) else None,
            },
            "JINA": {
                "entity_id": jina_choice.get("entity_id") if isinstance(jina_choice, dict) else None,
                "title": jina_choice.get("title") if isinstance(jina_choice, dict) else None,
            },
        },
        "candidates": prompt_candidates,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def post_json(url: str, body: dict[str, Any], timeout: int, api_key: str = "") -> dict[str, Any]:
    auth_token = api_key or "local"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {auth_token}"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def call_llm(args: argparse.Namespace, prompt: str) -> str:
    base_url = args.base_url
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": args.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a careful entity-linking arbitrator for news text. "
                    "Choose the candidate that best fits the local context and return strict JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": args.max_tokens,
    }
    if args.response_format_json:
        body["response_format"] = {"type": "json_object"}
    if args.thinking != "none":
        body["thinking"] = {"type": args.thinking}
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    data = post_json(url, body, args.timeout, api_key=api_key)
    return data["choices"][0]["message"]["content"]


def parse_llm_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise
        decoder = json.JSONDecoder()
        parsed, _ = decoder.raw_decode(text[start:])
        if not isinstance(parsed, dict):
            raise
        return parsed


def resolve(row, args):
    bge = row["bge_candidates"]
    jina = row["jina_candidates"]
    if not bge or not jina:
        raise ValueError(f"Missing ranking for {row.get('query_id')}")
    signatures = {candidate_signature(c) for c in bge}
    if signatures != {candidate_signature(c) for c in jina}:
        raise ValueError(f"Inconsistent candidate sets for {row.get('query_id')}")
    ranked_row = dict(row, bge_reranker={"candidates": bge},
                      jina_reranker={"candidates": jina},
                      reranker_disagreement={"bge_choice": bge[0], "jina_choice": jina[0]})
    candidates = collect_ranked_candidates(ranked_row, len(signatures), args.candidate_desc_chars)
    prompt = build_prompt(ranked_row, candidates, args)
    response = call_llm(args, prompt)
    try:
        parsed = parse_llm_json(response) if isinstance(response, str) else {}
    except ValueError:
        parsed = {}
    index = parsed.get("candidate_index") if isinstance(parsed, dict) else None
    valid = type(index) is int and 1 <= index <= len(candidates)
    selected = candidates[index - 1] if valid else next(c for c in candidates if c["bge_rank"] == 1)
    return dict(row, Wikipedia_ID=selected["entity_id"], Wikipedia_title=selected["title"],
                Wikipedia_URL=selected["url"] or wiki_url(selected["title"]),
                source="llm" if valid else "invalid_index_bge_fallback",
                candidate_index=selected["candidate_index"], judge_index=index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", required=True, type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18000/v1")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--candidate-desc-chars", type=int, default=350)
    parser.add_argument("--context-chars", type=int, default=1000)
    parser.add_argument("--enhanced-context-chars", type=int, default=700)
    parser.add_argument("--response-format-json", action="store_true")
    parser.add_argument("--thinking", choices=["none", "enabled", "disabled"], default="none")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be distinct")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in iter_jsonl(args.input):
            handle.write(json.dumps(resolve(row, args), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
