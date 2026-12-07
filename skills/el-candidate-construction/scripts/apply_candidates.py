#!/usr/bin/env python3
"""Attach NER4EL alias-table candidates to shared EL whiteboard JSONL rows."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import re
import sys
from pathlib import Path
from typing import Any


GOLD_FIELDS = {"label_id", "Wikipedia_ID", "Wikipedia_URL", "Wikipedia_title"}
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
csv.field_size_limit(sys.maxsize)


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


def normalize_alias(text: Any) -> str:
    return " ".join(TOKEN_RE.findall(str(text or "").casefold()))


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def mention_queries(row: dict[str, Any]) -> list[str]:
    queries: list[str] = []
    for value in [row.get("mention")]:
        if isinstance(value, str) and value.strip():
            queries.append(value.strip())
    for step in row.get("meta", {}).get("sr", []) if isinstance(row.get("meta"), dict) else []:
        if not isinstance(step, dict):
            continue
        for value in [step.get("source_mention"), step.get("repaired_mention")]:
            if isinstance(value, str) and value.strip():
                queries.append(value.strip())
        aliases = step.get("mention_aliases")
        if isinstance(aliases, list):
            queries.extend(str(alias).strip() for alias in aliases if str(alias).strip())
    # The standalone SR contract records its original surface at meta.source_mention.
    meta = row.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("source_mention"), str):
        queries.append(meta["source_mention"])
    out: list[str] = []
    seen = set()
    for query in queries:
        for variant in [query, query.casefold(), normalize_alias(query)]:
            if variant and variant not in seen:
                seen.add(variant)
                out.append(variant)
    return out


def collect_candidate_ids(rows: list[dict[str, Any]], alias_table: dict[Any, Any], top_k: int) -> dict[str, list[int]]:
    by_query_id: dict[str, list[int]] = {}
    for row in rows:
        ids: list[int] = []
        seen = set()
        for query in mention_queries(row):
            for raw_id in alias_table.get(query, [])[: top_k * 2]:
                page_id = int(raw_id)
                if page_id not in seen:
                    seen.add(page_id)
                    ids.append(page_id)
                if len(ids) >= top_k:
                    break
            if len(ids) >= top_k:
                break
        by_query_id[str(row.get("query_id", ""))] = ids[:top_k]
    return by_query_id


def load_counts(path: Path, wanted: set[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                page_id = int(row.get("page_id", ""))
            except ValueError:
                continue
            if page_id in wanted:
                out[page_id] = {
                    "item_id": int(row["item_id"]) if str(row.get("item_id", "")).isdigit() else None,
                    "views": int(row["views"]) if str(row.get("views", "")).isdigit() else 0,
                    "counts": int(row["counts"]) if str(row.get("counts", "")).isdigit() else 0,
                }
    return out


def load_descriptions(path: Path, wanted: set[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                page_id = int(row.get("text_id", ""))
            except ValueError:
                continue
            if page_id in wanted:
                out[page_id] = str(row.get("text", ""))
    return out


def build_candidates(page_ids: list[int], title_dict: dict[Any, Any], counts: dict[int, dict[str, Any]], descriptions: dict[int, str]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    max_views = max([counts.get(page_id, {}).get("views", 0) for page_id in page_ids] + [1])
    for rank, page_id in enumerate(page_ids, start=1):
        stat = counts.get(page_id, {})
        views = int(stat.get("views", 0) or 0)
        score = (1.0 / rank) + (math.log1p(views) / max(math.log1p(max_views), 1.0))
        candidates.append({
            "entity_id": page_id,
            "item_id": stat.get("item_id"),
            "title": str(title_dict.get(page_id, "")),
            "desc": descriptions.get(page_id, ""),
            "score": round(float(score), 6),
            "rank": rank,
            "views": views,
            "counts": int(stat.get("counts", 0) or 0),
        })
    return candidates


def append_meta_step(meta_value: Any, step: dict[str, Any]) -> dict[str, Any]:
    meta = dict(meta_value) if isinstance(meta_value, dict) else {}
    steps = meta.get("steps")
    if not isinstance(steps, list):
        steps = [] if steps is None else [steps]
    steps.append(step)
    meta["steps"] = steps

    candidate_steps = meta.get("candidate")
    if not isinstance(candidate_steps, list):
        candidate_steps = [] if candidate_steps is None else [candidate_steps]
    candidate_steps.append(step)
    meta["candidate"] = candidate_steps
    return meta


def assert_invariants(before: dict[str, Any], after: dict[str, Any]) -> None:
    for key, value in before.items():
        if key in {"meta", "candidates"}:
            continue
        if after.get(key) != value:
            raise AssertionError(f"candidate invariant violated: field changed: {key}")
    for key in GOLD_FIELDS:
        if key in before and after.get(key) != before.get(key):
            raise AssertionError(f"candidate invariant violated: gold field changed: {key}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach NER4EL candidates to whiteboard JSONL.")
    parser.add_argument("--input", required=True, help="Input whiteboard JSONL.")
    parser.add_argument("--output", required=True, help="Output whiteboard JSONL.")
    parser.add_argument("--kb-dir", required=True, help="NER4EL KB dir with alias_table/title/descriptions/counts files.")
    parser.add_argument("-k", "--top-k", type=int, default=10)
    parser.add_argument("--source-stage", default="stage_before_candidate")
    args = parser.parse_args()

    kb_dir = Path(args.kb_dir)
    rows = list(iter_jsonl(Path(args.input)))
    alias_table = load_pickle(kb_dir / "alias_table.pickle")
    title_dict = load_pickle(kb_dir / "title_dict.pickle")

    ids_by_query = collect_candidate_ids(rows, alias_table, args.top_k)
    wanted_ids = {page_id for ids in ids_by_query.values() for page_id in ids}
    counts = load_counts(kb_dir / "item_counts_dict.csv", wanted_ids)
    descriptions = load_descriptions(kb_dir / "descriptions_dict.csv", wanted_ids)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    non_empty = 0
    avg_count = 0.0
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            query_id = str(row.get("query_id", ""))
            candidates = build_candidates(ids_by_query.get(query_id, []), title_dict, counts, descriptions)
            out = dict(row)
            out["candidates"] = candidates
            step = {
                "stage": "candidate",
                "program": "apply_candidates",
                "operation": "ner4el_alias_candidate_generation",
                "source_stage": args.source_stage,
                "theta": "ner4el_alias",
                "kb_dir": str(kb_dir),
                "top_k": args.top_k,
                "candidate_count": len(candidates),
                "no_pos": not bool(candidates),
                "output_fields": ["candidates"],
            }
            out["meta"] = append_meta_step(row.get("meta"), step)
            assert_invariants(row, out)
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")
            total += 1
            non_empty += int(bool(candidates))
            avg_count += len(candidates)

    print(json.dumps({
        "status": "ok",
        "rows": total,
        "non_empty": non_empty,
        "empty": total - non_empty,
        "avg_candidate_count": round(avg_count / max(total, 1), 4),
        "output": str(output_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
