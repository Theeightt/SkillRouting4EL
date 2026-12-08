#!/usr/bin/env python3
"""Build bounded alias candidates from a lightweight JSONL entity KB.

This lightweight implementation preserves the SCtheta JSONL contract without
shipping benchmark KB assets. It accepts a public or user-built KB JSONL with
fields:
  entity_id, title, desc, aliases

The full paper experiments used a larger NER4EL alias backend. Users can
replace this script with an equivalent backend as long as the output schema is
unchanged.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def normalize(text: Any) -> str:
    return " ".join(TOKEN_RE.findall(str(text or "").casefold()))


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc


def load_kb(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in iter_jsonl(path):
        title = str(row.get("title", "")).strip()
        if not title:
            continue
        aliases = row.get("aliases", [])
        if isinstance(aliases, str):
            aliases = [aliases]
        if not isinstance(aliases, list):
            aliases = []
        surfaces = [title, *[str(alias) for alias in aliases]]
        rows.append(
            {
                "entity_id": row.get("entity_id", title),
                "item_id": row.get("item_id"),
                "title": title,
                "desc": str(row.get("desc", "")),
                "surfaces": {normalize(surface) for surface in surfaces if normalize(surface)},
            }
        )
    return rows


def build_context(row: dict[str, Any]) -> str:
    return " ".join(
        str(row.get(key, "")).strip()
        for key in ("context_left", "mention", "context_right")
        if str(row.get(key, "")).strip()
    )


def rank_candidates(mention: str, kb_rows: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    mention_norm = normalize(mention)
    if not mention_norm:
        return []
    mention_tokens = set(mention_norm.split())
    ranked: list[tuple[float, dict[str, Any]]] = []
    for entity in kb_rows:
        exact = mention_norm in entity["surfaces"]
        surface_tokens: set[str] = set()
        for surface in entity["surfaces"]:
            surface_tokens.update(surface.split())
        overlap = len(mention_tokens & surface_tokens) / max(len(mention_tokens), 1)
        if not exact and overlap == 0:
            continue
        score = (1.0 if exact else 0.0) + overlap
        ranked.append((score, entity))
    ranked.sort(key=lambda item: (item[0], item[1]["title"]), reverse=True)
    return [
        {
            "entity_id": entity["entity_id"],
            "item_id": entity["item_id"],
            "title": entity["title"],
            "desc": entity["desc"],
            "score": round(float(score), 6),
        }
        for score, entity in ranked[:top_k]
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build bounded alias candidates for SCtheta.")
    parser.add_argument("-i", "--input", required=True, help="SR output JSONL")
    parser.add_argument("-o", "--output", required=True, help="SCtheta output JSONL")
    parser.add_argument("--kb-jsonl", required=True, help="Entity KB JSONL")
    parser.add_argument("-k", "--top-k", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    kb_rows = load_kb(Path(args.kb_jsonl))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for row in iter_jsonl(Path(args.input)):
            query_id = str(row.get("query_id", ""))
            mention = str(row.get("mention", ""))
            candidates = rank_candidates(mention, kb_rows, args.top_k)
            out = {
                "query_id": query_id,
                "doc_id": str(row.get("doc_id", query_id)),
                "mention": mention,
                "context": build_context(row),
                "no_pos": not bool(candidates),
                "candidates": candidates,
                "meta": {"stage": "SCtheta", "theta": "alias_spacy", "top_k": args.top_k},
            }
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")
            written += 1
    print(json.dumps({"written_rows": written, "output": str(output_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
