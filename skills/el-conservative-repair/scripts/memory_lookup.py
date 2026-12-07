#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", required=True)
    ap.add_argument("--mention", required=True)
    args = ap.parse_args()
    mem = Path(args.memory)
    if not mem.exists():
        print("{}")
        return
    data = json.loads(mem.read_text(encoding="utf-8"))
    key = args.mention.strip().lower()
    hit = data.get("entries", {}).get(key)
    print(json.dumps(hit or {}, ensure_ascii=False))

if __name__ == "__main__":
    main()
