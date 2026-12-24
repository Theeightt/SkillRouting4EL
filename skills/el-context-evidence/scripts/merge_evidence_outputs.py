#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    inp = Path(args.input_dir)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    for p in sorted(inp.glob("*.jsonl")):
        txt = p.read_text(encoding="utf-8").strip()
        if txt:
            parts.append(txt)
    out.write_text("\n".join(parts) + ("\n" if parts else ""), encoding="utf-8")
    print(f"[OK] merged {len(parts)} files -> {out}")

if __name__ == "__main__":
    main()
