#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--lines_per_shard", type=int, default=10)
    args = ap.parse_args()

    inp = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [x for x in inp.read_text(encoding="utf-8").splitlines() if x.strip()]
    count = 0
    for i in range(0, len(rows), args.lines_per_shard):
        shard = rows[i:i+args.lines_per_shard]
        path = out_dir / f"shard_{i // args.lines_per_shard:03d}.jsonl"
        path.write_text("\n".join(shard) + "\n", encoding="utf-8")
        count += 1
    print(f"[OK] wrote {count} shards -> {out_dir}")

if __name__ == "__main__":
    main()
