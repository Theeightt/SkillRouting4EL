#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--lines_per_shard", type=int, default=20)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [line for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    count = 0
    for start in range(0, len(rows), args.lines_per_shard):
        shard = rows[start : start + args.lines_per_shard]
        shard_path = output_dir / f"shard_{start // args.lines_per_shard:03d}.jsonl"
        shard_path.write_text("\n".join(shard) + "\n", encoding="utf-8")
        count += 1

    print(f"[OK] wrote {count} shards -> {output_dir}")


if __name__ == "__main__":
    main()
