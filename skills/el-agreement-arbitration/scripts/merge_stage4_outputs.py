#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    parts = []
    for path in sorted(input_dir.glob("*.jsonl")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            parts.append(text)

    output_path.write_text("\n".join(parts) + ("\n" if parts else ""), encoding="utf-8")
    print(f"[OK] merged {len(parts)} files -> {output_path}")


if __name__ == "__main__":
    main()
