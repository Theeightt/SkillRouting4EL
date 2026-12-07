#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute live accuracy metrics for a partially written Stage 4 output JSONL."
    )
    parser.add_argument("--pred", required=True, help="Running or finished Stage 4 prediction JSONL")
    parser.add_argument("--input", required=True, help="Prepared Stage 4 input JSONL")
    parser.add_argument("--gold", required=True, help="Gold raw_data JSONL with query_id and Wikipedia fields")
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Ignore a partially flushed tail line while the file is still being written.
                continue


def main() -> None:
    args = parse_args()
    pred_path = Path(args.pred)
    input_path = Path(args.input)
    gold_path = Path(args.gold)

    pred_rows = {row["query_id"]: row for row in iter_jsonl(pred_path)}
    qids = set(pred_rows)

    input_rows = {row["query_id"]: row for row in iter_jsonl(input_path) if row["query_id"] in qids}
    gold_rows = {row["query_id"]: row for row in iter_jsonl(gold_path) if row["query_id"] in qids}

    total_input_rows = sum(1 for _ in iter_jsonl(input_path))
    processed_rows = len(qids)

    bge_id = 0
    bge_title = 0
    s3_top1_id = 0
    s3_top1_title = 0
    nil_predictions = 0

    for qid in qids:
        pred = pred_rows[qid]
        inp = input_rows[qid]
        gold = gold_rows[qid]

        pred_id = str(pred.get("Wikipedia_ID"))
        pred_title = str(pred.get("Wikipedia_title"))
        gold_id = str(gold.get("Wikipedia_ID"))
        gold_title = str(gold.get("Wikipedia_title"))

        if pred_id == "NIL" or pred_title == "NIL":
            nil_predictions += 1
        if pred_id == gold_id:
            bge_id += 1
        if pred_title == gold_title:
            bge_title += 1

        candidates = inp.get("candidates", [])
        if candidates:
            top1 = candidates[0]
            if str(top1.get("entity_id")) == gold_id:
                s3_top1_id += 1
            if str(top1.get("title")) == gold_title:
                s3_top1_title += 1

    def pct(num: int, den: int) -> float:
        return round(num / den * 100, 2) if den else 0.0

    result = {
        "processed_rows": processed_rows,
        "total_input_rows": total_input_rows,
        "progress_pct": pct(processed_rows, total_input_rows),
        "bge_exact_acc_id_pct": pct(bge_id, processed_rows),
        "bge_exact_acc_title_pct": pct(bge_title, processed_rows),
        "stage3_top1_id_acc_pct_same_subset": pct(s3_top1_id, processed_rows),
        "stage3_top1_title_acc_pct_same_subset": pct(s3_top1_title, processed_rows),
        "delta_id_pct_points": pct(bge_id - s3_top1_id, processed_rows),
        "delta_title_pct_points": pct(bge_title - s3_top1_title, processed_rows),
        "nil_predictions": nil_predictions,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
