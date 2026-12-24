#!/usr/bin/env python3
"""Offline replay for a recorded SkillRouting4EL run (no GPU or API key required).

Re-executes the deterministic three-gate router over the input mentions using the
recorded skill outputs for each round, then verifies round decisions and final
prediction SHA256 against the recorded evaluation manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_ROUTER_DIR = str(Path(__file__).resolve().parent)
if _ROUTER_DIR not in sys.path:
    sys.path.insert(0, _ROUTER_DIR)

from policy import make_decision
from route import adapt
from router_core import RUN_ACTIONS, initial_state, iter_jsonl, load_rows_by_id, merge_round


def replay(
    input_path: Path,
    recorded_run_dir: Path,
    evaluation_path: Path | None = None,
    max_rounds: int = 5,
) -> dict:
    mentions = load_rows_by_id(input_path)
    states = [initial_state(row) for row in mentions.values()]

    round_summaries = []
    for round_no in range(1, max_rounds + 1):
        round_dir = recorded_run_dir / f"round-{round_no}"
        decisions = [make_decision(state, round_no) for state in states]

        recorded_decisions_path = round_dir / "decisions.jsonl"
        if recorded_decisions_path.is_file():
            recorded = {
                str(r["query_id"]): r["next_action"]
                for r in iter_jsonl(recorded_decisions_path)
            }
            replayed = {str(d["query_id"]): d["next_action"] for d in decisions}
            if replayed != recorded:
                diffs = {
                    qid: (recorded.get(qid), replayed.get(qid))
                    for qid in sorted(set(recorded) | set(replayed))
                    if recorded.get(qid) != replayed.get(qid)
                }
                raise AssertionError(
                    f"Round {round_no} decisions mismatch ({len(diffs)} rows): {list(diffs.items())[:5]}"
                )

        outputs = {}
        active_actions = sorted({d["next_action"] for d in decisions} & RUN_ACTIONS.keys())
        for action in active_actions:
            out_path = round_dir / f"{action}.output.jsonl"
            if not out_path.is_file():
                raise FileNotFoundError(f"Missing recorded skill output: {out_path}")
            rows = load_rows_by_id(out_path)
            outputs[action] = {qid: adapt(action, row) for qid, row in rows.items()}

        states, _traces = merge_round(states, decisions, outputs)
        finished = sum(1 for s in states if s.get("finished"))
        round_summaries.append({
            "round": round_no,
            "actions": active_actions,
            "finished": finished,
            "total": len(states),
        })

    pred_lines = "".join(
        json.dumps({"query_id": s["query_id"], "prediction": s.get("prediction")}) + "\n"
        for s in states
    )
    actual_sha256 = hashlib.sha256(pred_lines.encode("utf-8")).hexdigest()

    expected_sha256 = None
    if evaluation_path is not None and evaluation_path.is_file():
        expected_sha256 = json.loads(evaluation_path.read_text(encoding="utf-8")).get("prediction_sha256")
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise AssertionError(
                f"Prediction SHA256 mismatch: expected {expected_sha256}, got {actual_sha256}"
            )

    total_skill_calls = sum(int(s["router"]["cost"].get("skill_calls", 0)) for s in states)
    total_llm_calls = sum(int(s["router"]["cost"].get("llm_calls", 0)) for s in states)
    total_reranker_calls = sum(int(s["router"]["cost"].get("reranker_calls", 0)) for s in states)

    return {
        "mentions": len(states),
        "finished": sum(1 for s in states if s.get("finished")),
        "predictions": sum(1 for s in states if s.get("prediction") is not None),
        "prediction_sha256": actual_sha256,
        "sha256_verified": bool(expected_sha256 and actual_sha256 == expected_sha256),
        "total_skill_calls": total_skill_calls,
        "total_llm_calls": total_llm_calls,
        "total_reranker_calls": total_reranker_calls,
        "rounds": round_summaries,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "examples/ace2004/mentions.jsonl",
        help="Input mentions JSONL",
    )
    parser.add_argument(
        "--recorded-run",
        type=Path,
        default=repo_root / "examples/ace2004/run",
        help="Recorded run directory containing round-1..N outputs",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=repo_root / "examples/ace2004/evaluation.json",
        help="Optional evaluation.json containing prediction_sha256",
    )
    parser.add_argument("--rounds", type=int, default=5, help="Number of rounds to replay")
    args = parser.parse_args()

    summary = replay(args.input, args.recorded_run, args.evaluation, args.rounds)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
