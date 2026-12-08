"""Route a batch of linking states and accept independent skill results."""
import argparse
from pathlib import Path
import json
from types import SimpleNamespace
from jev_policy import make_jev_decision, MODEL

from llm_policy import make_llm_decision
from policy import make_decision
from router_core import (RUN_ACTIONS, initial_state, iter_jsonl, load_rows_by_id,
                         merge_round, plan_routes, write_jsonl_atomic)

SKILLS = {
    "run_sr": "el-conservative-repair",
    "run_candidate": "el-candidate-construction",
    "retry_candidate_original": "el-candidate-construction",
    "run_enhance": "el-context-evidence",
    "run_reranker": "el-agreement-arbitration",
    "run_arbitration": "el-agreement-arbitration",
}


SKILL_INPUT_WHITELISTS = {
    "run_sr": ("query_id", "doc_id", "mention", "context_left", "context_right"),
    "run_enhance": ("query_id", "doc_id", "mention", "context_left", "context_right"),
    "run_candidate": ("query_id", "doc_id", "mention", "context_left", "context_right", "meta", "router_context"),
    "retry_candidate_original": ("query_id", "doc_id", "mention", "context_left", "context_right", "meta", "router_context"),
    "run_reranker": (
        "query_id", "doc_id", "mention", "context_left", "context_right",
        "context", "original_context", "enhanced_context", "candidates", "meta", "router_context",
    ),
}


def _extract_bge_top(row):
    for choice in row.get("choices", []):
        if isinstance(choice, dict) and choice.get("source") == "bge" and choice.get("entity_id") is not None:
            return {
                "entity_id": choice.get("entity_id"),
                "title": choice.get("title"),
                "url": choice.get("url"),
            }
    bge_cands = row.get("bge_candidates")
    if isinstance(bge_cands, list) and bge_cands and isinstance(bge_cands[0], dict):
        top = bge_cands[0]
        if top.get("entity_id") is not None:
            return {
                "entity_id": top.get("entity_id"),
                "title": top.get("title"),
                "url": top.get("url"),
            }
    return None


def adapt(action, row):
    if action == "run_sr":
        return {key: row[key] for key in ("mention", "meta") if key in row}
    if action == "run_enhance":
        evidence = row.get("enhanced_context") or next(
            (item["text"] for item in row.get("expansions", []) if item.get("text")), "")
        if not evidence:
            evidence = " ".join(str(row.get(k) or "") for k in
                                ("context_left", "mention", "context_right")).strip()
        return {"enhanced_context": evidence}
    if action in ("run_candidate", "retry_candidate_original"):
        return {"candidates": row["candidates"]}
    if action == "run_reranker" and "choices" in row:
        adapted = {"reranker_disagreement": row}
        bge_top = _extract_bge_top(row)
        if bge_top is not None:
            adapted["bge_reranker"] = bge_top
        return adapted
    return {"predicted_" + k: row.get(k) for k in
            ("Wikipedia_ID", "Wikipedia_title", "Wikipedia_URL")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--input", type=Path, required=True)
    init.add_argument("--policy", choices=("rules", "jev"), default="rules")
    init.add_argument("--router-model", help="Chat model for rules-guided action selection")
    init.add_argument("--router-base-url", help="Chat API base URL, e.g. http://127.0.0.1:8000/v1")
    init.add_argument("--jev-model", default=MODEL)
    for command in (init, sub.add_parser("plan"), sub.add_parser("merge")):
        command.add_argument("--run-dir", type=Path, required=True)
        if command is not init:
            command.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    root = args.run_dir
    if args.command == "init":
        states = load_rows_by_id(args.input)
        if "" in states:
            parser.error("query_id is required")
        settings = {"policy": args.policy}
        if args.policy == "jev":
            settings["model"] = args.jev_model
        if args.router_model or args.router_base_url:
            if args.policy != "rules" or not (args.router_model and args.router_base_url):
                parser.error("--router-model and --router-base-url must be used together with rules")
            settings.update(router_model=args.router_model, router_base_url=args.router_base_url)
        root.mkdir(parents=True, exist_ok=False)
        (root / "policy.json").write_text(json.dumps(settings))
        write_jsonl_atomic(root / "state-0.jsonl", map(initial_state, states.values()))
        return
    n = args.round
    states = list(iter_jsonl(root / f"state-{n-1}.jsonl"))
    batch = root / f"round-{n}"
    if args.command == "plan":
        config = root / "policy.json"
        settings = json.loads(config.read_text()) if config.exists() else {"policy": "rules"}
        if settings["policy"] == "jev":
            options = SimpleNamespace(run_dir=root, agent_model=settings["model"], agent_timeout=60,
                                      max_steps=12, max_candidate_attempts=2)
            live_evidence_ids = {str(s["query_id"]) for s in states}
            decisions = [make_jev_decision(s, n, live_evidence_ids, options) for s in states]
        elif settings.get("router_model"):
            saved = batch / "decisions.jsonl"
            decisions = (list(iter_jsonl(saved)) if saved.exists() else
                         [make_llm_decision(s, n, settings) for s in states])
        else:
            decisions = [make_decision(s, n) for s in states]
        write_jsonl_atomic(batch / "decisions.jsonl", decisions)
        for action, rows in plan_routes(states, decisions).items():
            if action == "run_arbitration":
                rows = [r["reranker_disagreement"] for r in rows]
            else:
                allowed = SKILL_INPUT_WHITELISTS[action]
                rows = [{k: r[k] for k in allowed if k in r} for r in rows]
            write_jsonl_atomic(batch / f"{action}.input.jsonl", rows)
            print(action, SKILLS[action], len(rows))
        return
    decisions = list(iter_jsonl(batch / "decisions.jsonl"))
    outputs = {}
    for action in {d["next_action"] for d in decisions} & RUN_ACTIONS.keys():
        results = load_rows_by_id(batch / f"{action}.output.jsonl")
        outputs[action] = {key: adapt(action, row) for key, row in results.items()}
    updated, traces = merge_round(states, decisions, outputs)
    write_jsonl_atomic(batch / "trace.jsonl", traces)
    write_jsonl_atomic(root / f"state-{n}.jsonl", updated)
    print(f"finished {sum(s['finished'] for s in updated)}/{len(updated)}")


if __name__ == "__main__":
    main()
