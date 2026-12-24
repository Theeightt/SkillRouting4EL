#!/usr/bin/env python3
"""Pure state, routing, planning, and merge logic for the dynamic EL router."""

from __future__ import annotations

from mention_gate import is_abbreviation_like
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable


STAGES = ("sr", "enhance", "candidate", "reranker", "arbitration")
RUN_ACTIONS = {
    "run_sr": "sr",
    "run_enhance": "enhance",
    "run_candidate": "candidate",
    "retry_candidate_original": "candidate",
    "run_reranker": "reranker",
    "run_arbitration": "arbitration",
}
SYNTHETIC_ACTIONS = {
    "skip_sr",
    "skip_enhance",
    "finish_candidate_failure",
    "finish_max_steps",
    "done",
}
INTERNAL_FIELDS = {
    "original_mention",
    "current_mention",
    "original_context",
    "status",
    "attempts",
    "candidate_input_source",
    "next_action",
    "finished",
    "terminal_reason",
    "router",
}


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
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


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def local_context(row: dict[str, Any]) -> str:
    return " ".join(
        str(row.get(key, "")).strip()
        for key in ("context_left", "mention", "context_right")
        if str(row.get(key, "")).strip()
    )


def initial_state(row: dict[str, Any]) -> dict[str, Any]:
    mention = str(row.get("mention", ""))
    state = dict(row)
    state.update({
        "original_mention": mention,
        "current_mention": mention,
        "original_context": local_context(row),
        "status": {stage: "pending" for stage in STAGES},
        "attempts": {stage: 0 for stage in STAGES},
        "candidate_input_source": None,
        "next_action": None,
        "finished": False,
        "terminal_reason": None,
        "router": {
            "version": "v1",
            "step": 0,
            "route": [],
            "last_reason_codes": [],
            "cost": {"llm_calls": 0, "reranker_calls": 0, "skill_calls": 0},
        },
    })
    return state


def abbreviation_like(state):
    row = dict(state, mention=state.get("current_mention", state.get("mention", "")))
    eligible, details = is_abbreviation_like(row)
    return eligible, details["gate_reason"]


def route_row(state: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    action = str(decision["next_action"])
    row = {key: value for key, value in state.items() if key not in INTERNAL_FIELDS}
    mention_source = decision.get("parameters", {}).get("mention_source", "current_mention")
    if mention_source == "original_mention":
        row["mention"] = state.get("original_mention", state.get("mention", ""))
    else:
        row["mention"] = state.get("current_mention", state.get("mention", ""))
    row["router_context"] = {
        "round": decision["round"],
        "step": decision["step"],
        "action": action,
        "reason_codes": decision["reason_codes"],
        "mention_source": mention_source,
    }
    return row


def plan_routes(
    states: list[dict[str, Any]], decisions: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    by_id = {str(state.get("query_id", "")): state for state in states}
    routes: dict[str, list[dict[str, Any]]] = {}
    for decision in decisions:
        action = str(decision["next_action"])
        if action not in RUN_ACTIONS:
            continue
        query_id = str(decision.get("query_id", ""))
        if query_id not in by_id:
            raise ValueError(f"decision references unknown query_id: {query_id}")
        routes.setdefault(action, []).append(route_row(by_id[query_id], decision))
    return routes


def load_rows_by_id(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path):
        query_id = str(row.get("query_id", ""))
        if query_id in rows:
            raise ValueError(f"duplicate query_id in {path}: {query_id}")
        rows[query_id] = row
    return rows


def merge_round(
    states: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    outputs: dict[str, dict[str, dict[str, Any]]],
    arbitration_fallback: str = "bge",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    decisions_by_id = {str(row.get("query_id", "")): row for row in decisions}
    next_states: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    for prior in states:
        query_id = str(prior.get("query_id", ""))
        decision = decisions_by_id.get(query_id)
        if decision is None:
            raise ValueError(f"missing decision for query_id: {query_id}")
        action = str(decision["next_action"])
        stage_output = outputs.get(action, {}).get(query_id)
        if action in RUN_ACTIONS and stage_output is None:
            raise ValueError(f"missing {action} output for query_id: {query_id}")
        state, trace = apply_result(prior, decision, stage_output, arbitration_fallback)
        assert_state_invariants(prior, state)
        next_states.append(state)
        traces.append(trace)
    return next_states, traces


SR_MIN_CONFIDENCE = 0.65


def _parse_confidence(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(conf) or math.isinf(conf):
        return None
    return conf


def accept_sr_output(state: dict[str, Any], prior: dict[str, Any]) -> None:
    meta = state.get("meta")
    if not isinstance(meta, dict):
        return
    history = meta.get("sr")
    if isinstance(history, list) and history and isinstance(history[-1], dict):
        step = history[-1]
        if not step.get("mention_updated"):
            return
        details = step.get("details") if isinstance(step.get("details"), dict) else {}
        parsed = details.get("parsed") if isinstance(details.get("parsed"), dict) else {}
        confidence = _parse_confidence(parsed.get("confidence"))
        if confidence is None:
            confidence = _parse_confidence(step.get("confidence"))
        if confidence is None or confidence >= SR_MIN_CONFIDENCE:
            return
        original = prior["mention"]
        rejected = dict(step, repaired_mention=original, mention_aliases=[],
                        mention_updated=False, repair_reason="low_confidence_no_update")
        rejected["details"] = dict(details,
                                   rejected_repaired_mention=state["mention"],
                                   min_confidence=SR_MIN_CONFIDENCE)
        updated_meta = dict(meta, sr=[*history[:-1], rejected])
        steps = meta.get("steps", [])
        if isinstance(steps, list) and steps and steps[-1] == step:
            updated_meta["steps"] = [*steps[:-1], rejected]
        state.update(mention=original, meta=updated_meta)
        return

    # Flat SR meta schema: {"source_mention": ..., "mention_updated": ..., "confidence": ...}
    if not meta.get("mention_updated"):
        return
    confidence = _parse_confidence(meta.get("confidence"))
    if confidence is None or confidence >= SR_MIN_CONFIDENCE:
        return
    original = prior["mention"]
    updated_meta = dict(
        meta,
        mention_updated=False,
        repair_reason="low_confidence_no_update",
        rejected_repaired_mention=state["mention"],
        min_confidence=SR_MIN_CONFIDENCE,
    )
    state.update(mention=original, meta=updated_meta)


def _prediction_in_candidates(state: dict[str, Any]) -> bool:
    pred_id = state.get("predicted_Wikipedia_ID")
    if pred_id is None:
        return True
    candidates = state.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return False
    allowed = {str(c.get("entity_id")) for c in candidates if isinstance(c, dict) and c.get("entity_id") is not None}
    return str(pred_id) in allowed


def apply_result(
    prior: dict[str, Any],
    decision: dict[str, Any],
    output: dict[str, Any] | None,
    arbitration_fallback: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    state = dict(prior)
    state["status"] = dict(prior.get("status", {}))
    state["attempts"] = dict(prior.get("attempts", {}))
    router = dict(prior.get("router", {}))
    router["route"] = list(router.get("route", []))
    router["cost"] = dict(router.get("cost", {}))
    state["router"] = router

    action = str(decision["next_action"])
    stage = RUN_ACTIONS.get(action)
    if output is not None:
        for key, value in output.items():
            if key not in INTERNAL_FIELDS and key != "router_context":
                state[key] = value
    state.pop("router_context", None)

    if stage:
        state["attempts"][stage] = int(state["attempts"].get(stage, 0) or 0) + 1
        state["status"][stage] = "completed"
        router["cost"]["skill_calls"] = int(router["cost"].get("skill_calls", 0) or 0) + 1
    if action == "run_sr":
        accept_sr_output(state, prior)
        state["current_mention"] = str(state.get("mention", state.get("original_mention", "")))
        router["cost"]["llm_calls"] = int(router["cost"].get("llm_calls", 0) or 0) + 1
    elif action == "skip_sr":
        state["status"]["sr"] = "skipped"
    elif action == "run_enhance":
        router["cost"]["llm_calls"] = int(router["cost"].get("llm_calls", 0) or 0) + 1
    elif action == "skip_enhance":
        state["status"]["enhance"] = "skipped"
    elif action in {"run_candidate", "retry_candidate_original"}:
        state["candidate_input_source"] = decision.get("parameters", {}).get("mention_source")
        state["mention"] = state.get("current_mention", state.get("mention", ""))
    elif action == "run_reranker":
        router["cost"]["reranker_calls"] = int(router["cost"].get("reranker_calls", 0) or 0) + 2
        if state.get("predicted_Wikipedia_ID") is not None:
            if not _prediction_in_candidates(state):
                raise ValueError(
                    f"Closed-world violation in run_reranker for {state.get('query_id')}: "
                    f"{state.get('predicted_Wikipedia_ID')!r} not in candidates"
                )
            state["status"]["arbitration"] = "skipped"
            finish(state, "reranker_agreement")
    elif action == "run_arbitration":
        router["cost"]["llm_calls"] = int(router["cost"].get("llm_calls", 0) or 0) + 1
        if state.get("predicted_Wikipedia_ID") is not None and _prediction_in_candidates(state):
            finish(state, "llm_arbitration")
        else:
            state["predicted_Wikipedia_ID"] = None
            state["predicted_Wikipedia_title"] = None
            state["predicted_Wikipedia_URL"] = None
            state["status"]["arbitration"] = "failed"
            apply_arbitration_fallback(state, arbitration_fallback)
    elif action == "finish_candidate_failure":
        state["status"]["candidate"] = "failed"
        finish(state, "failed_candidate", prediction=None)
    elif action == "finish_max_steps":
        finish(state, "failed_max_steps", prediction=None)
    elif action == "done" and not state.get("finished"):
        finish(state, "terminal_state", prediction=prediction_from_state(state))

    if action != "done":
        router["step"] = int(router.get("step", 0) or 0) + 1
        router["route"].append(action)
    router["last_reason_codes"] = list(decision.get("reason_codes", []))
    state["next_action"] = None

    trace = {
        "query_id": state.get("query_id", ""),
        "round": decision.get("round"),
        "step": decision.get("step"),
        "action": action,
        "reason_codes": decision.get("reason_codes", []),
        "input_summary": input_summary(prior, decision),
        "output_summary": output_summary(state, action),
        "status": "success" if not str(state.get("terminal_reason", "")).startswith("failed_") else "failed",
    }
    return state, trace


def finish(state: dict[str, Any], reason: str, prediction: dict[str, Any] | None | object = ...) -> None:
    state["finished"] = True
    state["terminal_reason"] = reason
    if prediction is ...:
        prediction = prediction_from_state(state)
    state["prediction"] = prediction


def prediction_from_state(state: dict[str, Any]) -> dict[str, Any] | None:
    entity_id = state.get("predicted_Wikipedia_ID")
    if entity_id is None:
        return None
    return {
        "entity_id": entity_id,
        "title": state.get("predicted_Wikipedia_title"),
        "url": state.get("predicted_Wikipedia_URL"),
    }


def _extract_bge_fallback(state: dict[str, Any]) -> dict[str, Any] | None:
    bge = state.get("bge_reranker")
    if isinstance(bge, dict) and bge.get("entity_id") is not None:
        return bge
    disagreement = state.get("reranker_disagreement")
    if isinstance(disagreement, dict):
        for choice in disagreement.get("choices", []):
            if isinstance(choice, dict) and choice.get("source") == "bge" and choice.get("entity_id") is not None:
                return {
                    "entity_id": choice.get("entity_id"),
                    "title": choice.get("title"),
                    "url": choice.get("url"),
                }
        bge_cands = disagreement.get("bge_candidates")
        if isinstance(bge_cands, list) and bge_cands and isinstance(bge_cands[0], dict):
            top = bge_cands[0]
            if top.get("entity_id") is not None:
                return {
                    "entity_id": top.get("entity_id"),
                    "title": top.get("title"),
                    "url": top.get("url"),
                }
    return None


def apply_arbitration_fallback(state: dict[str, Any], policy: str) -> None:
    if policy == "bge":
        bge = _extract_bge_fallback(state)
        if bge is not None:
            state["predicted_Wikipedia_ID"] = bge.get("entity_id")
            state["predicted_Wikipedia_title"] = bge.get("title")
            state["predicted_Wikipedia_URL"] = bge.get("url")
            finish(state, "arbitration_invalid_bge_fallback")
            return
    finish(state, "arbitration_invalid_nil", prediction=None)


def input_summary(state: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    source = decision.get("parameters", {}).get("mention_source", "current_mention")
    mention = state.get("original_mention") if source == "original_mention" else state.get("current_mention")
    return {"mention": mention, "mention_source": source}


def output_summary(state: dict[str, Any], action: str) -> dict[str, Any]:
    candidates = state.get("candidates") if isinstance(state.get("candidates"), list) else []
    return {
        "current_mention": state.get("current_mention"),
        "has_enhanced_context": bool(state.get("enhanced_context")),
        "candidate_count": len(candidates),
        "prediction": prediction_from_state(state),
        "finished": bool(state.get("finished")),
        "terminal_reason": state.get("terminal_reason"),
        "action": action,
    }


def assert_state_invariants(before: dict[str, Any], after: dict[str, Any]) -> None:
    if str(before.get("query_id", "")) != str(after.get("query_id", "")):
        raise AssertionError("router invariant violated: query_id changed")
    for key in ("label_id", "Wikipedia_ID", "Wikipedia_URL", "Wikipedia_title"):
        if key in before and after.get(key) != before.get(key):
            raise AssertionError(f"router invariant violated: gold field changed: {key}")
    if after.get("original_mention") != before.get("original_mention"):
        raise AssertionError("router invariant violated: original_mention changed")

