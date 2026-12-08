#!/usr/bin/env python3
"""Paper-facing three-gate policy for constrained EL skill orchestration."""

from __future__ import annotations

from typing import Any

from router_core import RUN_ACTIONS, abbreviation_like


STAGE_ORDER = ("sr", "candidate", "enhance", "reranker", "arbitration")


def candidate_ambiguity(
    state: dict[str, Any], margin_threshold: float
) -> tuple[bool, dict[str, Any]]:
    """Use one transparent top-2 score-margin gate, without gold fields.

    Precondition: ``state['candidates']`` is evaluated in the retained retrieval
    order produced by SC (``candidates[0]`` vs ``candidates[1]``), matching the
    recorded ACE2004 run and SC contract. Do not re-sort candidates here.
    """
    candidates = state.get("candidates")
    if not isinstance(candidates, list):
        candidates = []
    details: dict[str, Any] = {
        "candidate_count": len(candidates),
        "margin_threshold": margin_threshold,
        "top1_score": None,
        "top2_score": None,
        "top1_top2_margin": None,
    }
    if len(candidates) <= 1:
        details["gate_reason"] = "candidate_singleton" if candidates else "candidate_empty"
        return False, details
    try:
        top1_score = float(candidates[0].get("score"))
        top2_score = float(candidates[1].get("score"))
    except (AttributeError, TypeError, ValueError):
        # Missing scores mean uncertainty rather than evidence of an easy case.
        details["gate_reason"] = "candidate_margin_unavailable"
        return True, details
    margin = top1_score - top2_score
    ambiguous = margin < margin_threshold
    details.update({
        "top1_score": top1_score,
        "top2_score": top2_score,
        "top1_top2_margin": margin,
        "gate_reason": "candidate_margin_ambiguous" if ambiguous else "candidate_margin_clear",
    })
    return ambiguous, details


def make_decision(
    state: dict[str, Any],
    round_no: int,
    enhancement_ids: set[str] | None = None,
    max_steps: int = 12,
    max_candidate_attempts: int = 2,
    enhance_margin_threshold: float = 0.5,
) -> dict[str, Any]:
    """Choose exactly one next action using three skill-specific gates."""
    query_id = str(state.get("query_id", ""))
    status = state.get("status", {}) if isinstance(state.get("status"), dict) else {}
    attempts = state.get("attempts", {}) if isinstance(state.get("attempts"), dict) else {}
    router = state.get("router", {}) if isinstance(state.get("router"), dict) else {}
    step = int(router.get("step", 0) or 0)

    action = "done"
    reasons: list[str] = []
    parameters: dict[str, Any] = {}

    if state.get("finished"):
        reasons = ["state_already_finished"]
    elif step >= max_steps:
        action = "finish_max_steps"
        reasons = ["max_steps_reached"]
    elif status.get("sr", "pending") == "pending":
        run_sr, gate_reason = abbreviation_like(state)
        action = "run_sr" if run_sr else "skip_sr"
        reasons = ["mention_deficiency_detected" if run_sr else "mention_form_sufficient", gate_reason]
        parameters = {"gate": "mention_deficiency"}
    elif status.get("candidate", "pending") == "pending":
        action = "run_candidate"
        reasons = ["candidate_retrieval_required"]
        parameters = {"mention_source": "current_mention"}
    elif status.get("candidate") == "completed" and not state.get("candidates"):
        changed = str(state.get("current_mention", "")) != str(state.get("original_mention", ""))
        candidate_attempts = int(attempts.get("candidate", 0) or 0)
        source = state.get("candidate_input_source")
        if changed and source != "original_mention" and candidate_attempts < max_candidate_attempts:
            action = "retry_candidate_original"
            reasons = ["candidate_count_zero", "sr_changed", "fallback_to_original_mention"]
            parameters = {"mention_source": "original_mention", "safeguard": True}
        else:
            action = "finish_candidate_failure"
            reasons = ["candidate_count_zero", "candidate_fallback_exhausted"]
    elif status.get("enhance", "pending") == "pending":
        ambiguous, ambiguity = candidate_ambiguity(state, enhance_margin_threshold)
        parameters = {"gate": "candidate_ambiguity", "ambiguity": ambiguity}
        if enhancement_ids is not None and query_id not in enhancement_ids:
            action = "skip_enhance"
            reasons = ["offline_enhancement_missing"]
        elif ambiguous:
            action = "run_enhance"
            reasons = [str(ambiguity["gate_reason"]), "semantic_evidence_needed"]
        else:
            action = "skip_enhance"
            reasons = [str(ambiguity["gate_reason"]), "semantic_evidence_not_needed"]
    elif status.get("reranker", "pending") == "pending":
        action = "run_reranker"
        reasons = ["candidate_non_empty", "final_ranking_required"]
    elif state.get("predicted_Wikipedia_ID") is not None:
        reasons = ["reranker_agreement_prediction_available"]
    elif isinstance(state.get("reranker_disagreement"), dict) and status.get("arbitration", "pending") == "pending":
        action = "run_arbitration"
        reasons = ["decision_conflict_detected", "bge_jina_disagreement"]
        parameters = {"gate": "decision_conflict"}
    elif status.get("arbitration") in {"completed", "failed"}:
        reasons = ["arbitration_terminal"]
    else:
        reasons = ["terminal_state"]

    return {
        "query_id": query_id,
        "round": round_no,
        "step": step + (0 if action == "done" else 1),
        "current_state": state_label(state),
        "next_action": action,
        "parameters": parameters,
        "reason_codes": reasons,
        "attempt": action_attempt(state, action),
        "policy": "paper_three_gate_v1",
    }


def state_label(state: dict[str, Any]) -> str:
    if state.get("finished"):
        return "finished"
    status = state.get("status", {}) if isinstance(state.get("status"), dict) else {}
    completed = [stage for stage in STAGE_ORDER if status.get(stage) in {"completed", "skipped"}]
    return f"after_{completed[-1]}" if completed else "initialized"


def action_attempt(state: dict[str, Any], action: str) -> int:
    stage = RUN_ACTIONS.get(action)
    attempts = state.get("attempts", {}) if isinstance(state.get("attempts"), dict) else {}
    return int(attempts.get(stage, 0) or 0) + 1 if stage else 0

