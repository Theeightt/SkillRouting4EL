#!/usr/bin/env python3
"""Unit tests for SkillRouting4EL router invariants, gates, fallbacks, and replay."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "router"))

import llm_policy
import mention_gate
import policy
import replay
import route
import router_core


class TestMentionGate(unittest.TestCase):
    def test_bundled_dictionary_handles_cairo_and_abbreviations(self) -> None:
        forms = mention_gate.load_word_forms()
        self.assertIn("Cairo", forms)

        ok_cairo, detail_cairo = mention_gate.is_abbreviation_like(
            {"mention": "CAIRO", "context_left": "Dateline", "context_right": "(AP)"}
        )
        self.assertFalse(ok_cairo)
        self.assertEqual(detail_cairo["gate_reason"], "uppercase_common_word")

        ok_hsbc, _ = mention_gate.is_abbreviation_like(
            {"mention": "HSBC", "context_left": "Recently ,", "context_right": "has moved"}
        )
        self.assertTrue(ok_hsbc)

    def test_missing_or_corrupt_dictionary_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            mention_gate.load_word_forms(Path("/nonexistent/dict.txt"))
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "words.txt"
            bad.write_text("Cairo\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                mention_gate.load_word_forms(bad, expected_sha256="0" * 64)


class TestSRConfidence(unittest.TestCase):
    def _prior(self) -> dict:
        return router_core.initial_state({
            "query_id": "q1",
            "mention": "UN",
            "context_left": "The",
            "context_right": "resolution passed.",
        })

    def test_flat_meta_below_and_at_threshold(self) -> None:
        prior = self._prior()
        # Below 0.65 -> rejected
        state_low = dict(prior, mention="United Nations", meta={
            "source_mention": "UN", "mention_updated": True, "confidence": 0.64,
        })
        router_core.accept_sr_output(state_low, prior)
        self.assertEqual(state_low["mention"], "UN")
        self.assertFalse(state_low["meta"]["mention_updated"])
        self.assertEqual(state_low["meta"]["repair_reason"], "low_confidence_no_update")

        # Exactly 0.65 -> accepted
        state_eq = dict(prior, mention="United Nations", meta={
            "source_mention": "UN", "mention_updated": True, "confidence": 0.65,
        })
        router_core.accept_sr_output(state_eq, prior)
        self.assertEqual(state_eq["mention"], "United Nations")
        self.assertTrue(state_eq["meta"]["mention_updated"])

        # Invalid/missing confidence -> kept (no crash)
        for bad_conf in (None, "bad", float("nan"), True):
            state_bad = dict(prior, mention="United Nations", meta={
                "source_mention": "UN", "mention_updated": True, "confidence": bad_conf,
            })
            router_core.accept_sr_output(state_bad, prior)
            self.assertEqual(state_bad["mention"], "United Nations")

    def test_nested_meta_below_threshold(self) -> None:
        prior = self._prior()
        step = {
            "source_mention": "UN",
            "repaired_mention": "United Nations",
            "mention_updated": True,
            "details": {"parsed": {"confidence": 0.50}},
        }
        state = dict(prior, mention="United Nations", meta={"sr": [step], "steps": [step]})
        router_core.accept_sr_output(state, prior)
        self.assertEqual(state["mention"], "UN")
        self.assertFalse(state["meta"]["sr"][-1]["mention_updated"])


class TestArbitrationFallbackAndCost(unittest.TestCase):
    def test_bge_fallback_works_after_reranker_adapt(self) -> None:
        prior = router_core.initial_state({
            "query_id": "q1",
            "mention": "Apple",
            "context_left": "Steve Jobs founded",
            "context_right": "in California.",
        })
        prior["candidates"] = [
            {"entity_id": 101, "title": "Apple Inc.", "score": 1.2},
            {"entity_id": 202, "title": "Apple", "score": 1.1},
        ]
        rerank_row = {
            "query_id": "q1",
            "choices": [
                {"label": "A", "source": "bge", "entity_id": 101, "title": "Apple Inc.", "url": "en.wikipedia.org/wiki/Apple_Inc."},
                {"label": "B", "source": "jina", "entity_id": 202, "title": "Apple", "url": "en.wikipedia.org/wiki/Apple"},
            ],
            "bge_candidates": [{"entity_id": 101, "title": "Apple Inc."}],
            "jina_candidates": [{"entity_id": 202, "title": "Apple"}],
        }
        dec_rerank = {"query_id": "q1", "round": 4, "step": 4, "next_action": "run_reranker", "reason_codes": []}
        st4, _ = router_core.apply_result(prior, dec_rerank, route.adapt("run_reranker", rerank_row), "bge")
        self.assertEqual(st4["bge_reranker"]["entity_id"], 101)

        # Judge returns out-of-candidate entity -> must fall back to BGE top-1 (101)
        dec_arb = {"query_id": "q1", "round": 5, "step": 5, "next_action": "run_arbitration", "reason_codes": []}
        bad_judge = {"predicted_Wikipedia_ID": 999, "predicted_Wikipedia_title": "Hallucinated", "predicted_Wikipedia_URL": None}
        st5, _ = router_core.apply_result(st4, dec_arb, bad_judge, "bge")
        self.assertTrue(st5["finished"])
        self.assertEqual(st5["terminal_reason"], "arbitration_invalid_bge_fallback")
        self.assertEqual(st5["prediction"]["entity_id"], 101)

    def test_enhance_and_skill_cost_accounting(self) -> None:
        prior = router_core.initial_state({
            "query_id": "q1",
            "mention": "Apple",
            "context_left": "",
            "context_right": "",
        })
        dec = {"query_id": "q1", "round": 3, "step": 3, "next_action": "run_enhance", "reason_codes": []}
        st, _ = router_core.apply_result(prior, dec, {"enhanced_context": "Tech company"}, "bge")
        self.assertEqual(st["router"]["cost"]["llm_calls"], 1)
        self.assertEqual(st["router"]["cost"]["skill_calls"], 1)


class TestPolicyAndInvariants(unittest.TestCase):
    def test_candidate_ambiguity_preserves_retrieval_order(self) -> None:
        # Non-descending candidate scores: candidates[0].score < candidates[1].score -> negative margin < 0.5 -> ambiguous
        state = {
            "candidates": [
                {"entity_id": 1, "score": 1.0},
                {"entity_id": 2, "score": 1.8},
            ]
        }
        ambiguous, details = policy.candidate_ambiguity(state, 0.5)
        self.assertTrue(ambiguous)
        self.assertAlmostEqual(details["top1_top2_margin"], -0.8)

    def test_assert_state_invariants_detects_gold_mutation(self) -> None:
        before = router_core.initial_state({
            "query_id": "q1", "mention": "X", "Wikipedia_ID": 42,
        })
        after = dict(before, Wikipedia_ID=99)
        with self.assertRaises(AssertionError):
            router_core.assert_state_invariants(before, after)

    def test_llm_policy_parses_fenced_json(self) -> None:
        parsed = llm_policy.parse_json_object('```json\n{"next_action": "skip_sr"}\n```')
        self.assertEqual(parsed["next_action"], "skip_sr")


class TestAce2004OfflineReplay(unittest.TestCase):
    def test_ace2004_replay_matches_recorded_decisions_and_sha256(self) -> None:
        summary = replay.replay(
            REPO_ROOT / "examples/ace2004/mentions.jsonl",
            REPO_ROOT / "examples/ace2004/run",
            REPO_ROOT / "examples/ace2004/evaluation.json",
            max_rounds=5,
        )
        self.assertEqual(summary["mentions"], 257)
        self.assertEqual(summary["finished"], 257)
        self.assertTrue(summary["sha256_verified"])


if __name__ == "__main__":
    unittest.main()
