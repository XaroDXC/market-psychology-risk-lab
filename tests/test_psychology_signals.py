"""Tests for crowd-psychology signal policies and DualModelAgreementCheck."""

from __future__ import annotations

from decimal import Decimal
import unittest

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from risklab.psychology_signals import (
    AbstainCashPolicy,
    ContrarianExhaustionPolicy,
    DualModelAgreementCheck,
    OverfitContrarianPolicy,
    ReaderProposal,
    TrendFollowerPolicy,
    default_dual_model_cases,
    validate_proposal_invariants,
)
from risklab.synthetic_market import generate_synthetic_market


class TestPsychologySignals(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bars = generate_synthetic_market(seed=20260417)
        cls.public = [b.to_public() for b in cls.bars]

    def test_abstain_cash_always_flat(self) -> None:
        policy = AbstainCashPolicy()
        for t in range(len(self.public)):
            dec = policy.decide(self.public[: t + 1])
            self.assertEqual(dec.action, "FLAT")
            self.assertIsNone(dec.stop_price)

    def test_contrarian_emits_long_and_short_with_valid_stops(self) -> None:
        policy = ContrarianExhaustionPolicy()
        long_seen = False
        short_seen = False
        for t in range(len(self.public)):
            dec = policy.decide(self.public[: t + 1])
            bar = self.public[t]
            if dec.action == "LONG":
                long_seen = True
                self.assertIsNotNone(dec.stop_price)
                self.assertLess(dec.stop_price, bar.close)
            elif dec.action == "SHORT":
                short_seen = True
                self.assertIsNotNone(dec.stop_price)
                self.assertGreater(dec.stop_price, bar.close)
        self.assertTrue(long_seen)
        self.assertTrue(short_seen)

    def test_trend_follower_captures_structural_breakout_long(self) -> None:
        policy = TrendFollowerPolicy(fast_window=10, slow_window=30, breakout_window=20)
        oos_longs = 0
        for t in range(790, 905):
            dec = policy.decide(self.public[: t + 1])
            if dec.action == "LONG":
                oos_longs += 1
                self.assertIsNotNone(dec.stop_price)
                self.assertLess(dec.stop_price, self.public[t].close)
        self.assertGreater(oos_longs, 10)

    def test_overfit_policy_is_more_trigger_happy_than_baseline_contrarian(self) -> None:
        base = ContrarianExhaustionPolicy()
        overfit = OverfitContrarianPolicy()
        base_triggers = sum(
            1
            for t in range(len(self.public))
            if base.decide(self.public[: t + 1]).action in ("LONG", "SHORT")
        )
        overfit_triggers = sum(
            1
            for t in range(len(self.public))
            if overfit.decide(self.public[: t + 1]).action in ("LONG", "SHORT")
        )
        self.assertGreater(overfit_triggers, base_triggers)

    def test_dual_model_accepts_valid_agreement(self) -> None:
        checker = DualModelAgreementCheck(max_risk_fraction=Decimal("0.02"))
        cid, pa, pb, gt = default_dual_model_cases()[0]
        res = checker.evaluate(cid, pa, pb, ground_truth_valid=gt)
        self.assertTrue(res.models_agree)
        self.assertEqual(res.decision, "ACCEPT")
        self.assertFalse(res.correlated_error_caught_by_invariant)
        self.assertFalse(res.correlated_error_missed_by_all_checks)

    def test_dual_model_rejects_disagreement(self) -> None:
        checker = DualModelAgreementCheck(max_risk_fraction=Decimal("0.02"))
        cid, pa, pb, gt = default_dual_model_cases()[1]
        res = checker.evaluate(cid, pa, pb, ground_truth_valid=gt)
        self.assertFalse(res.models_agree)
        self.assertEqual(res.decision, "REJECT_DISAGREEMENT")

    def test_dual_model_catches_correlated_numeric_errors_via_invariants(self) -> None:
        checker = DualModelAgreementCheck(max_risk_fraction=Decimal("0.02"))
        for idx, expected_code in ((2, "INVERTED_STOP_LONG"), (3, "RISK_FRACTION_EXCEEDS_CAP")):
            cid, pa, pb, gt = default_dual_model_cases()[idx]
            res = checker.evaluate(cid, pa, pb, ground_truth_valid=gt)
            self.assertTrue(res.models_agree)
            self.assertEqual(res.decision, "REJECT_INVARIANT")
            self.assertTrue(res.correlated_error_caught_by_invariant)
            self.assertIn(expected_code, [v.code for v in res.invariant_violations])

    def test_invariants_reject_non_active_intent_and_extreme_stop_distance(self) -> None:
        bad_recap = ReaderProposal(
            model_name="m",
            symbol="SYNA",
            side="LONG",
            entry_price=Decimal("100.00"),
            stop_price=Decimal("99.95"),
            risk_fraction=Decimal("0.01"),
            intent="recap",
            source_note="Synthetic recap note",
        )
        codes = {v.code for v in validate_proposal_invariants(bad_recap)}
        self.assertIn("NON_ACTIVE_INTENT", codes)
        self.assertIn("STOP_DISTANCE_OUT_OF_BOUNDS", codes)


if __name__ == "__main__":
    unittest.main()
