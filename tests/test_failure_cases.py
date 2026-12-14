"""Reproducible failure tests linked directly from FAILURE_ANALYSIS.md."""

from __future__ import annotations

from decimal import Decimal
import io
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from risklab.cli import main as cli_main
from risklab.engine import execute_full_lab
from risklab.psychology_signals import DualModelAgreementCheck, default_dual_model_cases
from risklab.risk_engine import PersistentKillSwitch

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestReproducibleFailures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = execute_full_lab(REPO_ROOT)

    def test_failure_1_dual_models_agree_and_both_wrong_invariant_catch(self) -> None:
        checker = DualModelAgreementCheck(max_risk_fraction=Decimal("0.02"))
        cases = {cid: (pa, pb, gt) for cid, pa, pb, gt in default_dual_model_cases()}
        pa, pb, gt = cases["correlated_inverted_stop_caught"]
        res = checker.evaluate("correlated_inverted_stop_caught", pa, pb, ground_truth_valid=gt)

        self.assertTrue(res.models_agree)
        self.assertEqual(res.decision, "REJECT_INVARIANT")
        self.assertTrue(res.correlated_error_caught_by_invariant)
        self.assertEqual(res.invariant_violations[0].code, "INVERTED_STOP_LONG")

    def test_failure_1b_dual_models_correlated_semantic_trap_requires_holdout(self) -> None:
        checker = DualModelAgreementCheck(max_risk_fraction=Decimal("0.02"))
        cases = {cid: (pa, pb, gt) for cid, pa, pb, gt in default_dual_model_cases()}
        pa, pb, gt = cases["dual_model_correlated_semantic_trap"]
        res = checker.evaluate("dual_model_correlated_semantic_trap", pa, pb, ground_truth_valid=gt)

        self.assertTrue(res.models_agree)
        self.assertEqual(res.decision, "ACCEPT")
        self.assertFalse(gt)
        self.assertTrue(res.correlated_error_missed_by_all_checks)

    def test_failure_2_contrarian_steamrolled_by_breakout_saved_by_persistent_kill_switch(self) -> None:
        unprotected = self.bundle.simulations["contrarian_net_unprotected"]
        governed = self.bundle.simulations["contrarian_net_governed"]

        # Unprotected contrarian gets badly hit during Locked OOS structural breakout.
        self.assertLess(unprotected.oos_return_pct, Decimal("-10.00"))
        self.assertGreater(unprotected.max_drawdown_pct, Decimal("15.00"))

        # Governed contrarian trips its persistent drawdown kill-switch inside Locked OOS and caps DD.
        self.assertTrue(governed.kill_switch_tripped)
        self.assertIsNotNone(governed.kill_switch_trip_bar)
        self.assertGreaterEqual(governed.kill_switch_trip_bar, 756)
        self.assertLess(governed.max_drawdown_pct, Decimal("10.00"))
        self.assertGreater(governed.oos_return_pct, unprotected.oos_return_pct)

        # Prove restart persistence directly on disk.
        with tempfile.TemporaryDirectory(prefix="fail2_restart_") as td:
            ks_path = Path(td) / "kill_switch.json"
            ks = PersistentKillSwitch(ks_path, Decimal("0.08"), Decimal("100000.00"))
            ks.update_equity(Decimal("91800.00"), bar_index=governed.kill_switch_trip_bar, ts="2024-03-13T16:00:00Z")
            reloaded = PersistentKillSwitch(ks_path, Decimal("0.08"))
            self.assertTrue(reloaded.tripped)
            self.assertFalse(reloaded.can_open_new_position())

    def test_failure_3_overfit_winner_collapses_after_friction_and_oos_quarantined(self) -> None:
        ov_gross = self.bundle.simulations["overfit_gross"]
        ov_net = self.bundle.simulations["overfit_net"]
        rec = next(r for r in self.bundle.trial_records if r.trial_id == "trial_02_overfit_candidate")

        # Strong IS winner collapses after spread, slippage, commissions, and Locked OOS.
        self.assertGreater(ov_gross.is_return_pct, Decimal("30.00"))
        self.assertGreater(ov_gross.total_return_pct, Decimal("0.00"))
        self.assertLess(ov_net.total_return_pct, Decimal("0.00"))
        self.assertLess(ov_net.oos_return_pct, Decimal("-20.00"))
        self.assertGreater(ov_net.total_friction_cost, Decimal("15000.00"))
        self.assertEqual(rec.status, "QUARANTINED_OVERFIT")

    def test_cli_reproduce_failure_all_cases_exit_zero(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--repo-root", str(REPO_ROOT), "reproduce-failure", "--case", "all"])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("Failure #1", out)
        self.assertIn("Failure #2", out)
        self.assertIn("Failure #3", out)
        self.assertNotIn("\u2014", out)


if __name__ == "__main__":
    unittest.main()
