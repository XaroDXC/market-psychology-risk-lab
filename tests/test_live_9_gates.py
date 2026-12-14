"""Unit tests for the 9 live safety gates, pre-live fault drills, unified CLI, and hygiene lint."""

from __future__ import annotations

from contextlib import redirect_stdout
from decimal import Decimal
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
import hygiene_lint
from risklab.cli import main as cli_main
from risklab.live_gates import (
    DualChannelPanicSwitch,
    FeedHealthGuard,
    NineGateChecklist,
    drill_1_cancel_before_confirm_stop_gap,
    drill_2_manual_reduction_unguarded_remainder,
    drill_3_quiet_seven_hour_intake_breaker,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestLiveNineGatesAndCli(unittest.TestCase):
    def test_nine_gate_checklist_passes_all_nine_gates(self) -> None:
        report = NineGateChecklist().evaluate()
        self.assertTrue(report.synthetic)
        self.assertEqual(report.total_gates, 9)
        self.assertEqual(report.passed_count, 9)
        self.assertTrue(report.live_ready)
        self.assertEqual([g.gate_number for g in report.gates], list(range(1, 10)))
        self.assertTrue(all(g.passed for g in report.gates))
        self.assertTrue(all(d.caught_deterministically for d in report.fault_drills))

    def test_fault_drill_1_cancel_before_confirm_stop_gap(self) -> None:
        d1 = drill_1_cancel_before_confirm_stop_gap()
        self.assertTrue(d1.caught_deterministically)
        self.assertEqual(d1.metrics["buggy_active_stops_after_fail"], 0)
        self.assertEqual(d1.metrics["guarded_active_stops_after_fail"], 1)
        self.assertTrue(d1.metrics["clean_swap_confirmed_before_cancel"])

    def test_fault_drill_2_manual_reduction_unguarded_remainder(self) -> None:
        d2 = drill_2_manual_reduction_unguarded_remainder()
        self.assertTrue(d2.caught_deterministically)
        self.assertEqual(d2.metrics["position_qty_before_guard"], "0.25")
        self.assertEqual(d2.metrics["position_qty_after_guard"], "0")
        self.assertEqual(d2.metrics["orphan_orders_remaining"], 0)

    def test_fault_drill_3_quiet_seven_hour_intake_breaker(self) -> None:
        d3 = drill_3_quiet_seven_hour_intake_breaker()
        self.assertTrue(d3.caught_deterministically)
        self.assertEqual(d3.metrics["buggy_silent_outage_minutes"], 420)
        self.assertEqual(d3.metrics["guarded_silent_outage_minutes"], 0)
        self.assertGreaterEqual(d3.metrics["guarded_alerts_emitted"], 7)

    def test_feed_health_guard_blocks_stale_skew_and_sequence_gaps(self) -> None:
        guard = FeedHealthGuard(max_snapshot_age_seconds=30, max_clock_skew_ms=500)
        self.assertTrue(
            guard.check(snapshot_age_seconds=5, clock_skew_ms=-120, last_seq=10, current_seq=11).healthy
        )
        stale = guard.check(snapshot_age_seconds=45, clock_skew_ms=0, last_seq=10, current_seq=11)
        skew = guard.check(snapshot_age_seconds=5, clock_skew_ms=800, last_seq=10, current_seq=11)
        gap = guard.check(snapshot_age_seconds=5, clock_skew_ms=0, last_seq=10, current_seq=13)
        self.assertFalse(stale.healthy)
        self.assertFalse(skew.healthy)
        self.assertFalse(gap.healthy)

    def test_dual_channel_panic_switch_persists_across_reload(self) -> None:
        for channel in ("telegram", "local"):
            with tempfile.TemporaryDirectory(prefix=f"panic_{channel}_") as td:
                path = Path(td) / "panic.json"
                sw = DualChannelPanicSwitch(path, initial_equity=Decimal("10000.00"))
                self.assertTrue(sw.can_trade())
                sw.trigger_panic(channel=channel, operator="daniel", ts="2025-01-05T12:00:00Z")
                self.assertFalse(sw.can_trade())
                reloaded = sw.reload()
                self.assertFalse(reloaded.can_trade())

    def test_cli_report_is_deterministic_and_matches_committed_artifact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cli_report_") as td:
            out1 = Path(td) / "rep_a.json"
            out2 = Path(td) / "rep_b.json"

            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli_main(["--repo-root", str(REPO_ROOT), "report", "--output", str(out1)])
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--repo-root", str(REPO_ROOT), "report", "--output", str(out2)])

            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            txt1 = out1.read_text(encoding="utf-8")
            txt2 = out2.read_text(encoding="utf-8")
            self.assertEqual(txt1, txt2)
            self.assertNotIn("\u2014", txt1)
            self.assertNotIn("\u2013", txt1)

            committed_path = REPO_ROOT / "artifacts" / "lab_report.json"
            self.assertTrue(committed_path.exists())
            self.assertEqual(committed_path.read_text(encoding="utf-8"), txt1)

            data = json.loads(txt1)
            self.assertTrue(data["synthetic"])
            self.assertEqual(len(data["trade_tickets"]), 3)
            self.assertEqual(data["live_9_gates"]["passed_count"], 9)

        # Also verify CLI reproduce-failure --case drills succeeds cleanly.
        buf_d = io.StringIO()
        with redirect_stdout(buf_d):
            rc_d = cli_main(["--repo-root", str(REPO_ROOT), "reproduce-failure", "--case", "drills"])
        self.assertEqual(rc_d, 0)
        self.assertIn("bug_1_cancel_before_confirm_stop_gap", buf_d.getvalue())
        self.assertIn("bug_2_manual_reduction_unguarded_remainder", buf_d.getvalue())
        self.assertIn("bug_3_quiet_seven_hour_intake_breaker", buf_d.getvalue())

    def test_hygiene_linter_catches_en_dash_prose_semicolon_and_external_import(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lint_check_") as td:
            tmp = Path(td)
            shutil.copy2(REPO_ROOT / "preregistration.yaml", tmp / "preregistration.yaml")
            shutil.copy2(REPO_ROOT / "preregistration.sha256", tmp / "preregistration.sha256")
            (tmp / "docs").mkdir()
            (tmp / "src").mkdir()
            (tmp / "docs" / "bad.md").write_text(
                "Bad en dash \u2013 and stiff semicolon; should fail\n",
                encoding="utf-8",
            )
            (tmp / "src" / "bad_dep.py").write_text(
                "import pandas\n",
                encoding="utf-8",
            )
            errors = hygiene_lint.lint_repository(tmp)
            self.assertTrue(any("en dash" in e.lower() for e in errors))
            self.assertTrue(any("semicolon" in e.lower() for e in errors))
            self.assertTrue(any("non-stdlib import 'pandas'" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
