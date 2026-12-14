"""Unit tests for personal liquidity-psychology playbooks and 4-way controls."""

from __future__ import annotations

from decimal import Decimal
import json
import random
import unittest

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from risklab.hygiene import verify_causal_append_only
from risklab.playbooks import (
    BreakerTrapPlaybook,
    ExpansionCandlePlaybook,
    OrderBlockRetestPlaybook,
    PlaybookSignal,
    PlaybookTrade,
    SRFlipPlaybook,
    WickSweepPlaybook,
    default_playbooks,
    double_cost_model,
    evaluate_bar_exit,
    generate_liquidity_tape,
    run_playbook_control_matrix,
    sample_non_overlapping_windows,
)
from risklab.playbooks.controls import _evaluate_mirror_control, _evaluate_random_day_placebo
from risklab.risk_engine import ExecutionCostModel
from risklab.synthetic_market import MarketBar


class TestPlaybooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tape = generate_liquidity_tape(seed=20261214, total_bars=720)
        cls.matrix = run_playbook_control_matrix(seed=20261214, total_bars=720)

    def test_liquidity_tape_ohlc_geometry_and_synthetic_tags(self) -> None:
        self.assertEqual(len(self.tape), 720)
        for idx, bar in enumerate(self.tape):
            self.assertEqual(bar.index, idx)
            self.assertTrue(bar.synthetic)
            self.assertGreater(bar.low, Decimal("0"))
            self.assertGreaterEqual(bar.high, max(bar.open, bar.close))
            self.assertLessEqual(bar.low, min(bar.open, bar.close))

    def test_all_five_playbooks_pass_append_only_causality(self) -> None:
        factories = (
            OrderBlockRetestPlaybook,
            BreakerTrapPlaybook,
            WickSweepPlaybook,
            ExpansionCandlePlaybook,
            SRFlipPlaybook,
        )
        self.assertEqual(len(default_playbooks()), 5)
        for factory in factories:
            proof = verify_causal_append_only(factory, self.tape, prefix_len=360)
            self.assertTrue(
                proof.passed,
                f"Playbook {proof.policy_name} leaked future data at bar {proof.first_divergent_bar}",
            )
            self.assertEqual(proof.prefix_sha256, proof.extended_prefix_sha256)
            self.assertEqual(proof.prefix_sha256, proof.mutated_future_prefix_sha256)

    def test_playbook_matrix_vetoes_four_of_five_and_passes_wick_sweep(self) -> None:
        self.assertTrue(self.matrix["synthetic"])
        self.assertEqual(self.matrix["total_playbooks"], 5)
        self.assertEqual(self.matrix["passed_count"], 1)
        self.assertEqual(self.matrix["vetoed_count"], 4)
        self.assertEqual(self.matrix["passed_playbooks"], ["wick_sweep"])
        self.assertEqual(
            set(self.matrix["vetoed_playbooks"]),
            {"order_block_retest", "breaker_trap", "expansion_candle", "sr_flip"},
        )

        by_name = {r["playbook_name"]: r for r in self.matrix["results"]}
        ws = by_name["wick_sweep"]
        self.assertEqual(ws["verdict"], "PASS")
        self.assertTrue(ws["beats_base_friction"])
        self.assertTrue(ws["beats_double_friction"])
        self.assertTrue(ws["beats_mirror_control"])
        self.assertTrue(ws["beats_random_day_placebo"])
        self.assertGreater(Decimal(ws["base_net_return_pct"]), Decimal("0"))
        self.assertGreater(Decimal(ws["double_friction_net_return_pct"]), Decimal("0"))

        # Breaker trap survives 1x friction slightly, then bleeds out under 2x friction.
        bt = by_name["breaker_trap"]
        self.assertEqual(bt["verdict"], "VETOED")
        self.assertGreater(Decimal(bt["base_net_return_pct"]), Decimal("0"))
        self.assertLess(Decimal(bt["double_friction_net_return_pct"]), Decimal("0"))
        self.assertTrue(any("FAILED_DOUBLE_FRICTION" in r for r in bt["veto_reasons"]))

    def test_mirror_control_inverts_directional_edge(self) -> None:
        by_name = {r["playbook_name"]: r for r in self.matrix["results"]}
        ws = by_name["wick_sweep"]
        self.assertGreater(Decimal(ws["base_net_return_pct"]), Decimal("4.00"))
        self.assertLess(Decimal(ws["mirror_net_return_pct"]), Decimal("-4.00"))

    def test_control_matrix_is_byte_deterministic(self) -> None:
        again = run_playbook_control_matrix(seed=20261214, total_bars=720)
        self.assertEqual(
            json.dumps(self.matrix, sort_keys=True),
            json.dumps(again, sort_keys=True),
        )

    def test_double_cost_model_strictly_doubles_all_terms(self) -> None:
        base = ExecutionCostModel(
            commission_bps=Decimal("4.0"),
            half_spread_bps=Decimal("3.0"),
            slippage_bps=Decimal("5.0"),
            stop_slippage_bps=Decimal("8.0"),
        )
        dbl = double_cost_model(base)
        self.assertEqual(dbl.commission_bps, Decimal("8.0"))
        self.assertEqual(dbl.half_spread_bps, Decimal("6.0"))
        self.assertEqual(dbl.slippage_bps, Decimal("10.0"))
        self.assertEqual(dbl.stop_slippage_bps, Decimal("16.0"))

    def test_gap_open_past_take_profit_fills_target_before_intrabar_stop(self) -> None:
        # LONG opens gapped above target (106 >= 105) then drops intra-bar below stop (94 <= 95).
        # Target must fill immediately on the bar open rather than stopping out later in the bar.
        long_gap_bar = MarketBar(
            index=5,
            ts="2024-01-02T00:00:00Z",
            open=Decimal("106.00"),
            high=Decimal("107.00"),
            low=Decimal("94.00"),
            close=Decimal("95.50"),
            volume=Decimal("1200.00"),
            crowd_positioning=Decimal("0.0000"),
            sentiment_score=Decimal("0.0000"),
            regime="chop_noise",
            headline_ts=None,
            headline_text=None,
            news_lag_bars=0,
            move_origin_index=None,
            move_origin_ts=None,
        )
        px, reason, is_stop = evaluate_bar_exit(
            long_gap_bar,
            side="LONG",
            stop_price=Decimal("95.00"),
            target_price=Decimal("105.00"),
            max_exit_bar=10,
        )
        self.assertEqual((px, reason, is_stop), (Decimal("106.00"), "take_profit", False))

        # SHORT opens gapped below target (94 <= 95) then rallies intra-bar above stop (106 >= 105).
        short_gap_bar = MarketBar(
            **{
                **long_gap_bar.__dict__,
                "open": Decimal("94.00"),
                "high": Decimal("106.00"),
                "low": Decimal("93.50"),
            }
        )
        s_px, s_reason, s_is_stop = evaluate_bar_exit(
            short_gap_bar,
            side="SHORT",
            stop_price=Decimal("105.00"),
            target_price=Decimal("95.00"),
            max_exit_bar=10,
        )
        self.assertEqual((s_px, s_reason, s_is_stop), (Decimal("94.00"), "take_profit", False))

        # Non-gapped open touching BOTH stop and target intra-bar still breaks conservatively stop-first.
        overlap_bar = MarketBar(
            **{
                **long_gap_bar.__dict__,
                "open": Decimal("100.00"),
                "high": Decimal("107.00"),
                "low": Decimal("94.00"),
            }
        )
        o_px, o_reason, o_is_stop = evaluate_bar_exit(
            overlap_bar,
            side="LONG",
            stop_price=Decimal("95.00"),
            target_price=Decimal("105.00"),
            max_exit_bar=10,
        )
        self.assertEqual((o_px, o_reason, o_is_stop), (Decimal("95.00"), "stop_loss", True))

    def test_mirror_control_resimulates_bar_by_bar_with_symmetric_stop_and_target(self) -> None:
        # Build a 5-bar sequence where a LONG entry at 100 (stop 96, target 108) stops out on bar 2
        # at 96 (-4), while the honest bar-by-bar mirror SHORT (stop 104, target 92) stays open past
        # bar 2 and hits its full target 92 (+8) on bar 3!
        bars = [
            MarketBar(0, "2024-01-01T00:00:00Z", Decimal("100.00"), Decimal("100.50"), Decimal("99.50"), Decimal("100.00"), Decimal("1000.00"), Decimal("0"), Decimal("0"), "chop_noise", None, None, 0, None, None),
            MarketBar(1, "2024-01-01T04:00:00Z", Decimal("100.00"), Decimal("101.00"), Decimal("99.00"), Decimal("99.50"), Decimal("1000.00"), Decimal("0"), Decimal("0"), "chop_noise", None, None, 0, None, None),
            MarketBar(2, "2024-01-01T08:00:00Z", Decimal("99.50"), Decimal("99.80"), Decimal("95.50"), Decimal("96.00"), Decimal("1000.00"), Decimal("0"), Decimal("0"), "chop_noise", None, None, 0, None, None),
            MarketBar(3, "2024-01-01T12:00:00Z", Decimal("96.00"), Decimal("96.20"), Decimal("91.50"), Decimal("92.00"), Decimal("1000.00"), Decimal("0"), Decimal("0"), "chop_noise", None, None, 0, None, None),
            MarketBar(4, "2024-01-01T16:00:00Z", Decimal("92.00"), Decimal("93.00"), Decimal("91.50"), Decimal("92.50"), Decimal("1000.00"), Decimal("0"), Decimal("0"), "chop_noise", None, None, 0, None, None),
        ]

        class _OneShotLong:
            name = "oneshot_long"
            archetype = "test"
            thesis = "test"
            uses_liquidity_context = False
            default_hold_bars = 4

            def evaluate(self, history):
                if history[-1].index == 0:
                    return PlaybookSignal(
                        self.name, "LONG", Decimal("96.00"), Decimal("108.00"), Decimal("0.8"), "entry", 0, 4
                    )
                return PlaybookSignal(self.name, "HOLD", None, None, Decimal("0"), "wait", history[-1].index, 4)

            def decide(self, history):
                return self.evaluate(history).to_signal_decision()

        mirror_ret = _evaluate_mirror_control(
            _OneShotLong(),
            bars,
            initial_equity=Decimal("10000.00"),
            risk_fraction=Decimal("0.01"),
            cost_model=ExecutionCostModel.zero(),
        )
        # Naive PnL inversion on bar 2's stop exit would only yield +1.00% (+$100),
        # whereas honest bar-by-bar mirror simulation rides to target 92 on bar 3 (+2.00%, +$200).
        self.assertEqual(mirror_ret, Decimal("2.00"))

    def test_random_day_placebo_preserves_same_bar_exit_non_overlap_and_stop_slippage(self) -> None:
        rng = random.Random(42)
        durations = [0, 3, 0, 5, 2, 0, 4]
        windows = sample_non_overlapping_windows(durations, min_start=20, total_bars=200, rng=rng)
        self.assertEqual(len(windows), len(durations))
        prev_end = -1
        for (start, end), expected_dur in zip(windows, durations):
            self.assertEqual(end - start, expected_dur)
            self.assertGreater(start, prev_end)
            prev_end = end

        # Verify stop-slippage parity: identical trades marked is_stop_exit=True must incur strictly
        # higher friction drag (lower mean return) than is_stop_exit=False when stop_slippage > slippage.
        base_stop_trades = [
            PlaybookTrade(
                side="LONG",
                units=Decimal("50.00"),
                entry_bar=30 + i * 10,
                entry_ts=self.tape[30 + i * 10].ts,
                entry_ref_price=self.tape[30 + i * 10].open,
                exit_bar=30 + i * 10,  # 0-bar same-bar exit!
                exit_ts=self.tape[30 + i * 10].ts,
                exit_ref_price=self.tape[30 + i * 10].close,
                exit_reason="stop_loss",
                gross_pnl=Decimal("-10.00"),
                total_costs=Decimal("5.00"),
                net_pnl=Decimal("-15.00"),
                is_stop_exit=True,
            )
            for i in range(10)
        ]
        non_stop_trades = [
            PlaybookTrade(**{**tr.__dict__, "is_stop_exit": False, "exit_reason": "time_exit"})
            for tr in base_stop_trades
        ]
        wide_stop_costs = ExecutionCostModel(
            commission_bps=Decimal("4.0"),
            half_spread_bps=Decimal("3.0"),
            slippage_bps=Decimal("2.0"),
            stop_slippage_bps=Decimal("40.0"),
        )
        stop_mean, _ = _evaluate_random_day_placebo(
            base_stop_trades,
            self.tape,
            initial_equity=Decimal("10000.00"),
            cost_model=wide_stop_costs,
            seed=20261214,
            playbook_name="parity_test",
            trials=15,
        )
        non_stop_mean, _ = _evaluate_random_day_placebo(
            non_stop_trades,
            self.tape,
            initial_equity=Decimal("10000.00"),
            cost_model=wide_stop_costs,
            seed=20261214,
            playbook_name="parity_test",
            trials=15,
        )
        self.assertLess(stop_mean, non_stop_mean)


if __name__ == "__main__":
    unittest.main()
