"""Unit tests for the two-bucket progressive Decimal risk engine and exchange trade tickets."""

from __future__ import annotations

from decimal import Decimal
import unittest

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from risklab.progressive_risk import (
    ProgressiveRiskEngine,
    build_showcase_trade_tickets,
    simulate_two_bucket_trace,
)


class TestProgressiveRiskEngine(unittest.TestCase):
    def test_rejects_float_inputs_strictly(self) -> None:
        with self.assertRaises(TypeError):
            ProgressiveRiskEngine(reserve_floor=15000.0)  # type: ignore[arg-type]

        eng = ProgressiveRiskEngine()
        with self.assertRaises(TypeError):
            eng.update_floating_pnl(250.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            eng.record_closed_trade(100.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            eng.build_trade_ticket(
                symbol="BTCUSDT-PERP",
                side="LONG",
                entry=64000.0,  # type: ignore[arg-type]
                stop_loss=Decimal("62500.00"),
                take_profit_1=Decimal("66000.00"),
                take_profit_2=Decimal("68000.00"),
                playbook="wick_sweep",
            )

    def test_reserve_bucket_strictly_isolated_under_severe_working_drawdown(self) -> None:
        eng = ProgressiveRiskEngine(
            reserve_floor=Decimal("15000.00"),
            working_capital=Decimal("10000.00"),
            max_working_drawdown=Decimal("0.2000"),
        )
        # Lose 20% of working capital -> trading halts while reserve stays 100% intact.
        for _ in range(4):
            eng.record_closed_trade(Decimal("-500.00"))
        snap = eng.snapshot()
        self.assertTrue(snap.trading_halted)
        self.assertEqual(snap.drawdown_brake_factor, Decimal("0"))
        self.assertEqual(snap.effective_risk_budget_usd, Decimal("0.00"))
        self.assertEqual(snap.reserve_protected_usd, Decimal("15000.00"))
        self.assertEqual(snap.working_capital_usd, Decimal("8000.00"))

        with self.assertRaises(ValueError):
            eng.build_trade_ticket(
                symbol="BTCUSDT-PERP",
                side="LONG",
                entry=Decimal("64000.00"),
                stop_loss=Decimal("62500.00"),
                take_profit_1=Decimal("66000.00"),
                take_profit_2=Decimal("68000.00"),
                playbook="wick_sweep",
            )

    def test_floating_unrealized_profit_never_increases_risk_size(self) -> None:
        eng = ProgressiveRiskEngine(
            reserve_floor=Decimal("15000.00"),
            working_capital=Decimal("10000.00"),
            min_closed_trades_for_step_up=3,
        )
        for _ in range(4):
            eng.record_closed_trade(Decimal("300.00"))

        snap_zero_float = eng.snapshot()
        ticket_zero_float = eng.build_trade_ticket(
            symbol="BTCUSDT-PERP",
            side="LONG",
            entry=Decimal("64000.00"),
            stop_loss=Decimal("62400.00"),
            take_profit_1=Decimal("66400.00"),
            take_profit_2=Decimal("68200.00"),
            playbook="wick_sweep",
        )

        # Inject huge floating unrealized gain (+$5,000) and prove sizing does NOT budge.
        eng.update_floating_pnl(Decimal("5000.00"))
        snap_big_float = eng.snapshot()
        ticket_big_float = eng.build_trade_ticket(
            symbol="BTCUSDT-PERP",
            side="LONG",
            entry=Decimal("64000.00"),
            stop_loss=Decimal("62400.00"),
            take_profit_1=Decimal("66400.00"),
            take_profit_2=Decimal("68200.00"),
            playbook="wick_sweep",
        )

        self.assertEqual(snap_zero_float.house_money_bonus_usd, snap_big_float.house_money_bonus_usd)
        self.assertEqual(snap_zero_float.effective_risk_budget_usd, snap_big_float.effective_risk_budget_usd)
        self.assertEqual(ticket_zero_float.quantity, ticket_big_float.quantity)
        self.assertEqual(ticket_zero_float.max_loss_usd, ticket_big_float.max_loss_usd)

    def test_negative_floating_pnl_conservatively_engages_brake(self) -> None:
        eng = ProgressiveRiskEngine(
            reserve_floor=Decimal("15000.00"),
            working_capital=Decimal("10000.00"),
        )
        snap_clean = eng.snapshot()
        eng.update_floating_pnl(Decimal("-800.00"))
        snap_underwater = eng.snapshot()
        self.assertLess(snap_underwater.drawdown_brake_factor, snap_clean.drawdown_brake_factor)
        self.assertLess(snap_underwater.effective_risk_budget_usd, snap_clean.effective_risk_budget_usd)

    def test_min_closed_sample_and_streak_guard_control_house_money_step_up(self) -> None:
        eng = ProgressiveRiskEngine(
            reserve_floor=Decimal("15000.00"),
            working_capital=Decimal("10000.00"),
            min_closed_trades_for_step_up=12,
        )
        # 11 straight wins still blocked by minimum closed sample guard.
        for _ in range(11):
            eng.record_closed_trade(Decimal("150.00"))
        snap_11 = eng.snapshot()
        self.assertFalse(snap_11.step_up_unlocked)
        self.assertEqual(snap_11.house_money_bonus_usd, Decimal("0.00"))
        self.assertIn("insufficient_closed_sample", snap_11.step_up_block_reason or "")

        # 12th closed win unlocks conservative closed-profit house-money bonus.
        eng.record_closed_trade(Decimal("150.00"))
        snap_12 = eng.snapshot()
        self.assertTrue(snap_12.step_up_unlocked)
        self.assertGreater(snap_12.house_money_bonus_usd, Decimal("0.00"))

        # Single loss immediately locks house-money bonus back to 0.00.
        eng.record_closed_trade(Decimal("-100.00"))
        snap_loss = eng.snapshot()
        self.assertFalse(snap_loss.step_up_unlocked)
        self.assertEqual(snap_loss.house_money_bonus_usd, Decimal("0.00"))

        # Three consecutive losses trigger streak cooldown factor < 1.0000.
        eng.record_closed_trade(Decimal("-100.00"))
        eng.record_closed_trade(Decimal("-100.00"))
        snap_streak = eng.snapshot()
        self.assertEqual(snap_streak.consecutive_losses, 3)
        self.assertLess(snap_streak.streak_cooldown_factor, Decimal("1.0000"))

    def test_showcase_trade_tickets_satisfy_all_exchange_and_risk_invariants(self) -> None:
        tickets = build_showcase_trade_tickets()
        self.assertEqual(len(tickets), 3)

        for tkt in tickets:
            self.assertTrue(tkt.synthetic)
            self.assertEqual(tkt.margin_mode, "ISOLATED")
            self.assertIsInstance(tkt.leverage, int)
            self.assertGreaterEqual(tkt.leverage, 1)
            self.assertLessEqual(tkt.max_loss_usd, tkt.risk_budget_usd)
            self.assertLessEqual(tkt.isolated_margin, tkt.working_capital_usd)
            self.assertEqual(tkt.reserve_protected_usd, Decimal("15000.00"))
            self.assertGreater(tkt.estimated_total_fees_usd, Decimal("0"))
            self.assertGreater(tkt.funding_impact_usd, Decimal("0"))
            self.assertGreaterEqual(len(tkt.active_limit_orders), 4)

            if tkt.side == "LONG":
                self.assertLess(tkt.estimated_liquidation_price, tkt.stop_loss)
                self.assertLess(tkt.stop_loss, tkt.entry)
                self.assertLess(tkt.entry, tkt.take_profit_1)
                self.assertLess(tkt.take_profit_1, tkt.take_profit_2)
            else:
                self.assertGreater(tkt.estimated_liquidation_price, tkt.stop_loss)
                self.assertGreater(tkt.stop_loss, tkt.entry)
                self.assertGreater(tkt.entry, tkt.take_profit_1)
                self.assertGreater(tkt.take_profit_1, tkt.take_profit_2)

            # Verify entry tranches sum to full quantity and sit on valid side of entry.
            entry_orders = [o for o in tkt.active_limit_orders if not o["reduce_only"]]
            self.assertEqual(sum((Decimal(o["quantity"]) for o in entry_orders), Decimal("0")), tkt.quantity)
            for eo in entry_orders:
                epx = Decimal(eo["price"])
                if tkt.side == "LONG":
                    self.assertLessEqual(epx, tkt.entry)
                    self.assertGreater(epx, tkt.stop_loss)
                else:
                    self.assertGreaterEqual(epx, tkt.entry)
                    self.assertLess(epx, tkt.stop_loss)

            # Verify TP limits sum to full quantity.
            tp_orders = [
                o for o in tkt.active_limit_orders if o["reduce_only"] and o["order_type"] == "LIMIT"
            ]
            self.assertEqual(sum((Decimal(o["quantity"]) for o in tp_orders), Decimal("0")), tkt.quantity)

        # Ticket 2 must reflect drawdown brake < 1.0, Ticket 3 must reflect house-money step-up.
        self.assertLess(tickets[1].drawdown_brake_factor, Decimal("1.0000"))
        self.assertTrue(tickets[2].step_up_unlocked)
        self.assertGreater(tickets[2].house_money_bonus_usd, Decimal("0.00"))

    def test_two_bucket_trace_preserves_reserve_and_rejects_floating_scaling(self) -> None:
        trace_data = simulate_two_bucket_trace()
        self.assertTrue(trace_data["synthetic"])
        self.assertTrue(trace_data["reserve_never_touched"])
        self.assertTrue(trace_data["floating_pnl_rejected_for_scaling"])
        self.assertEqual(len(trace_data["trace"]), 20)

    def test_conservative_round_floor_never_inflates_profit_or_understates_loss(self) -> None:
        eng = ProgressiveRiskEngine(
            reserve_floor=Decimal("15000.00"),
            working_capital=Decimal("10000.00"),
        )
        # Sub-cent profit must floor DOWN to 100.00, never round up to 100.01.
        snap_gain = eng.record_closed_trade(Decimal("100.009"))
        self.assertEqual(snap_gain.closed_realized_pnl_usd, Decimal("100.00"))
        self.assertEqual(snap_gain.working_capital_usd, Decimal("10100.00"))

        # Sub-cent loss must floor DOWN (more negative) to -50.01, never round toward zero (-50.00).
        snap_loss = eng.record_closed_trade(Decimal("-50.001"))
        self.assertEqual(snap_loss.closed_realized_pnl_usd, Decimal("49.99"))
        self.assertEqual(snap_loss.working_capital_usd, Decimal("10049.99"))

        # Sub-cent negative floating PnL also floors conservatively downward.
        eng.update_floating_pnl(Decimal("-25.001"))
        self.assertEqual(eng.snapshot().floating_unrealized_pnl_usd, Decimal("-25.01"))

    def test_isolated_margin_floor_rejects_loss_exceeding_working_capital(self) -> None:
        eng = ProgressiveRiskEngine(
            reserve_floor=Decimal("15000.00"),
            working_capital=Decimal("10000.00"),
        )
        # Attempting to book a loss larger than remaining working capital raises ValueError atomically.
        with self.assertRaises(ValueError):
            eng.record_closed_trade(Decimal("-10000.01"))
        self.assertEqual(eng.working_capital, Decimal("10000.00"))
        self.assertEqual(eng.closed_trade_count, 0)
        self.assertEqual(eng.reserve_floor, Decimal("15000.00"))

        # An exact isolated-margin wipeout (-10000.00) is accepted, halts trading, preserves exact
        # accounting conservation, and leaves the $15,000.00 reserve bucket untouched.
        snap = eng.record_closed_trade(Decimal("-10000.00"))
        self.assertTrue(snap.trading_halted)
        self.assertEqual(snap.working_capital_usd, Decimal("0.00"))
        self.assertEqual(snap.reserve_protected_usd, Decimal("15000.00"))
        self.assertEqual(
            snap.total_equity_usd,
            eng.reserve_floor + eng.initial_working_capital + snap.closed_realized_pnl_usd,
        )


if __name__ == "__main__":
    unittest.main()
