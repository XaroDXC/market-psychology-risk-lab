"""Unit and property-grid tests for Decimal risk sizing, friction, and PersistentKillSwitch."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from risklab.risk_engine import (
    ExecutionCostModel,
    KillSwitchIntegrityError,
    PersistentKillSwitch,
    floor_to_step,
    size_position_risk_first,
)


class TestRiskEngine(unittest.TestCase):
    def test_decimal_round_down_property_grid_384_cases(self) -> None:
        equities = (Decimal("5000.00"), Decimal("25000.50"), Decimal("100000.00"), Decimal("250000.00"))
        risks = (Decimal("0.005"), Decimal("0.01"), Decimal("0.02"))
        entries = (Decimal("17.37"), Decimal("100.00"), Decimal("342.85"), Decimal("1999.99"))
        stop_pcts = (Decimal("0.015"), Decimal("0.05"))
        steps = (Decimal("0.001"), Decimal("0.01"), Decimal("1"))
        models = (ExecutionCostModel.zero(), ExecutionCostModel())

        checked = 0
        for eq in equities:
            for rf in risks:
                for entry in entries:
                    for sp in stop_pcts:
                        for side in ("LONG", "SHORT"):
                            stop = (
                                (entry * (Decimal("1") - sp)).quantize(Decimal("0.01"))
                                if side == "LONG"
                                else (entry * (Decimal("1") + sp)).quantize(Decimal("0.01"))
                            )
                            for step in steps:
                                for cm in models:
                                    res = size_position_risk_first(
                                        equity=eq,
                                        risk_fraction=rf,
                                        entry_price=entry,
                                        stop_price=stop,
                                        side=side,  # type: ignore[arg-type]
                                        lot_step=step,
                                        cost_model=cm,
                                    )
                                    # Hard invariant 1: worst-case loss at stop NEVER exceeds risk budget.
                                    self.assertLessEqual(res.worst_case_loss_at_stop, res.risk_budget)
                                    # Hard invariant 2: units is exact multiple of lot_step.
                                    self.assertEqual(res.units % step, Decimal("0"))
                                    # Hard invariant 3: notional stays within equity cap.
                                    self.assertLessEqual(
                                        res.units * res.effective_entry_price,
                                        eq + Decimal("0.000001"),
                                    )
                                    # Hard invariant 4: adding 1 lot_step would breach budget OR notional.
                                    next_units = res.units + step
                                    breaches_risk = next_units * res.unit_loss_at_stop > res.risk_budget
                                    breaches_notional = next_units * res.effective_entry_price > eq
                                    self.assertTrue(breaches_risk or breaches_notional)
                                    checked += 1

        self.assertGreaterEqual(checked, 384)

    def test_rejects_float_inputs_strictly(self) -> None:
        with self.assertRaises(TypeError):
            size_position_risk_first(
                equity=100000.0,  # type: ignore[arg-type]
                risk_fraction=Decimal("0.01"),
                entry_price=Decimal("100.00"),
                stop_price=Decimal("95.00"),
                side="LONG",
            )
        with self.assertRaises(TypeError):
            ExecutionCostModel(commission_bps=4.0)  # type: ignore[arg-type]

    def test_rejects_inverted_stops_and_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            size_position_risk_first(
                equity=Decimal("100000.00"),
                risk_fraction=Decimal("0.01"),
                entry_price=Decimal("100.00"),
                stop_price=Decimal("102.00"),
                side="LONG",
            )
        with self.assertRaises(ValueError):
            size_position_risk_first(
                equity=Decimal("100000.00"),
                risk_fraction=Decimal("0.01"),
                entry_price=Decimal("100.00"),
                stop_price=Decimal("98.00"),
                side="SHORT",
            )
        with self.assertRaises(ValueError):
            size_position_risk_first(
                equity=Decimal("0"),
                risk_fraction=Decimal("0.01"),
                entry_price=Decimal("100.00"),
                stop_price=Decimal("95.00"),
                side="LONG",
            )

    def test_friction_model_reduces_sized_units_vs_zero_cost(self) -> None:
        zero_res = size_position_risk_first(
            equity=Decimal("100000.00"),
            risk_fraction=Decimal("0.01"),
            entry_price=Decimal("100.00"),
            stop_price=Decimal("97.00"),
            side="LONG",
            lot_step=Decimal("0.01"),
            cost_model=ExecutionCostModel.zero(),
        )
        fric_res = size_position_risk_first(
            equity=Decimal("100000.00"),
            risk_fraction=Decimal("0.01"),
            entry_price=Decimal("100.00"),
            stop_price=Decimal("97.00"),
            side="LONG",
            lot_step=Decimal("0.01"),
            cost_model=ExecutionCostModel(),
        )
        self.assertLess(fric_res.units, zero_res.units)
        self.assertLessEqual(fric_res.worst_case_loss_at_stop, fric_res.risk_budget)

    def test_execution_cost_breakdown_itemizes_all_components(self) -> None:
        cm = ExecutionCostModel(
            commission_bps=Decimal("4.0"),
            half_spread_bps=Decimal("3.0"),
            slippage_bps=Decimal("5.0"),
            stop_slippage_bps=Decimal("8.0"),
        )
        normal = cm.fill_breakdown(Decimal("100.00"), Decimal("10"), "BUY", is_stop_exit=False)
        stop_exit = cm.fill_breakdown(Decimal("100.00"), Decimal("10"), "SELL", is_stop_exit=True)
        self.assertGreater(normal["effective_price"], Decimal("100.00"))
        self.assertLess(stop_exit["effective_price"], Decimal("100.00"))
        self.assertGreater(stop_exit["slippage_cost"], normal["slippage_cost"])
        self.assertEqual(
            normal["spread_cost"] + normal["slippage_cost"] + normal["commission_cost"],
            normal["total_cost"],
        )

    def test_floor_to_step_edge_cases(self) -> None:
        self.assertEqual(floor_to_step(Decimal("12.999"), Decimal("0.01")), Decimal("12.99"))
        self.assertEqual(floor_to_step(Decimal("0.009"), Decimal("0.01")), Decimal("0.00"))
        self.assertEqual(floor_to_step(Decimal("19.99"), Decimal("1")), Decimal("19"))

    def test_persistent_kill_switch_trips_at_exact_boundary(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ks_bound_") as td:
            path = Path(td) / "ks.json"
            ks = PersistentKillSwitch(path, Decimal("0.08"), Decimal("100000.00"))
            self.assertTrue(ks.can_open_new_position())
            self.assertFalse(ks.update_equity(Decimal("92000.01"), bar_index=10, ts="2024-01-10T16:00:00Z"))
            self.assertTrue(ks.can_open_new_position())
            self.assertTrue(ks.update_equity(Decimal("92000.00"), bar_index=11, ts="2024-01-11T16:00:00Z"))
            self.assertFalse(ks.can_open_new_position())
            self.assertEqual(ks.tripped_at_bar, 11)

    def test_persistent_kill_switch_survives_process_restart(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ks_restart_") as td:
            path = Path(td) / "ks.json"
            ks1 = PersistentKillSwitch(path, Decimal("0.08"), Decimal("100000.00"))
            ks1.update_equity(Decimal("91000.00"), bar_index=42, ts="2024-02-01T16:00:00Z")
            self.assertTrue(ks1.tripped)

            # Simulate full process restart by instantiating a brand-new instance from disk.
            ks_reloaded = PersistentKillSwitch(path, Decimal("0.08"))
            self.assertTrue(ks_reloaded.tripped)
            self.assertFalse(ks_reloaded.can_open_new_position())
            self.assertEqual(ks_reloaded.tripped_at_bar, 42)

            # Even if higher equity arrives later, kill-switch stays locked until explicit reset.
            ks_reloaded.update_equity(Decimal("110000.00"), bar_index=43, ts="2024-02-02T16:00:00Z")
            self.assertTrue(ks_reloaded.tripped)
            self.assertFalse(ks_reloaded.can_open_new_position())

    def test_persistent_kill_switch_requires_explicit_audited_reset(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ks_reset_") as td:
            path = Path(td) / "ks.json"
            ks = PersistentKillSwitch(path, Decimal("0.08"), Decimal("100000.00"))
            ks.update_equity(Decimal("90000.00"), bar_index=20, ts="2024-02-05T16:00:00Z")
            with self.assertRaises(ValueError):
                ks.acknowledge_and_reset(operator="", reason="review", new_equity=Decimal("90000.00"), ts="2024-02-06T16:00:00Z")
            with self.assertRaises(ValueError):
                ks.acknowledge_and_reset(operator="daniel", reason="   ", new_equity=Decimal("90000.00"), ts="2024-02-06T16:00:00Z")

            ks.acknowledge_and_reset(
                operator="daniel",
                reason="Post-incident regime review completed",
                new_equity=Decimal("90000.00"),
                ts="2024-02-06T16:00:00Z",
            )
            ks_after = PersistentKillSwitch(path, Decimal("0.08"))
            self.assertFalse(ks_after.tripped)
            self.assertTrue(ks_after.can_open_new_position())
            self.assertEqual(len(ks_after.reset_history), 1)
            self.assertEqual(ks_after.peak_equity, Decimal("90000.00"))

    def test_persistent_kill_switch_fails_closed_on_tamper_or_corruption(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ks_tamper_") as td:
            path = Path(td) / "ks.json"
            ks = PersistentKillSwitch(path, Decimal("0.08"), Decimal("100000.00"))
            ks.update_equity(Decimal("90000.00"), bar_index=20, ts="2024-02-05T16:00:00Z")

            # Tamper: attacker flips tripped=false on disk without recomputing hash.
            data = json.loads(path.read_text(encoding="utf-8"))
            data["tripped"] = False
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(KillSwitchIntegrityError):
                PersistentKillSwitch(path, Decimal("0.08"))

            # Corrupted JSON also fails closed.
            path.write_text("{corrupt json", encoding="utf-8")
            with self.assertRaises(KillSwitchIntegrityError):
                PersistentKillSwitch(path, Decimal("0.08"))


if __name__ == "__main__":
    unittest.main()
