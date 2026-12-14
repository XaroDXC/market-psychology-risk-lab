"""Unit tests for VenueAdapter, immutable SQLite TrialRegistry, and Forward-First veto harness."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import sqlite3
import tempfile
import unittest

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from risklab.forward_veto import (
    ForwardVetoOutcome,
    PreregistrationViolationError,
    TrialRegistry,
    run_forward_veto_harness,
    validate_stream_alignment,
)
from risklab.playbooks.controls import sample_non_overlapping_windows
from risklab.venue_adapter import (
    OrderRequest,
    SyntheticDerivativesVenue,
    VenueAdapter,
    VenueCandle,
)


class TestVenueAndForwardVeto(unittest.TestCase):
    def test_synthetic_venue_implements_abstract_adapter_and_sync_streams(self) -> None:
        venue = SyntheticDerivativesVenue(seed=20261214, total_steps=180)
        self.assertIsInstance(venue, VenueAdapter)
        candles = venue.fetch_candles("BTCUSDT-PERP", limit=180)
        liqs = venue.fetch_liquidations("BTCUSDT-PERP", limit=180)
        basis = venue.fetch_cross_exchange_basis("BTCUSDT-PERP", limit=180)
        funding = venue.fetch_funding_oi_state("BTCUSDT-PERP", limit=180)

        self.assertEqual(len(candles), 180)
        self.assertEqual(len(liqs), 180)
        self.assertEqual(len(basis), 180)
        self.assertEqual(len(funding), 180)
        for i in range(180):
            self.assertEqual(candles[i].ts, liqs[i].ts)
            self.assertEqual(candles[i].ts, basis[i].ts)
            self.assertEqual(candles[i].ts, funding[i].ts)
            self.assertTrue(candles[i].synthetic)

    def test_idempotent_order_ids_suppress_duplicate_retries(self) -> None:
        venue = SyntheticDerivativesVenue(seed=20261214)
        cid = VenueAdapter.make_idempotent_client_order_id(
            strategy_id="liq_fade",
            symbol="BTCUSDT-PERP",
            side="BUY",
            intent="entry",
            event_seq=77,
        )
        req = OrderRequest(
            symbol="BTCUSDT-PERP",
            side="BUY",
            position_side="LONG",
            order_type="LIMIT",
            quantity=Decimal("0.10"),
            price=Decimal("64000.00"),
            reduce_only=False,
            client_order_id=cid,
        )
        o1 = venue.place_order(req)
        o2 = venue.place_order(req)
        self.assertEqual(o1.order_id, o2.order_id)
        self.assertFalse(o1.duplicate_suppressed)
        self.assertTrue(o2.duplicate_suppressed)
        self.assertEqual(len(venue.get_open_orders("BTCUSDT-PERP")), 1)

    def test_pre_entry_margin_and_hedge_mode_check(self) -> None:
        good = SyntheticDerivativesVenue(margin_mode="ISOLATED", position_mode="HEDGE")
        bad = SyntheticDerivativesVenue(margin_mode="CROSS", position_mode="ONE_WAY")
        self.assertTrue(good.verify_pre_entry_margin_mode("BTCUSDT-PERP").passed)
        bad_res = bad.verify_pre_entry_margin_mode("BTCUSDT-PERP")
        self.assertFalse(bad_res.passed)
        self.assertEqual(len(bad_res.reasons), 2)

    def test_stop_before_cancel_and_orphan_order_cleanup(self) -> None:
        venue = SyntheticDerivativesVenue(seed=20261214)
        venue.open_synthetic_position(
            symbol="BTCUSDT-PERP",
            position_side="LONG",
            quantity=Decimal("0.20"),
            entry_price=Decimal("64000.00"),
        )
        old_stop = venue.place_order(
            OrderRequest(
                symbol="BTCUSDT-PERP",
                side="SELL",
                position_side="LONG",
                order_type="STOP_MARKET",
                quantity=Decimal("0.20"),
                price=Decimal("62500.00"),
                reduce_only=True,
                client_order_id="old_stop_id",
            )
        )
        venue.fail_next_stop_placement = True
        failed = venue.replace_stop_order_safe(
            symbol="BTCUSDT-PERP",
            position_side="LONG",
            old_stop_order_id=old_stop.order_id,
            new_stop_price=Decimal("63200.00"),
            quantity=Decimal("0.20"),
            client_order_id="new_stop_fail",
        )
        self.assertFalse(failed.success)
        self.assertFalse(failed.old_stop_cancelled)
        self.assertEqual(failed.min_active_stops_during_swap, 1)

        ok = venue.replace_stop_order_safe(
            symbol="BTCUSDT-PERP",
            position_side="LONG",
            old_stop_order_id=old_stop.order_id,
            new_stop_price=Decimal("63200.00"),
            quantity=Decimal("0.20"),
            client_order_id="new_stop_ok",
        )
        self.assertTrue(ok.success)
        self.assertTrue(ok.new_stop_confirmed_before_cancel)
        self.assertEqual(ok.min_active_stops_during_swap, 1)

        # Close position externally and verify orphan sweep cancels remaining stop.
        venue.simulate_manual_position_reduction(
            symbol="BTCUSDT-PERP", position_side="LONG", new_quantity=Decimal("0")
        )
        swept = venue.cleanup_orphan_orders("BTCUSDT-PERP")
        self.assertEqual(len(swept), 1)
        self.assertEqual(len(venue.get_open_orders("BTCUSDT-PERP")), 0)

    def test_sqlite_trial_registry_blocks_update_delete_and_unregistered_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="trial_reg_") as td:
            db_path = Path(td) / "trials.sqlite3"
            spec = {"hypothesis_id": "test_hyp", "threshold": "1.50", "synthetic": True}
            with TrialRegistry(db_path) as reg:
                committed = reg.preregister(hypothesis_id="test_hyp", spec=spec)
                self.assertEqual(len(committed.spec_sha256), 64)

                # Duplicate pre-registration is blocked.
                with self.assertRaises(sqlite3.IntegrityError):
                    reg.preregister(hypothesis_id="test_hyp", spec=spec)

                # Tampering with spec before recording outcome is blocked.
                tampered_spec = {**spec, "threshold": "9.99"}
                dummy_outcome = ForwardVetoOutcome(
                    hypothesis_id="test_hyp",
                    title="Test",
                    spec_sha256=committed.spec_sha256,
                    trade_count=10,
                    win_rate_pct=Decimal("40.00"),
                    gross_return_pct=Decimal("-1.00"),
                    base_net_return_pct=Decimal("-2.00"),
                    double_friction_net_return_pct=Decimal("-3.00"),
                    mirror_net_return_pct=Decimal("0.50"),
                    random_day_mean_pct=Decimal("-0.50"),
                    random_day_p90_pct=Decimal("1.00"),
                    beats_base_friction=False,
                    beats_double_friction=False,
                    beats_mirror_control=False,
                    beats_random_day_placebo=False,
                    verdict="VETOED_CONTROLS",
                    veto_reasons=("FAILED_BASE_FRICTION",),
                    diagnosis="Vetoed test.",
                )
                with self.assertRaises(PreregistrationViolationError):
                    reg.record_outcome(spec=tampered_spec, outcome=dummy_outcome)

                # Unregistered hypothesis cannot record outcome.
                unreg_outcome = ForwardVetoOutcome(
                    **{**dummy_outcome.__dict__, "hypothesis_id": "never_registered"}
                )
                with self.assertRaises(PreregistrationViolationError):
                    reg.record_outcome(spec=spec, outcome=unreg_outcome)

                # Valid pre-registered outcome succeeds.
                reg.record_outcome(spec=spec, outcome=dummy_outcome)

                # SQLite triggers block UPDATE and DELETE on both tables.
                proof = reg.verify_triggers_block_mutation("test_hyp")
                self.assertTrue(all(proof.values()))
                self.assertEqual(len(reg.list_preregistered()), 1)
                self.assertEqual(len(reg.list_outcomes()), 1)

    def test_forward_veto_harness_outcomes_and_immutability(self) -> None:
        result = run_forward_veto_harness(seed=20261214)
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["preregistered_count"], 3)
        self.assertEqual(result["passed_count"], 1)
        self.assertEqual(result["vetoed_count"], 2)
        self.assertEqual(result["passed_hypotheses"], ["liquidation_cascade_fade"])
        self.assertTrue(all(result["sqlite_immutability_proof"].values()))

        by_id = {h["hypothesis_id"]: h for h in result["hypotheses"]}
        liq = by_id["liquidation_cascade_fade"]
        disloc = by_id["cross_exchange_dislocation"]
        fund = by_id["funding_oi_crowding"]

        self.assertEqual(liq["verdict"], "PASS_TO_FORWARD_PAPER")
        self.assertTrue(liq["beats_mirror_control"])
        self.assertTrue(liq["beats_random_day_placebo"])
        self.assertGreater(Decimal(liq["double_friction_net_return_pct"]), Decimal("0"))

        self.assertEqual(disloc["verdict"], "VETOED_DOUBLE_FRICTION")
        self.assertGreater(Decimal(disloc["base_net_return_pct"]), Decimal("0"))
        self.assertLess(Decimal(disloc["double_friction_net_return_pct"]), Decimal("0"))

        self.assertEqual(fund["verdict"], "VETOED_CONTROLS")
        self.assertLess(Decimal(fund["base_net_return_pct"]), Decimal("0"))

    def test_stream_alignment_rejects_seq_gap_ts_mismatch_and_length_mismatch(self) -> None:
        venue = SyntheticDerivativesVenue(seed=20261214, total_steps=40)
        candles = list(venue.fetch_candles("BTCUSDT-PERP", limit=40))
        liqs = list(venue.fetch_liquidations("BTCUSDT-PERP", limit=40))
        basis = list(venue.fetch_cross_exchange_basis("BTCUSDT-PERP", limit=40))
        funding = list(venue.fetch_funding_oi_state("BTCUSDT-PERP", limit=40))

        self.assertEqual(validate_stream_alignment(candles, liqs, basis, funding), 40)

        # Length mismatch raises ValueError.
        with self.assertRaises(ValueError):
            validate_stream_alignment(candles[:-1], liqs, basis, funding)

        # Sequence misalignment at index 10 raises ValueError.
        bad_seq_candles = list(candles)
        bad_seq_candles[10] = VenueCandle(**{**candles[10].__dict__, "seq": 999})
        with self.assertRaises(ValueError):
            validate_stream_alignment(bad_seq_candles, liqs, basis, funding)

        # Timestamp mismatch at index 12 raises ValueError.
        bad_ts_candles = list(candles)
        bad_ts_candles[12] = VenueCandle(**{**candles[12].__dict__, "ts": "2099-01-01T00:00:00Z"})
        with self.assertRaises(ValueError):
            validate_stream_alignment(bad_ts_candles, liqs, basis, funding)

        # Dropped middle bar creating a sequence gap across all 4 feeds raises ValueError.
        with self.assertRaises(ValueError):
            validate_stream_alignment(
                candles[:15] + candles[16:],
                liqs[:15] + liqs[16:],
                basis[:15] + basis[16:],
                funding[:15] + funding[16:],
            )

    def test_sqlite_trial_registry_blocks_insert_or_replace_and_mismatched_outcome_sha(self) -> None:
        with tempfile.TemporaryDirectory(prefix="trial_replace_") as td:
            db_path = Path(td) / "immut.sqlite3"
            spec = {"hypothesis_id": "replace_probe", "param": "1.00", "synthetic": True}
            with TrialRegistry(db_path) as reg:
                committed = reg.preregister(hypothesis_id="replace_probe", spec=spec)

                # Outcome carrying forged spec_sha256 alongside valid spec must raise ValueError.
                forged_outcome = ForwardVetoOutcome(
                    hypothesis_id="replace_probe",
                    title="Forged",
                    spec_sha256="0" * 64,
                    trade_count=10,
                    win_rate_pct=Decimal("50.00"),
                    gross_return_pct=Decimal("1.00"),
                    base_net_return_pct=Decimal("0.50"),
                    double_friction_net_return_pct=Decimal("-0.50"),
                    mirror_net_return_pct=Decimal("-1.00"),
                    random_day_mean_pct=Decimal("0.00"),
                    random_day_p90_pct=Decimal("0.50"),
                    beats_base_friction=True,
                    beats_double_friction=False,
                    beats_mirror_control=True,
                    beats_random_day_placebo=False,
                    verdict="VETOED_DOUBLE_FRICTION",
                    veto_reasons=("FAILED_DOUBLE_FRICTION",),
                    diagnosis="Test.",
                )
                with self.assertRaises(ValueError):
                    reg.record_outcome(spec=spec, outcome=forged_outcome)

                # Legitimate outcome commits cleanly.
                real_outcome = ForwardVetoOutcome(
                    **{**forged_outcome.__dict__, "spec_sha256": committed.spec_sha256}
                )
                reg.record_outcome(spec=spec, outcome=real_outcome)

                # Verify recursive_triggers=ON and INSERT OR REPLACE blocked on both tables.
                proof = reg.verify_triggers_block_mutation("replace_probe")
                self.assertTrue(proof["recursive_triggers_enabled"])
                self.assertTrue(proof["prereg_replace_blocked"])
                self.assertTrue(proof["outcome_replace_blocked"])
                self.assertTrue(all(proof.values()))

                # Original committed SHA and verdict must remain untouched.
                still_there = reg.get_preregistered("replace_probe")
                self.assertIsNotNone(still_there)
                self.assertEqual(still_there.spec_sha256, committed.spec_sha256)
                self.assertEqual(reg.list_outcomes()[0]["verdict"], "VETOED_DOUBLE_FRICTION")

    def test_stop_replacement_rejects_reused_old_client_order_id_without_cancelling_stop(self) -> None:
        venue = SyntheticDerivativesVenue(seed=20261214)
        venue.open_synthetic_position(
            symbol="BTCUSDT-PERP",
            position_side="LONG",
            quantity=Decimal("0.50"),
            entry_price=Decimal("64000.00"),
        )
        old_stop = venue.place_order(
            OrderRequest(
                symbol="BTCUSDT-PERP",
                side="SELL",
                position_side="LONG",
                order_type="STOP_MARKET",
                quantity=Decimal("0.50"),
                price=Decimal("62500.00"),
                reduce_only=True,
                client_order_id="stop_cid_1",
            )
        )
        # Reusing old_stop.client_order_id MUST fail closed without cancelling the only active stop!
        same_cid_res = venue.replace_stop_order_safe(
            symbol="BTCUSDT-PERP",
            position_side="LONG",
            old_stop_order_id=old_stop.order_id,
            new_stop_price=Decimal("63200.00"),
            quantity=Decimal("0.50"),
            client_order_id="stop_cid_1",
        )
        self.assertFalse(same_cid_res.success)
        self.assertFalse(same_cid_res.old_stop_cancelled)
        self.assertEqual(same_cid_res.min_active_stops_during_swap, 1)
        open_stops = [
            o for o in venue.get_open_orders("BTCUSDT-PERP") if o.order_type == "STOP_MARKET"
        ]
        self.assertEqual(len(open_stops), 1)
        self.assertEqual(open_stops[0].order_id, old_stop.order_id)

        # Also test colliding with an earlier unrelated client_order_id (duplicate_suppressed=True).
        venue.place_order(
            OrderRequest(
                symbol="BTCUSDT-PERP",
                side="BUY",
                position_side="LONG",
                order_type="LIMIT",
                quantity=Decimal("0.10"),
                price=Decimal("61000.00"),
                reduce_only=False,
                client_order_id="unrelated_existing_cid",
            )
        )
        dup_cid_res = venue.replace_stop_order_safe(
            symbol="BTCUSDT-PERP",
            position_side="LONG",
            old_stop_order_id=old_stop.order_id,
            new_stop_price=Decimal("63200.00"),
            quantity=Decimal("0.50"),
            client_order_id="unrelated_existing_cid",
        )
        self.assertFalse(dup_cid_res.success)
        self.assertFalse(dup_cid_res.old_stop_cancelled)
        open_stops_after = [
            o for o in venue.get_open_orders("BTCUSDT-PERP") if o.order_type == "STOP_MARKET"
        ]
        self.assertEqual(len(open_stops_after), 1)
        self.assertEqual(open_stops_after[0].order_id, old_stop.order_id)

    def test_derivatives_placebo_windows_never_overlap(self) -> None:
        import random

        rng = random.Random(20261214)
        durations = [3] * 15
        for _ in range(50):
            wins = sample_non_overlapping_windows(durations, min_start=5, total_bars=360, rng=rng)
            self.assertEqual(len(wins), 15)
            for idx in range(len(wins)):
                s, e = wins[idx]
                self.assertEqual(e - s, 3)
                self.assertGreaterEqual(s, 5)
                self.assertLess(e, 360)
                if idx > 0:
                    self.assertGreater(s, wins[idx - 1][1])


if __name__ == "__main__":
    unittest.main()
