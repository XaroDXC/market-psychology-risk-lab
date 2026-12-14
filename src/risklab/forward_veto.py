"""Immutable SQLite trial pre-registration registry and Forward-First derivatives veto harness.

Core discipline:
1. Every hypothesis specification is serialized canonically, hashed with SHA-256,
   and committed to SQLite BEFORE a single bar of evaluation runs.
2. SQLite ``PRAGMA recursive_triggers = ON`` plus ``BEFORE INSERT`` duplicate-ID,
   ``BEFORE UPDATE``, and ``BEFORE DELETE`` triggers (``RAISE(ABORT, ...)``)
   make both ``preregistered_trials`` and ``trial_outcomes`` strictly append-only
   so failed hypotheses can never be erased, updated, or replaced via
   ``INSERT OR REPLACE``.
3. All derivatives streams are strictly aligned by matching ``seq`` and ``ts``
   (failing fast with ``ValueError`` on sequence gaps or timestamp drift), and
   every hypothesis must survive base friction, 2x friction stress, exact mirror
   inversion, and a non-overlapping seeded random-day placebo before forward paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from typing import Any, Literal, Sequence

from risklab.playbooks.controls import sample_non_overlapping_windows
from risklab.risk_engine import BPS_DIVISOR, CENT, ZERO, ExecutionCostModel
from risklab.venue_adapter import (
    CrossExchangeBasisTick,
    FundingOIState,
    LiquidationEvent,
    SyntheticDerivativesVenue,
    VenueAdapter,
    VenueCandle,
)

Side = Literal["LONG", "SHORT"]


def _q2(val: Decimal) -> Decimal:
    return val.quantize(CENT, rounding=ROUND_HALF_UP)


def canonical_spec_json(spec: dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)


def spec_sha256(spec: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_spec_json(spec).encode("utf-8")).hexdigest()


class PreregistrationViolationError(RuntimeError):
    """Raised when evaluation runs without matching pre-registered spec commitment."""


@dataclass(frozen=True)
class PreregisteredTrial:
    hypothesis_id: str
    spec_canonical_json: str
    spec_sha256: str
    registered_at_utc: str
    synthetic: bool = True


@dataclass(frozen=True)
class ForwardVetoOutcome:
    hypothesis_id: str
    title: str
    spec_sha256: str
    trade_count: int
    win_rate_pct: Decimal
    gross_return_pct: Decimal
    base_net_return_pct: Decimal
    double_friction_net_return_pct: Decimal
    mirror_net_return_pct: Decimal
    random_day_mean_pct: Decimal
    random_day_p90_pct: Decimal
    beats_base_friction: bool
    beats_double_friction: bool
    beats_mirror_control: bool
    beats_random_day_placebo: bool
    verdict: str
    veto_reasons: tuple[str, ...]
    diagnosis: str
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "title": self.title,
            "spec_sha256": self.spec_sha256,
            "trade_count": self.trade_count,
            "win_rate_pct": str(self.win_rate_pct),
            "gross_return_pct": str(self.gross_return_pct),
            "base_net_return_pct": str(self.base_net_return_pct),
            "double_friction_net_return_pct": str(self.double_friction_net_return_pct),
            "mirror_net_return_pct": str(self.mirror_net_return_pct),
            "random_day_mean_pct": str(self.random_day_mean_pct),
            "random_day_p90_pct": str(self.random_day_p90_pct),
            "beats_base_friction": self.beats_base_friction,
            "beats_double_friction": self.beats_double_friction,
            "beats_mirror_control": self.beats_mirror_control,
            "beats_random_day_placebo": self.beats_random_day_placebo,
            "verdict": self.verdict,
            "veto_reasons": list(self.veto_reasons),
            "diagnosis": self.diagnosis,
            "synthetic": self.synthetic,
        }


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA recursive_triggers = ON;

CREATE TABLE IF NOT EXISTS preregistered_trials (
    hypothesis_id TEXT PRIMARY KEY,
    spec_canonical_json TEXT NOT NULL,
    spec_sha256 TEXT NOT NULL,
    registered_at_utc TEXT NOT NULL,
    synthetic INTEGER NOT NULL CHECK (synthetic = 1)
);

CREATE TABLE IF NOT EXISTS trial_outcomes (
    outcome_id INTEGER PRIMARY KEY AUTOINCREMENT,
    hypothesis_id TEXT NOT NULL UNIQUE REFERENCES preregistered_trials(hypothesis_id),
    verdict TEXT NOT NULL,
    gross_return_pct TEXT NOT NULL,
    base_net_return_pct TEXT NOT NULL,
    double_friction_net_return_pct TEXT NOT NULL,
    mirror_net_return_pct TEXT NOT NULL,
    random_day_mean_pct TEXT NOT NULL,
    random_day_p90_pct TEXT NOT NULL,
    trade_count INTEGER NOT NULL,
    veto_reasons_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    evaluated_at_utc TEXT NOT NULL,
    outcome_sha256 TEXT NOT NULL,
    synthetic INTEGER NOT NULL CHECK (synthetic = 1)
);

CREATE TRIGGER IF NOT EXISTS trg_prereg_no_replace_insert
BEFORE INSERT ON preregistered_trials
WHEN EXISTS (SELECT 1 FROM preregistered_trials WHERE hypothesis_id = NEW.hypothesis_id)
BEGIN
    SELECT RAISE(ABORT, 'preregistered_trials is immutable: duplicate or REPLACE insert forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_prereg_no_update
BEFORE UPDATE ON preregistered_trials
BEGIN
    SELECT RAISE(ABORT, 'preregistered_trials is immutable: UPDATE forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_prereg_no_delete
BEFORE DELETE ON preregistered_trials
BEGIN
    SELECT RAISE(ABORT, 'preregistered_trials is immutable: DELETE forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_outcomes_no_replace_insert
BEFORE INSERT ON trial_outcomes
WHEN EXISTS (SELECT 1 FROM trial_outcomes WHERE hypothesis_id = NEW.hypothesis_id)
BEGIN
    SELECT RAISE(ABORT, 'trial_outcomes is immutable: duplicate or REPLACE insert forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_outcomes_no_update
BEFORE UPDATE ON trial_outcomes
BEGIN
    SELECT RAISE(ABORT, 'trial_outcomes is immutable: UPDATE forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_outcomes_no_delete
BEFORE DELETE ON trial_outcomes
BEGIN
    SELECT RAISE(ABORT, 'trial_outcomes is immutable: DELETE forbidden');
END;
"""


class TrialRegistry:
    """Append-only SQLite pre-registration registry protected by DB triggers."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA recursive_triggers = ON")
        self._conn.executescript(SCHEMA_SQL)
        # Re-assert connection-scoped PRAGMAs after executescript.
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA recursive_triggers = ON")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TrialRegistry":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def preregister(
        self,
        *,
        hypothesis_id: str,
        spec: dict[str, Any],
        registered_at_utc: str | None = None,
    ) -> PreregisteredTrial:
        """Commit hypothesis ID, canonical spec JSON, and SHA-256 BEFORE evaluation."""
        if not hypothesis_id.strip():
            raise ValueError("hypothesis_id must be non-empty")
        canonical = canonical_spec_json(spec)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        ts = registered_at_utc or datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO preregistered_trials (
                    hypothesis_id, spec_canonical_json, spec_sha256, registered_at_utc, synthetic
                ) VALUES (?, ?, ?, ?, 1)
                """,
                (hypothesis_id, canonical, digest, ts),
            )
        return PreregisteredTrial(
            hypothesis_id=hypothesis_id,
            spec_canonical_json=canonical,
            spec_sha256=digest,
            registered_at_utc=ts,
        )

    def get_preregistered(self, hypothesis_id: str) -> PreregisteredTrial | None:
        row = self._conn.execute(
            """
            SELECT hypothesis_id, spec_canonical_json, spec_sha256, registered_at_utc
            FROM preregistered_trials
            WHERE hypothesis_id = ?
            """,
            (hypothesis_id,),
        ).fetchone()
        if row is None:
            return None
        return PreregisteredTrial(
            hypothesis_id=row["hypothesis_id"],
            spec_canonical_json=row["spec_canonical_json"],
            spec_sha256=row["spec_sha256"],
            registered_at_utc=row["registered_at_utc"],
        )

    def assert_preregistered(self, hypothesis_id: str, spec: dict[str, Any]) -> PreregisteredTrial:
        """Verify hypothesis was committed before evaluation and spec bytes are unchanged."""
        committed = self.get_preregistered(hypothesis_id)
        if committed is None:
            raise PreregistrationViolationError(
                f"Hypothesis {hypothesis_id!r} must be pre-registered BEFORE evaluation"
            )
        actual_sha = spec_sha256(spec)
        if actual_sha != committed.spec_sha256:
            raise PreregistrationViolationError(
                f"Spec SHA-256 mismatch for {hypothesis_id!r}: "
                f"committed {committed.spec_sha256}, got {actual_sha}"
            )
        return committed

    def record_outcome(
        self,
        *,
        spec: dict[str, Any],
        outcome: ForwardVetoOutcome,
        evaluated_at_utc: str | None = None,
    ) -> str:
        """Append immutable evaluation outcome after verifying pre-registration and spec SHA-256."""
        committed = self.assert_preregistered(outcome.hypothesis_id, spec)
        if outcome.spec_sha256 != committed.spec_sha256:
            raise ValueError(
                f"Outcome spec_sha256 mismatch for {outcome.hypothesis_id!r}: "
                f"registered {committed.spec_sha256}, outcome carried {outcome.spec_sha256}"
            )
        ts = evaluated_at_utc or datetime(2025, 1, 5, 0, 0, 0, tzinfo=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        metrics_json = canonical_spec_json(outcome.to_dict())
        reasons_json = json.dumps(list(outcome.veto_reasons), separators=(",", ":"))
        outcome_digest = hashlib.sha256(
            f"{outcome.hypothesis_id}|{outcome.spec_sha256}|{metrics_json}".encode("utf-8")
        ).hexdigest()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO trial_outcomes (
                    hypothesis_id,
                    verdict,
                    gross_return_pct,
                    base_net_return_pct,
                    double_friction_net_return_pct,
                    mirror_net_return_pct,
                    random_day_mean_pct,
                    random_day_p90_pct,
                    trade_count,
                    veto_reasons_json,
                    metrics_json,
                    evaluated_at_utc,
                    outcome_sha256,
                    synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    outcome.hypothesis_id,
                    outcome.verdict,
                    str(outcome.gross_return_pct),
                    str(outcome.base_net_return_pct),
                    str(outcome.double_friction_net_return_pct),
                    str(outcome.mirror_net_return_pct),
                    str(outcome.random_day_mean_pct),
                    str(outcome.random_day_p90_pct),
                    outcome.trade_count,
                    reasons_json,
                    metrics_json,
                    ts,
                    outcome_digest,
                ),
            )
        return outcome_digest

    def list_preregistered(self) -> list[PreregisteredTrial]:
        rows = self._conn.execute(
            """
            SELECT hypothesis_id, spec_canonical_json, spec_sha256, registered_at_utc
            FROM preregistered_trials
            ORDER BY rowid ASC
            """
        ).fetchall()
        return [
            PreregisteredTrial(
                hypothesis_id=r["hypothesis_id"],
                spec_canonical_json=r["spec_canonical_json"],
                spec_sha256=r["spec_sha256"],
                registered_at_utc=r["registered_at_utc"],
            )
            for r in rows
        ]

    def list_outcomes(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT hypothesis_id, verdict, base_net_return_pct, double_friction_net_return_pct,
                   mirror_net_return_pct, random_day_mean_pct, random_day_p90_pct,
                   trade_count, outcome_sha256, evaluated_at_utc
            FROM trial_outcomes
            ORDER BY outcome_id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def verify_triggers_block_mutation(self, hypothesis_id: str) -> dict[str, bool]:
        """Prove SQLite triggers block UPDATE, DELETE, and INSERT OR REPLACE on both tables."""
        prereg_update_blocked = False
        prereg_delete_blocked = False
        prereg_replace_blocked = False
        outcome_update_blocked = False
        outcome_delete_blocked = False
        outcome_replace_blocked = False

        try:
            self._conn.execute(
                "UPDATE preregistered_trials SET spec_sha256 = 'tampered' WHERE hypothesis_id = ?",
                (hypothesis_id,),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            self._conn.rollback()
            prereg_update_blocked = True

        try:
            self._conn.execute(
                "DELETE FROM preregistered_trials WHERE hypothesis_id = ?",
                (hypothesis_id,),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            self._conn.rollback()
            prereg_delete_blocked = True

        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO preregistered_trials (
                    hypothesis_id, spec_canonical_json, spec_sha256, registered_at_utc, synthetic
                ) VALUES (?, '{}', 'forged', '2025-01-09T00:00:00Z', 1)
                """,
                (hypothesis_id,),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            self._conn.rollback()
            prereg_replace_blocked = True

        try:
            self._conn.execute(
                "UPDATE trial_outcomes SET verdict = 'FORGED_PASS' WHERE hypothesis_id = ?",
                (hypothesis_id,),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            self._conn.rollback()
            outcome_update_blocked = True

        try:
            self._conn.execute(
                "DELETE FROM trial_outcomes WHERE hypothesis_id = ?",
                (hypothesis_id,),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            self._conn.rollback()
            outcome_delete_blocked = True

        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO trial_outcomes (
                    hypothesis_id, verdict, gross_return_pct, base_net_return_pct,
                    double_friction_net_return_pct, mirror_net_return_pct,
                    random_day_mean_pct, random_day_p90_pct, trade_count,
                    veto_reasons_json, metrics_json, evaluated_at_utc,
                    outcome_sha256, synthetic
                ) VALUES (?, 'FORGED_PASS', '0', '0', '0', '0', '0', '0', 1, '[]', '{}',
                          '2025-01-09T00:00:00Z', 'forged', 1)
                """,
                (hypothesis_id,),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            self._conn.rollback()
            outcome_replace_blocked = True

        recursive_on = bool(
            self._conn.execute("PRAGMA recursive_triggers").fetchone()[0]
        )

        return {
            "recursive_triggers_enabled": recursive_on,
            "prereg_update_blocked": prereg_update_blocked,
            "prereg_delete_blocked": prereg_delete_blocked,
            "prereg_replace_blocked": prereg_replace_blocked,
            "outcome_update_blocked": outcome_update_blocked,
            "outcome_delete_blocked": outcome_delete_blocked,
            "outcome_replace_blocked": outcome_replace_blocked,
        }


ImmutableTrialRegistry = TrialRegistry


# ---------------------------------------------------------------------------
# Forward-First Derivatives Hypothesis Templates & Control Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DerivTrade:
    side: Side
    entry_seq: int
    exit_seq: int
    entry_price: Decimal
    exit_price: Decimal


def validate_stream_alignment(
    candles: Sequence[VenueCandle],
    liqs: Sequence[LiquidationEvent],
    basis_ticks: Sequence[CrossExchangeBasisTick],
    funding_states: Sequence[FundingOIState],
) -> int:
    """Verify all four derivatives streams match 1:1 on ``seq`` and ``ts`` with zero gaps."""
    lengths = (len(candles), len(liqs), len(basis_ticks), len(funding_states))
    if len(set(lengths)) != 1:
        raise ValueError(
            f"Stream length mismatch across venue feeds: "
            f"candles={lengths[0]}, liqs={lengths[1]}, basis={lengths[2]}, funding={lengths[3]}"
        )
    n = lengths[0]
    for i in range(n):
        c, lq, bs, fn = candles[i], liqs[i], basis_ticks[i], funding_states[i]
        if not (c.seq == lq.seq == bs.seq == fn.seq):
            raise ValueError(
                f"Sequence misalignment at index {i}: "
                f"candle={c.seq}, liq={lq.seq}, basis={bs.seq}, funding={fn.seq}"
            )
        if not (c.ts == lq.ts == bs.ts == fn.ts):
            raise ValueError(
                f"Timestamp misalignment at index {i}: "
                f"candle={c.ts}, liq={lq.ts}, basis={bs.ts}, funding={fn.ts}"
            )
        if i > 0:
            prev = candles[i - 1]
            if c.seq != prev.seq + 1:
                raise ValueError(
                    f"Sequence gap detected between index {i - 1} (seq={prev.seq}) "
                    f"and index {i} (seq={c.seq})"
                )
            if c.ts <= prev.ts:
                raise ValueError(
                    f"Non-monotonic timestamp at index {i}: {prev.ts} -> {c.ts}"
                )
    return n


def default_derivatives_specs() -> list[dict[str, Any]]:
    """Three public synthetic derivatives hypothesis templates pre-registered before testing."""
    return [
        {
            "hypothesis_id": "liquidation_cascade_fade",
            "title": "Liquidation Cascade Exhaustion Fade",
            "symbol": "BTCUSDT-PERP",
            "min_cascade_intensity": "2.20",
            "min_notional_usd": "7500000.00",
            "hold_bars": 4,
            "leverage_cap": 3,
            "synthetic": True,
        },
        {
            "hypothesis_id": "cross_exchange_dislocation",
            "title": "Cross-Exchange Basis Dislocation Convergence",
            "symbol": "BTCUSDT-PERP",
            "min_basis_bps": "12.00",
            "max_clock_skew_ms": 250,
            "hold_bars": 1,
            "leverage_cap": 3,
            "synthetic": True,
        },
        {
            "hypothesis_id": "funding_oi_crowding",
            "title": "Funding and Open-Interest Crowding Fade",
            "symbol": "BTCUSDT-PERP",
            "min_funding_8h_bps": "6.50",
            "min_oi_change_pct": "2.00",
            "min_crowding_zscore": "1.90",
            "hold_bars": 5,
            "leverage_cap": 3,
            "synthetic": True,
        },
    ]


def _extract_trades_for_spec(
    spec: dict[str, Any],
    candles: Sequence[VenueCandle],
    liqs: Sequence[LiquidationEvent],
    basis_ticks: Sequence[CrossExchangeBasisTick],
    funding_states: Sequence[FundingOIState],
) -> list[_DerivTrade]:
    """Strictly causal next-bar-open trade generation from aligned venue streams."""
    n = validate_stream_alignment(candles, liqs, basis_ticks, funding_states)
    hid = spec["hypothesis_id"]
    hold_bars = int(spec["hold_bars"])
    trades: list[_DerivTrade] = []
    cooldown_until = 0

    for i in range(n - hold_bars - 1):
        if i < cooldown_until:
            continue
        side: Side | None = None

        if hid == "liquidation_cascade_fade":
            liq = liqs[i]
            min_int = Decimal(str(spec["min_cascade_intensity"]))
            min_notional = Decimal(str(spec["min_notional_usd"]))
            if liq.cascade_intensity >= min_int and liq.notional_usd >= min_notional:
                if liq.side == "LONG_LIQ":
                    side = "LONG"
                elif liq.side == "SHORT_LIQ":
                    side = "SHORT"

        elif hid == "cross_exchange_dislocation":
            tick = basis_ticks[i]
            min_bps = Decimal(str(spec["min_basis_bps"]))
            max_skew = int(spec["max_clock_skew_ms"])
            if abs(tick.clock_skew_ms) <= max_skew and abs(tick.basis_bps) >= min_bps:
                # Positive basis (Venue A rich vs Venue B) -> SHORT Venue A convergence.
                side = "SHORT" if tick.basis_bps > ZERO else "LONG"

        elif hid == "funding_oi_crowding":
            st = funding_states[i]
            min_fund = Decimal(str(spec["min_funding_8h_bps"]))
            min_oi = Decimal(str(spec["min_oi_change_pct"]))
            min_z = Decimal(str(spec["min_crowding_zscore"]))
            if abs(st.funding_rate_8h_bps) >= min_fund and st.oi_change_pct >= min_oi:
                if st.crowding_zscore >= min_z and st.funding_rate_8h_bps > ZERO:
                    side = "SHORT"
                elif st.crowding_zscore <= -min_z and st.funding_rate_8h_bps < ZERO:
                    side = "LONG"

        if side is not None:
            entry_seq = i + 1
            exit_seq = min(n - 1, entry_seq + hold_bars - 1)
            entry_px = candles[entry_seq].open
            exit_px = candles[exit_seq].close
            trades.append(
                _DerivTrade(
                    side=side,
                    entry_seq=entry_seq,
                    exit_seq=exit_seq,
                    entry_price=entry_px,
                    exit_price=exit_px,
                )
            )
            cooldown_until = exit_seq + 1

    return trades


def _score_trade_list(
    trades: Sequence[_DerivTrade],
    *,
    round_trip_cost_bps: Decimal,
    invert_side: bool = False,
) -> tuple[Decimal, Decimal]:
    """Compute cumulative compounded return % and win rate % over fixed 1x notional exposure."""
    if not trades:
        return ZERO, ZERO
    equity = Decimal("1.000000")
    cost_frac = round_trip_cost_bps / BPS_DIVISOR
    wins = 0
    for tr in trades:
        side: Side = (
            ("SHORT" if tr.side == "LONG" else "LONG") if invert_side else tr.side
        )
        if side == "LONG":
            gross_ret = (tr.exit_price - tr.entry_price) / tr.entry_price
        else:
            gross_ret = (tr.entry_price - tr.exit_price) / tr.entry_price
        net_ret = gross_ret - cost_frac
        if net_ret > ZERO:
            wins += 1
        equity = equity * (Decimal("1") + net_ret)
    ret_pct = _q2((equity - Decimal("1")) * Decimal("100"))
    win_rate = _q2((Decimal(wins) / Decimal(len(trades))) * Decimal("100"))
    return ret_pct, win_rate


def _derivatives_random_day_placebo(
    trades: Sequence[_DerivTrade],
    candles: Sequence[VenueCandle],
    *,
    round_trip_cost_bps: Decimal,
    seed: int,
    hypothesis_id: str,
    trials: int = 30,
) -> tuple[Decimal, Decimal]:
    """Run non-overlapping seeded random-day placebo matching main-run concurrency rules."""
    if not trades or len(candles) < 20:
        return ZERO, ZERO
    salt = int(hashlib.sha256(hypothesis_id.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed ^ salt)
    results: list[Decimal] = []

    for _ in range(trials):
        shuffled = list(trades)
        rng.shuffle(shuffled)
        durations = [max(0, tr.exit_seq - tr.entry_seq) for tr in shuffled]
        windows = sample_non_overlapping_windows(
            durations,
            min_start=5,
            total_bars=len(candles),
            rng=rng,
        )
        synthetic_trades = [
            _DerivTrade(
                side=tr.side,
                entry_seq=start,
                exit_seq=end,
                entry_price=candles[start].open,
                exit_price=candles[end].close,
            )
            for tr, (start, end) in zip(shuffled, windows)
        ]
        ret_pct, _wr = _score_trade_list(
            synthetic_trades, round_trip_cost_bps=round_trip_cost_bps
        )
        results.append(ret_pct)

    ordered = sorted(results)
    mean_ret = _q2(sum(ordered, ZERO) / Decimal(len(ordered)))
    p90_ret = ordered[min(len(ordered) - 1, int(len(ordered) * 0.90))]
    return mean_ret, p90_ret


def run_forward_veto_harness(
    *,
    venue: VenueAdapter | None = None,
    registry: TrialRegistry | None = None,
    seed: int = 20261214,
    base_cost_model: ExecutionCostModel | None = None,
) -> dict[str, Any]:
    """Pre-register all 3 derivatives templates in SQLite and evaluate with strict veto gates."""
    active_venue = venue if venue is not None else SyntheticDerivativesVenue(seed=seed, total_steps=360)
    owns_registry = registry is None
    active_registry = registry if registry is not None else TrialRegistry(":memory:")

    # Standard 1x round-trip friction: 2 * (commission + half_spread + slippage).
    costs = (
        base_cost_model
        if base_cost_model is not None
        else ExecutionCostModel(
            commission_bps=Decimal("3.0"),
            half_spread_bps=Decimal("1.5"),
            slippage_bps=Decimal("2.0"),
            stop_slippage_bps=Decimal("4.0"),
        )
    )
    rt_base_bps = Decimal("2") * (
        costs.commission_bps + costs.half_spread_bps + costs.slippage_bps
    )
    rt_double_bps = rt_base_bps * Decimal("2")

    specs = default_derivatives_specs()
    try:
        # Phase 1: Pre-register EVERY hypothesis BEFORE fetching streams or running evaluation.
        committed_map: dict[str, PreregisteredTrial] = {}
        for spec in specs:
            hid = spec["hypothesis_id"]
            existing = active_registry.get_preregistered(hid)
            if existing is None:
                committed_map[hid] = active_registry.preregister(hypothesis_id=hid, spec=spec)
            else:
                committed_map[hid] = active_registry.assert_preregistered(hid, spec)

        # Phase 2: Fetch synchronized venue feeds through abstract VenueAdapter interface.
        symbol = "BTCUSDT-PERP"
        candles = active_venue.fetch_candles(symbol, timeframe="15m", limit=360)
        liqs = active_venue.fetch_liquidations(symbol, limit=360)
        basis_ticks = active_venue.fetch_cross_exchange_basis(symbol, limit=360)
        funding_states = active_venue.fetch_funding_oi_state(symbol, limit=360)
        validate_stream_alignment(candles, liqs, basis_ticks, funding_states)

        # Phase 3: Evaluate each pre-registered hypothesis and commit immutable outcome.
        outcomes: list[ForwardVetoOutcome] = []
        for spec in specs:
            hid = spec["hypothesis_id"]
            committed = active_registry.assert_preregistered(hid, spec)
            trades = _extract_trades_for_spec(spec, candles, liqs, basis_ticks, funding_states)

            gross_pct, _g_wr = _score_trade_list(trades, round_trip_cost_bps=ZERO)
            base_pct, win_rate = _score_trade_list(trades, round_trip_cost_bps=rt_base_bps)
            dbl_pct, _d_wr = _score_trade_list(trades, round_trip_cost_bps=rt_double_bps)
            mirror_pct, _m_wr = _score_trade_list(
                trades, round_trip_cost_bps=rt_base_bps, invert_side=True
            )
            rand_mean, rand_p90 = _derivatives_random_day_placebo(
                trades,
                candles,
                round_trip_cost_bps=rt_base_bps,
                seed=seed,
                hypothesis_id=hid,
            )

            beats_base = base_pct > ZERO
            beats_double = dbl_pct > ZERO
            beats_mirror = base_pct > (mirror_pct + Decimal("1.50"))
            beats_placebo = base_pct > rand_p90 and base_pct > rand_mean

            reasons: list[str] = []
            if len(trades) < 8:
                reasons.append(f"INSUFFICIENT_SAMPLE ({len(trades)} < 8)")
            if not beats_base:
                reasons.append(f"FAILED_BASE_FRICTION (1x net {base_pct}% <= 0%)")
            if not beats_double:
                reasons.append(f"FAILED_DOUBLE_FRICTION (2x net {dbl_pct}% <= 0%)")
            if not beats_mirror:
                reasons.append(f"FAILED_MIRROR_CONTROL (base {base_pct}% vs mirror {mirror_pct}%)")
            if not beats_placebo:
                reasons.append(
                    f"FAILED_RANDOM_DAY_PLACEBO (base {base_pct}% vs random p90 {rand_p90}%)"
                )

            if not reasons:
                verdict = "PASS_TO_FORWARD_PAPER"
                diagnosis = (
                    f"Survived all four forward-veto checks across {len(trades)} events: "
                    f"1x net {base_pct}%, 2x net {dbl_pct}%, mirror {mirror_pct}%, "
                    f"random-day p90 {rand_p90}%."
                )
            elif beats_base and not beats_double:
                verdict = "VETOED_DOUBLE_FRICTION"
                diagnosis = (
                    f"Thin gross edge ({gross_pct}%) survived 1x friction ({base_pct}%) "
                    f"but collapsed to {dbl_pct}% under 2x friction stress ({rt_double_bps} bps RT)."
                )
            else:
                verdict = "VETOED_CONTROLS"
                diagnosis = (
                    f"Auto-vetoed across {len(trades)} events: 1x net {base_pct}%, "
                    f"2x net {dbl_pct}%, mirror {mirror_pct}%, random-day mean {rand_mean}%."
                )

            outcome = ForwardVetoOutcome(
                hypothesis_id=hid,
                title=spec["title"],
                spec_sha256=committed.spec_sha256,
                trade_count=len(trades),
                win_rate_pct=win_rate,
                gross_return_pct=gross_pct,
                base_net_return_pct=base_pct,
                double_friction_net_return_pct=dbl_pct,
                mirror_net_return_pct=mirror_pct,
                random_day_mean_pct=rand_mean,
                random_day_p90_pct=rand_p90,
                beats_base_friction=beats_base,
                beats_double_friction=beats_double,
                beats_mirror_control=beats_mirror,
                beats_random_day_placebo=beats_placebo,
                verdict=verdict,
                veto_reasons=tuple(reasons),
                diagnosis=diagnosis,
            )
            active_registry.record_outcome(spec=spec, outcome=outcome)
            outcomes.append(outcome)

        # Phase 4: Verify SQLite trigger immutability on a real committed failed trial.
        vetoed_ids = [o.hypothesis_id for o in outcomes if o.verdict != "PASS_TO_FORWARD_PAPER"]
        probe_id = vetoed_ids[0] if vetoed_ids else outcomes[0].hypothesis_id
        immutability_proof = active_registry.verify_triggers_block_mutation(probe_id)

        unregistered_blocked = False
        try:
            active_registry.assert_preregistered("unregistered_ghost_bot", {"synthetic": True})
        except PreregistrationViolationError:
            unregistered_blocked = True

        passed_ids = [o.hypothesis_id for o in outcomes if o.verdict == "PASS_TO_FORWARD_PAPER"]
        return {
            "synthetic": True,
            "venue": active_venue.venue_name,
            "symbol": symbol,
            "seed": seed,
            "base_round_trip_cost_bps": str(rt_base_bps),
            "double_round_trip_cost_bps": str(rt_double_bps),
            "preregistered_count": len(active_registry.list_preregistered()),
            "passed_count": len(passed_ids),
            "vetoed_count": len(vetoed_ids),
            "passed_hypotheses": passed_ids,
            "vetoed_hypotheses": vetoed_ids,
            "sqlite_immutability_proof": {
                **immutability_proof,
                "unregistered_evaluation_blocked": unregistered_blocked,
            },
            "hypotheses": [o.to_dict() for o in outcomes],
        }
    finally:
        if owns_registry:
            active_registry.close()
