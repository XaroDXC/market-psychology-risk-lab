"""Shared types, causal structure helpers, and synthetic liquidity tape for structural playbooks.

All market bars generated here are 100% synthetic (``synthetic: True``) and exist
to demonstrate why textbook structural patterns bleed under double friction unless
paired with real liquidity-context and regime filtering.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import random
from typing import Any, Literal, Protocol, Sequence

from risklab.psychology_signals import Action, SignalDecision
from risklab.synthetic_market import MarketBar, PublicBarView

CENT = Decimal("0.01")
FOUR_DP = Decimal("0.0001")
ZERO = Decimal("0")


def q2(val: Decimal | float) -> Decimal:
    return Decimal(str(val)).quantize(CENT, rounding=ROUND_HALF_UP)


def q4(val: Decimal | float) -> Decimal:
    return Decimal(str(val)).quantize(FOUR_DP, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class PlaybookSignal:
    """Causal signal emitted by a structural liquidity-psychology playbook."""

    playbook_name: str
    action: Action
    stop_price: Decimal | None
    target_price: Decimal | None
    confidence: Decimal
    reason: str
    bar_index: int
    hold_bars: int = 6
    synthetic: bool = True

    def to_signal_decision(self) -> SignalDecision:
        return SignalDecision(
            action=self.action,
            stop_price=self.stop_price,
            confidence=self.confidence,
            reason=self.reason,
            bar_index=self.bar_index,
            synthetic=self.synthetic,
        )


class LiquidityPlaybook(Protocol):
    """Protocol implemented by every liquidity-psychology playbook."""

    name: str
    archetype: str
    thesis: str
    uses_liquidity_context: bool
    default_hold_bars: int

    def evaluate(self, history: Sequence[PublicBarView]) -> PlaybookSignal:
        """Return a strictly causal structural signal using only history[:t+1]."""
        ...

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        """Adapter to the core SignalSource protocol for append-only causality proofs."""
        ...


def causal_atr(history: Sequence[PublicBarView], window: int = 14) -> Decimal:
    """Average True Range over the causal suffix history[-window:]."""
    if not history:
        raise ValueError("history must be non-empty")
    recent = history[-window:]
    trs: list[Decimal] = []
    for i, bar in enumerate(recent):
        if i == 0:
            tr = bar.high - bar.low
        else:
            prev_close = recent[i - 1].close
            tr = max(
                bar.high - bar.low,
                abs(bar.high - prev_close),
                abs(bar.low - prev_close),
            )
        trs.append(tr)
    avg_tr = sum(trs, ZERO) / Decimal(len(trs))
    min_tr = history[-1].close * Decimal("0.0060")
    return q2(max(avg_tr, min_tr))


def causal_avg_volume(history: Sequence[PublicBarView], window: int = 20) -> Decimal:
    """Rolling average volume over prior bars, excluding the current bar when possible."""
    if len(history) <= 1:
        return history[-1].volume
    prior = history[-(window + 1) : -1]
    return sum((b.volume for b in prior), ZERO) / Decimal(len(prior))


def causal_sma_close(history: Sequence[PublicBarView], window: int) -> Decimal:
    sample = history[-window:]
    return sum((b.close for b in sample), ZERO) / Decimal(len(sample))


def candle_body(bar: PublicBarView) -> Decimal:
    return abs(bar.close - bar.open)


def candle_range(bar: PublicBarView) -> Decimal:
    return max(Decimal("0.01"), bar.high - bar.low)


def lower_wick(bar: PublicBarView) -> Decimal:
    return min(bar.open, bar.close) - bar.low


def upper_wick(bar: PublicBarView) -> Decimal:
    return bar.high - max(bar.open, bar.close)


def is_bullish(bar: PublicBarView) -> bool:
    return bar.close > bar.open


def is_bearish(bar: PublicBarView) -> bool:
    return bar.close < bar.open


def _session_timestamps(count: int) -> list[str]:
    """Generate deterministic 4-hour UTC synthetic session timestamps."""
    current = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    stamps: list[str] = []
    for _ in range(count):
        stamps.append(current.strftime("%Y-%m-%dT%H:%M:%SZ"))
        current += timedelta(hours=4)
    return stamps


def generate_liquidity_tape(
    seed: int = 20261214,
    total_bars: int = 720,
    initial_price: Decimal = Decimal("100.00"),
) -> list[MarketBar]:
    """Generate a deterministic synthetic tape with realistic microstructure traps.

    The tape contains noisy consolidation chop, frequent failed breakouts, weak
    order-block retests, late-swing expansion bars, and S/R flip fakeouts alongside
    true high-volume stop-hunt wick sweeps at stretched crowd positioning.
    """
    if total_bars < 120:
        raise ValueError(f"total_bars must be >= 120, got {total_bars}")

    rng = random.Random(seed)
    timestamps = _session_timestamps(total_bars)

    # Plan non-overlapping microstructure events strictly forward in time.
    # Realistic market mix: every textbook setup wins sometimes and fails sometimes,
    # while high-volume stop-hunt wick sweeps at stretched crowd positioning hold
    # positive expectancy even after realistic stop-outs and 2x friction.
    event_plan: dict[int, tuple[str, int]] = {}
    cursor = 24
    cycle_kinds = (
        "wick_sweep_long_win",
        "ob_retest_win_long",
        "breaker_continuation_trap_up",
        "expansion_fade_long",
        "sr_flip_whipsaw_long",
        "wick_sweep_short_win",
        "ob_retest_fail_long",
        "expansion_follow_long",
        "sr_flip_win_long",
        "wick_sweep_long_fail",
        "ob_retest_fail_short",
        "breaker_fakeout_win_short",
        "expansion_fade_short",
        "sr_flip_whipsaw_short",
        "wick_sweep_short_win",
        "ob_retest_win_short",
        "breaker_continuation_trap_down",
        "wick_sweep_long_win",
        "expansion_follow_short",
        "sr_flip_whipsaw_long",
        "wick_sweep_short_win",
        "breaker_fakeout_win_long",
        "wick_sweep_short_fail",
        "ob_retest_fail_long",
        "sr_flip_win_short",
        "sr_flip_whipsaw_short",
        "expansion_fade_long",
    )
    cycle_idx = 0
    while cursor < total_bars - 14:
        kind = cycle_kinds[cycle_idx % len(cycle_kinds)]
        if kind.startswith("wick_sweep"):
            length = 9
        elif kind.startswith("ob_retest"):
            length = 8
        elif kind.startswith("breaker_"):
            length = 8
        elif kind.startswith("expansion_"):
            length = 7
        else:
            length = 8
        event_plan[cursor] = (kind, length)
        cursor += length + rng.randint(1, 3)
        cycle_idx += 1

    bars: list[MarketBar] = []
    prev_close = float(initial_price)
    crowd = 0.0

    active_kind: str | None = None
    active_start = 0
    active_len = 0
    anchor_level = prev_close

    for idx in range(total_bars):
        if idx in event_plan:
            active_kind, active_len = event_plan[idx]
            active_start = idx
            if len(bars) >= 10:
                if active_kind.endswith(("_long", "_up", "_long_win", "_long_fail")):
                    anchor_level = min(float(b.low) for b in bars[-10:])
                else:
                    anchor_level = max(float(b.high) for b in bars[-10:])
            else:
                anchor_level = prev_close

        offset = idx - active_start if active_kind is not None else -1
        if active_kind is not None and offset >= active_len:
            active_kind = None
            offset = -1

        open_px = prev_close * (1.0 + rng.gauss(0.0, 0.0010))
        close_px = open_px
        high_px = open_px
        low_px = open_px
        vol_base = 1100.0 + rng.uniform(0.0, 220.0)
        regime_label = "chop_noise"

        if active_kind in ("wick_sweep_long_win", "wick_sweep_long_fail"):
            regime_label = "crowd_panic_reversion"
            wins = active_kind.endswith("_win")
            if offset < 2:
                ret = -0.0050 + rng.gauss(0.0, 0.0020)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0022, 0.0008)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0022, 0.0008)))
                crowd = max(-2.35, min(-1.15, -1.35 - 0.35 * offset + rng.gauss(0.0, 0.06)))
                vol_base = 1320.0 + 170.0 * offset
            elif offset == 2:
                recent_low = min(float(b.low) for b in bars[-10:])
                sweep_low = min(recent_low, open_px) * (1.0 - rng.uniform(0.016, 0.022))
                close_px = open_px * (1.0 + rng.uniform(0.0022, 0.0048))
                high_px = close_px * (1.0 + rng.uniform(0.0008, 0.0022))
                low_px = sweep_low
                crowd = max(-2.55, -1.85 + rng.gauss(0.0, 0.10))
                vol_base = 2780.0 + rng.uniform(150.0, 480.0)
            else:
                step = offset - 2
                if wins:
                    drift = 0.0094 if step <= 4 else 0.0032
                else:
                    # Honest failed sweep: continuation flush triggers stop-loss.
                    drift = -0.0095 if step <= 3 else -0.0025
                ret = drift + rng.gauss(0.0, 0.0026)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0025, 0.0009)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0024, 0.0009)))
                crowd = min(0.25, crowd + 0.25) if wins else max(-2.60, crowd - 0.12)
                vol_base = 1600.0 - 65.0 * step + rng.uniform(0.0, 140.0)

        elif active_kind in ("wick_sweep_short_win", "wick_sweep_short_fail"):
            regime_label = "retail_euphoria_fade"
            wins = active_kind.endswith("_win")
            if offset < 2:
                ret = 0.0050 + rng.gauss(0.0, 0.0020)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0022, 0.0008)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0022, 0.0008)))
                crowd = min(2.35, max(1.15, 1.35 + 0.35 * offset + rng.gauss(0.0, 0.06)))
                vol_base = 1320.0 + 170.0 * offset
            elif offset == 2:
                recent_high = max(float(b.high) for b in bars[-10:])
                sweep_high = max(recent_high, open_px) * (1.0 + rng.uniform(0.016, 0.022))
                close_px = open_px * (1.0 - rng.uniform(0.0022, 0.0048))
                low_px = close_px * (1.0 - rng.uniform(0.0008, 0.0022))
                high_px = sweep_high
                crowd = min(2.55, 1.85 + rng.gauss(0.0, 0.10))
                vol_base = 2780.0 + rng.uniform(150.0, 480.0)
            else:
                step = offset - 2
                if wins:
                    drift = -0.0094 if step <= 4 else -0.0032
                else:
                    drift = 0.0095 if step <= 3 else 0.0025
                ret = drift + rng.gauss(0.0, 0.0026)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0024, 0.0009)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0025, 0.0009)))
                crowd = max(-0.25, crowd - 0.25) if wins else min(2.60, crowd + 0.12)
                vol_base = 1600.0 - 65.0 * step + rng.uniform(0.0, 140.0)

        elif active_kind in ("ob_retest_win_long", "ob_retest_fail_long"):
            wins = active_kind.startswith("ob_retest_win")
            if offset == 0:
                close_px = open_px * (1.0 - rng.uniform(0.007, 0.010))
                high_px = open_px * 1.003
                low_px = close_px * 0.997
                crowd = 0.20 + rng.gauss(0.0, 0.12)
                vol_base = 1220.0
            elif offset == 1:
                close_px = open_px * (1.0 + rng.uniform(0.018, 0.023))
                high_px = close_px * 1.003
                low_px = open_px * 0.998
                crowd = 0.68 + rng.gauss(0.0, 0.12)
                vol_base = 1720.0
            elif offset == 2:
                close_px = open_px * (1.0 - rng.uniform(0.013, 0.016))
                low_px = close_px * 0.996
                high_px = open_px * 1.002
                crowd = 0.30 + rng.gauss(0.0, 0.12)
                vol_base = 1150.0
            else:
                drift = 0.0028 if wins else -0.0056
                ret = drift + rng.gauss(0.0, 0.0034)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0028, 0.0010)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0032, 0.0010)))
                crowd = max(-0.90, min(0.90, crowd + (0.10 if wins else -0.16)))
                vol_base = 1160.0 + rng.uniform(0.0, 180.0)

        elif active_kind in ("ob_retest_win_short", "ob_retest_fail_short"):
            wins = active_kind.startswith("ob_retest_win")
            if offset == 0:
                close_px = open_px * (1.0 + rng.uniform(0.007, 0.010))
                high_px = close_px * 1.003
                low_px = open_px * 0.997
                crowd = -0.20 + rng.gauss(0.0, 0.12)
                vol_base = 1220.0
            elif offset == 1:
                close_px = open_px * (1.0 - rng.uniform(0.018, 0.023))
                low_px = close_px * 0.997
                high_px = open_px * 1.002
                crowd = -0.68 + rng.gauss(0.0, 0.12)
                vol_base = 1720.0
            elif offset == 2:
                close_px = open_px * (1.0 + rng.uniform(0.013, 0.016))
                high_px = close_px * 1.004
                low_px = open_px * 0.998
                crowd = -0.30 + rng.gauss(0.0, 0.12)
                vol_base = 1150.0
            else:
                drift = -0.0028 if wins else 0.0056
                ret = drift + rng.gauss(0.0, 0.0034)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0032, 0.0010)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0028, 0.0010)))
                crowd = max(-0.90, min(0.90, crowd + (-0.10 if wins else 0.16)))
                vol_base = 1160.0 + rng.uniform(0.0, 180.0)

        elif active_kind in ("breaker_continuation_trap_up", "breaker_fakeout_win_short"):
            # Breaks swing high, closes back inside on bar 1 (triggers BreakerTrap short),
            # then either resumes breakout higher (trapping naive breaker shorts) or fades.
            is_win = active_kind == "breaker_fakeout_win_short"
            regime_label = "chop_noise" if is_win else "structural_breakout_trend"
            if offset == 0:
                recent_high = max(float(b.high) for b in bars[-10:])
                anchor_level = recent_high
                close_px = anchor_level * 1.009
                high_px = close_px * 1.004
                low_px = min(open_px, anchor_level * 0.999)
                crowd = 0.78 + rng.gauss(0.0, 0.10)
                vol_base = 1520.0
            elif offset == 1:
                close_px = anchor_level * 0.991
                high_px = max(open_px, anchor_level * 1.002)
                low_px = close_px * 0.996
                crowd = 0.45 + rng.gauss(0.0, 0.10)
                vol_base = 1280.0
            else:
                drift = -0.0042 if is_win else 0.0068
                ret = drift + rng.gauss(0.0, 0.0028)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0028, 0.0010)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0022, 0.0008)))
                crowd = max(-0.80, crowd - 0.12) if is_win else min(1.25, crowd + 0.14)
                vol_base = 1520.0 + rng.uniform(0.0, 180.0)

        elif active_kind in ("breaker_continuation_trap_down", "breaker_fakeout_win_long"):
            is_win = active_kind == "breaker_fakeout_win_long"
            regime_label = "chop_noise" if is_win else "structural_breakout_trend"
            if offset == 0:
                recent_low = min(float(b.low) for b in bars[-10:])
                anchor_level = recent_low
                close_px = anchor_level * 0.991
                low_px = close_px * 0.996
                high_px = max(open_px, anchor_level * 1.001)
                crowd = -0.78 + rng.gauss(0.0, 0.10)
                vol_base = 1520.0
            elif offset == 1:
                close_px = anchor_level * 1.009
                low_px = min(open_px, anchor_level * 0.998)
                high_px = close_px * 1.004
                crowd = -0.45 + rng.gauss(0.0, 0.10)
                vol_base = 1280.0
            else:
                drift = 0.0042 if is_win else -0.0068
                ret = drift + rng.gauss(0.0, 0.0028)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0022, 0.0008)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0028, 0.0010)))
                crowd = min(0.80, crowd + 0.12) if is_win else max(-1.25, crowd - 0.14)
                vol_base = 1520.0 + rng.uniform(0.0, 180.0)

        elif active_kind in ("expansion_fade_long", "expansion_follow_long"):
            follows = active_kind.startswith("expansion_follow")
            if offset == 0:
                recent_high = max(float(b.high) for b in bars[-8:])
                close_px = max(recent_high * 1.008, open_px * 1.021)
                high_px = close_px * 1.003
                low_px = open_px * 0.998
                crowd = 0.98 + rng.gauss(0.0, 0.12)
                vol_base = 2120.0 + rng.uniform(0.0, 240.0)
            else:
                drift = 0.0048 if follows else -0.0048
                ret = drift + rng.gauss(0.0, 0.0032)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0025, 0.0010)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0030, 0.0010)))
                crowd = max(-0.60, min(1.20, crowd + (0.06 if follows else -0.20)))
                vol_base = 1240.0 + rng.uniform(0.0, 150.0)

        elif active_kind in ("expansion_fade_short", "expansion_follow_short"):
            follows = active_kind.startswith("expansion_follow")
            if offset == 0:
                recent_low = min(float(b.low) for b in bars[-8:])
                close_px = min(recent_low * 0.992, open_px * 0.979)
                low_px = close_px * 0.997
                high_px = open_px * 1.002
                crowd = -0.98 + rng.gauss(0.0, 0.12)
                vol_base = 2120.0 + rng.uniform(0.0, 240.0)
            else:
                drift = -0.0048 if follows else 0.0048
                ret = drift + rng.gauss(0.0, 0.0032)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0030, 0.0010)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0025, 0.0010)))
                crowd = max(-1.20, min(0.60, crowd + (-0.06 if follows else 0.20)))
                vol_base = 1240.0 + rng.uniform(0.0, 150.0)

        elif active_kind in ("sr_flip_whipsaw_long", "sr_flip_win_long"):
            wins = active_kind.startswith("sr_flip_win")
            if offset == 0:
                recent_high = max(float(b.high) for b in bars[-10:])
                anchor_level = recent_high
                close_px = anchor_level * 1.012
                high_px = close_px * 1.004
                low_px = min(open_px, anchor_level * 0.999)
                crowd = 0.80 + rng.gauss(0.0, 0.10)
                vol_base = 1480.0
            elif offset == 1:
                low_px = anchor_level * 0.9985
                close_px = anchor_level * 1.0035
                high_px = max(open_px, close_px) * 1.003
                crowd = 0.50 + rng.gauss(0.0, 0.10)
                vol_base = 1210.0
            else:
                drift = 0.0030 if wins else -0.0062
                ret = drift + rng.gauss(0.0, 0.0032)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0028, 0.0010)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0032, 0.0010)))
                crowd = max(-0.90, min(0.95, 0.65 * crowd + (0.08 if wins else -0.14)))
                vol_base = 1190.0 + rng.uniform(0.0, 180.0)

        elif active_kind in ("sr_flip_whipsaw_short", "sr_flip_win_short"):
            wins = active_kind.startswith("sr_flip_win")
            if offset == 0:
                recent_low = min(float(b.low) for b in bars[-10:])
                anchor_level = recent_low
                close_px = anchor_level * 0.988
                low_px = close_px * 0.996
                high_px = max(open_px, anchor_level * 1.001)
                crowd = -0.80 + rng.gauss(0.0, 0.10)
                vol_base = 1480.0
            elif offset == 1:
                high_px = anchor_level * 1.0015
                close_px = anchor_level * 0.9965
                low_px = min(open_px, close_px) * 0.997
                crowd = -0.50 + rng.gauss(0.0, 0.10)
                vol_base = 1210.0
            else:
                drift = -0.0030 if wins else 0.0062
                ret = drift + rng.gauss(0.0, 0.0032)
                close_px = prev_close * (1.0 + ret)
                high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0032, 0.0010)))
                low_px = min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0028, 0.0010)))
                crowd = max(-0.95, min(0.90, 0.65 * crowd + (-0.08 if wins else 0.14)))
                vol_base = 1190.0 + rng.uniform(0.0, 180.0)

        else:
            reversion = (float(initial_price) - prev_close) / float(initial_price) * 0.03
            ret = reversion + rng.gauss(0.0, 0.0062)
            close_px = max(20.0, prev_close * (1.0 + ret))
            high_px = max(open_px, close_px) * (1.0 + abs(rng.gauss(0.0028, 0.0012)))
            low_px = max(10.0, min(open_px, close_px) * (1.0 - abs(rng.gauss(0.0028, 0.0012))))
            crowd = max(-1.10, min(1.10, 0.60 * crowd + ret * 32.0 + rng.gauss(0.0, 0.16)))
            vol_base = 1080.0 + abs(ret) * 26000.0 + rng.uniform(0.0, 180.0)

        o_dec = q2(max(10.0, open_px))
        c_dec = q2(max(10.0, close_px))
        h_dec = max(o_dec, c_dec, q2(max(10.0, high_px)))
        l_dec = min(o_dec, c_dec, q2(max(5.0, low_px)))
        if l_dec <= ZERO:
            l_dec = Decimal("0.01")

        crowd_dec = q4(max(-2.75, min(2.75, crowd)))
        sentiment = max(-1.0, min(1.0, float(crowd_dec) / 2.5 + rng.gauss(0.0, 0.04)))

        bars.append(
            MarketBar(
                index=idx,
                ts=timestamps[idx],
                open=o_dec,
                high=h_dec,
                low=l_dec,
                close=c_dec,
                volume=q2(max(100.0, vol_base)),
                crowd_positioning=crowd_dec,
                sentiment_score=q4(sentiment),
                regime=regime_label,
                headline_ts=None,
                headline_text=None,
                news_lag_bars=0,
                move_origin_index=None,
                move_origin_ts=None,
                synthetic=True,
            )
        )
        prev_close = float(c_dec)

    return bars
