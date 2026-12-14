"""Institutional Expansion Candle structural playbook.

Triggers when a large-body expansion candle closes outside a recent 8-bar range
on elevated volume. Without regime confirmation, chasing large candles in choppy
or mean-reverting conditions buys local exhaustion right before snapbacks.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from risklab.playbooks.base import (
    PlaybookSignal,
    candle_body,
    candle_range,
    causal_atr,
    causal_avg_volume,
    is_bearish,
    is_bullish,
    q2,
)
from risklab.psychology_signals import SignalDecision
from risklab.synthetic_market import PublicBarView


class ExpansionCandlePlaybook:
    """Structural playbook chasing wide-body range-expansion breakout candles."""

    archetype = "expansion_candle"
    thesis = (
        "A wide-body candle breaking out of consolidation on heavy volume can mark "
        "institutional flow. Chasing every expansion bar without regime confirmation "
        "often enters late into exhaustion spikes and bleeds on pullbacks."
    )
    uses_liquidity_context = False

    def __init__(
        self,
        range_window: int = 8,
        min_body_atr_mult: Decimal = Decimal("1.35"),
        min_body_to_range: Decimal = Decimal("0.68"),
        min_volume_ratio: Decimal = Decimal("1.35"),
        stop_atr_mult: Decimal = Decimal("1.30"),
        reward_multiple: Decimal = Decimal("1.80"),
        default_hold_bars: int = 5,
        name: str = "expansion_candle",
    ) -> None:
        self.name = name
        self.range_window = range_window
        self.min_body_atr_mult = min_body_atr_mult
        self.min_body_to_range = min_body_to_range
        self.min_volume_ratio = min_volume_ratio
        self.stop_atr_mult = stop_atr_mult
        self.reward_multiple = reward_multiple
        self.default_hold_bars = default_hold_bars

    def evaluate(self, history: Sequence[PublicBarView]) -> PlaybookSignal:
        bar = history[-1]
        min_bars = max(21, self.range_window + 2)
        if len(history) < min_bars:
            return PlaybookSignal(
                self.name, "HOLD", None, None, Decimal("0.0000"), "warmup", bar.index, self.default_hold_bars
            )

        atr = causal_atr(history, window=14)
        avg_vol = causal_avg_volume(history, window=20)
        if avg_vol <= Decimal("0"):
            return PlaybookSignal(
                self.name, "HOLD", None, None, Decimal("0.0000"), "zero_volume", bar.index, self.default_hold_bars
            )

        body = candle_body(bar)
        rng = candle_range(bar)
        if (
            body < atr * self.min_body_atr_mult
            or (body / rng) < self.min_body_to_range
            or (bar.volume / avg_vol) < self.min_volume_ratio
        ):
            return PlaybookSignal(
                self.name, "HOLD", None, None, Decimal("0.0000"), "no_expansion_bar", bar.index, self.default_hold_bars
            )

        prior = history[-(self.range_window + 1) : -1]
        prior_high = max(b.high for b in prior)
        prior_low = min(b.low for b in prior)

        if is_bullish(bar) and bar.close > prior_high:
            stop_px = q2(min(bar.open, bar.close - atr * self.stop_atr_mult))
            if stop_px >= bar.close:
                stop_px = q2(bar.close * Decimal("0.975"))
            risk_dist = bar.close - stop_px
            target_px = q2(bar.close + risk_dist * self.reward_multiple)
            return PlaybookSignal(
                playbook_name=self.name,
                action="LONG",
                stop_price=stop_px,
                target_price=target_px,
                confidence=Decimal("0.6600"),
                reason="bullish_expansion_breakout",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        if is_bearish(bar) and bar.close < prior_low:
            stop_px = q2(max(bar.open, bar.close + atr * self.stop_atr_mult))
            if stop_px <= bar.close:
                stop_px = q2(bar.close * Decimal("1.025"))
            risk_dist = stop_px - bar.close
            target_px = q2(bar.close - risk_dist * self.reward_multiple)
            return PlaybookSignal(
                playbook_name=self.name,
                action="SHORT",
                stop_price=stop_px,
                target_price=target_px,
                confidence=Decimal("0.6600"),
                reason="bearish_expansion_breakdown",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        return PlaybookSignal(
            self.name, "HOLD", None, None, Decimal("0.0000"), "no_expansion_break", bar.index, self.default_hold_bars
        )

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        return self.evaluate(history).to_signal_decision()
