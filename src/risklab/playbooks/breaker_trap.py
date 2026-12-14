"""Breaker Trap (failed breakout liquidity trap) structural playbook.

Detects when price breaks past a recent multi-bar swing extreme and then snaps
back inside the prior range within two bars. Without crowd-exhaustion and volume
confirmation, raw breaker fades trigger constantly inside normal range noise and
lose edge once realistic double friction is applied.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from risklab.playbooks.base import PlaybookSignal, causal_atr, q2
from risklab.psychology_signals import SignalDecision
from risklab.synthetic_market import PublicBarView


class BreakerTrapPlaybook:
    """Structural playbook fading failed breakouts that snap back inside prior swing bounds."""

    archetype = "breaker_trap"
    thesis = (
        "Breakout buyers or sellers get trapped when price breaks a swing level and snaps "
        "back inside the range. Trading every failed poke without volume and positioning "
        "context creates high turnover that bleeds under double friction."
    )
    uses_liquidity_context = False

    def __init__(
        self,
        swing_window: int = 10,
        stop_atr_mult: Decimal = Decimal("1.40"),
        reward_multiple: Decimal = Decimal("1.75"),
        default_hold_bars: int = 5,
        name: str = "breaker_trap",
    ) -> None:
        self.name = name
        self.swing_window = swing_window
        self.stop_atr_mult = stop_atr_mult
        self.reward_multiple = reward_multiple
        self.default_hold_bars = default_hold_bars

    def evaluate(self, history: Sequence[PublicBarView]) -> PlaybookSignal:
        bar = history[-1]
        min_bars = max(18, self.swing_window + 4)
        if len(history) < min_bars:
            return PlaybookSignal(
                self.name, "HOLD", None, None, Decimal("0.0000"), "warmup", bar.index, self.default_hold_bars
            )

        atr = causal_atr(history, window=14)
        prior_range = history[-(self.swing_window + 3) : -3]
        swing_high = max(b.high for b in prior_range)
        swing_low = min(b.low for b in prior_range)
        recent_two = history[-3:-1]

        # Bearish breaker trap: one of the last two bars closed above swing_high,
        # and the current bar closes cleanly back below swing_high.
        broke_up = any(b.close > swing_high for b in recent_two)
        if broke_up and bar.close < swing_high * Decimal("0.998"):
            trap_high = max(b.high for b in history[-3:])
            stop_px = q2(max(trap_high + atr * Decimal("0.35"), bar.close + atr * self.stop_atr_mult))
            if stop_px <= bar.close:
                stop_px = q2(bar.close * Decimal("1.025"))
            risk_dist = stop_px - bar.close
            target_px = q2(bar.close - risk_dist * self.reward_multiple)
            return PlaybookSignal(
                playbook_name=self.name,
                action="SHORT",
                stop_price=stop_px,
                target_price=target_px,
                confidence=Decimal("0.6400"),
                reason="failed_upside_breakout_breaker_short",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        # Bullish breaker trap: one of the last two bars closed below swing_low,
        # and the current bar closes cleanly back above swing_low.
        broke_down = any(b.close < swing_low for b in recent_two)
        if broke_down and bar.close > swing_low * Decimal("1.002"):
            trap_low = min(b.low for b in history[-3:])
            stop_px = q2(min(trap_low - atr * Decimal("0.35"), bar.close - atr * self.stop_atr_mult))
            if stop_px >= bar.close:
                stop_px = q2(bar.close * Decimal("0.975"))
            risk_dist = bar.close - stop_px
            target_px = q2(bar.close + risk_dist * self.reward_multiple)
            return PlaybookSignal(
                playbook_name=self.name,
                action="LONG",
                stop_price=stop_px,
                target_price=target_px,
                confidence=Decimal("0.6400"),
                reason="failed_downside_breakout_breaker_long",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        return PlaybookSignal(
            self.name, "HOLD", None, None, Decimal("0.0000"), "no_breaker_trap", bar.index, self.default_hold_bars
        )

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        return self.evaluate(history).to_signal_decision()
