"""Support/Resistance Flip Retest structural playbook.

Enters when price breaks past a prior 10-bar horizontal level and retests it
from the opposite side on the following bar. Without macro trend and liquidity
filtering, textbook S/R flips frequently slip back inside range and lose out
once spreads and 2x execution costs are applied.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from risklab.playbooks.base import PlaybookSignal, causal_atr, q2
from risklab.psychology_signals import SignalDecision
from risklab.synthetic_market import PublicBarView


class SRFlipPlaybook:
    """Structural playbook trading support/resistance flip retests."""

    archetype = "sr_flip"
    thesis = (
        "Broken resistance often turns into support when demand absorbs retests. "
        "Without trend regime and positioning filters, false range breaks generate "
        "frequent whipsaws that collapse under 2x friction."
    )
    uses_liquidity_context = False

    def __init__(
        self,
        level_window: int = 10,
        retest_tolerance: Decimal = Decimal("0.0055"),
        stop_atr_mult: Decimal = Decimal("1.30"),
        reward_multiple: Decimal = Decimal("1.80"),
        default_hold_bars: int = 5,
        name: str = "sr_flip",
    ) -> None:
        self.name = name
        self.level_window = level_window
        self.retest_tolerance = retest_tolerance
        self.stop_atr_mult = stop_atr_mult
        self.reward_multiple = reward_multiple
        self.default_hold_bars = default_hold_bars

    def evaluate(self, history: Sequence[PublicBarView]) -> PlaybookSignal:
        bar = history[-1]
        min_bars = max(18, self.level_window + 3)
        if len(history) < min_bars:
            return PlaybookSignal(
                self.name, "HOLD", None, None, Decimal("0.0000"), "warmup", bar.index, self.default_hold_bars
            )

        atr = causal_atr(history, window=14)
        prior_zone = history[-(self.level_window + 2) : -2]
        resistance = max(b.high for b in prior_zone)
        support = min(b.low for b in prior_zone)
        breakout_bar = history[-2]

        # Resistance-to-support flip: prior bar closed above resistance, current bar
        # dips to test resistance and holds above it.
        if (
            breakout_bar.close > resistance * Decimal("1.004")
            and bar.low <= resistance * (Decimal("1") + self.retest_tolerance)
            and bar.close >= resistance
        ):
            stop_px = q2(min(resistance - atr * Decimal("0.55"), bar.close - atr * self.stop_atr_mult))
            if stop_px >= bar.close:
                stop_px = q2(bar.close * Decimal("0.975"))
            risk_dist = bar.close - stop_px
            target_px = q2(bar.close + risk_dist * self.reward_multiple)
            return PlaybookSignal(
                playbook_name=self.name,
                action="LONG",
                stop_price=stop_px,
                target_price=target_px,
                confidence=Decimal("0.6300"),
                reason="resistance_to_support_flip_long",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        # Support-to-resistance flip: prior bar closed below support, current bar
        # rallies to test support and closes below it.
        if (
            breakout_bar.close < support * Decimal("0.996")
            and bar.high >= support * (Decimal("1") - self.retest_tolerance)
            and bar.close <= support
        ):
            stop_px = q2(max(support + atr * Decimal("0.55"), bar.close + atr * self.stop_atr_mult))
            if stop_px <= bar.close:
                stop_px = q2(bar.close * Decimal("1.025"))
            risk_dist = stop_px - bar.close
            target_px = q2(bar.close - risk_dist * self.reward_multiple)
            return PlaybookSignal(
                playbook_name=self.name,
                action="SHORT",
                stop_price=stop_px,
                target_price=target_px,
                confidence=Decimal("0.6300"),
                reason="support_to_resistance_flip_short",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        return PlaybookSignal(
            self.name, "HOLD", None, None, Decimal("0.0000"), "no_sr_flip", bar.index, self.default_hold_bars
        )

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        return self.evaluate(history).to_signal_decision()
