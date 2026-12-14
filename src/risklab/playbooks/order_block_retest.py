"""Order Block Retest structural playbook.

Looks for an impulsive displacement candle leaving a prior opposite-color candle
(the liquidity origin zone) and enters when price pulls back into that origin
zone. Without higher-timeframe regime and crowd-washout filtering, raw order
block retests get stopped out repeatedly in choppy ranges.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from risklab.playbooks.base import (
    PlaybookSignal,
    candle_body,
    causal_atr,
    is_bearish,
    is_bullish,
    q2,
)
from risklab.psychology_signals import SignalDecision
from risklab.synthetic_market import PublicBarView


class OrderBlockRetestPlaybook:
    """Structural playbook trading retests of opposite-color displacement origin blocks."""

    archetype = "order_block_retest"
    thesis = (
        "An impulsive candle leaves unexecuted resting orders at the last opposite-color "
        "candle. Entering raw retests without a liquidity-sweep filter exposes the setup "
        "to range chop and double-friction bleed."
    )
    uses_liquidity_context = False

    def __init__(
        self,
        displacement_atr_mult: Decimal = Decimal("1.15"),
        stop_atr_mult: Decimal = Decimal("1.35"),
        reward_multiple: Decimal = Decimal("1.80"),
        default_hold_bars: int = 5,
        name: str = "order_block_retest",
    ) -> None:
        self.name = name
        self.displacement_atr_mult = displacement_atr_mult
        self.stop_atr_mult = stop_atr_mult
        self.reward_multiple = reward_multiple
        self.default_hold_bars = default_hold_bars

    def evaluate(self, history: Sequence[PublicBarView]) -> PlaybookSignal:
        bar = history[-1]
        if len(history) < 18:
            return PlaybookSignal(
                self.name, "HOLD", None, None, Decimal("0.0000"), "warmup", bar.index, self.default_hold_bars
            )

        atr = causal_atr(history, window=14)
        origin = history[-3]
        impulse = history[-2]

        # Bullish OB: bearish origin candle, strong bullish displacement, current bar retests origin range.
        if (
            is_bearish(origin)
            and is_bullish(impulse)
            and candle_body(impulse) >= atr * self.displacement_atr_mult
            and bar.low <= origin.high * Decimal("1.004")
            and bar.close >= origin.low
        ):
            stop_px = q2(min(origin.low - atr * Decimal("0.45"), bar.close - atr * self.stop_atr_mult))
            if stop_px >= bar.close:
                stop_px = q2(bar.close * Decimal("0.975"))
            risk_dist = bar.close - stop_px
            target_px = q2(bar.close + risk_dist * self.reward_multiple)
            return PlaybookSignal(
                playbook_name=self.name,
                action="LONG",
                stop_price=stop_px,
                target_price=target_px,
                confidence=Decimal("0.6200"),
                reason="bullish_order_block_retest",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        # Bearish OB: bullish origin candle, strong bearish displacement, current bar retests origin range.
        if (
            is_bullish(origin)
            and is_bearish(impulse)
            and candle_body(impulse) >= atr * self.displacement_atr_mult
            and bar.high >= origin.low * Decimal("0.996")
            and bar.close <= origin.high
        ):
            stop_px = q2(max(origin.high + atr * Decimal("0.45"), bar.close + atr * self.stop_atr_mult))
            if stop_px <= bar.close:
                stop_px = q2(bar.close * Decimal("1.025"))
            risk_dist = stop_px - bar.close
            target_px = q2(bar.close - risk_dist * self.reward_multiple)
            return PlaybookSignal(
                playbook_name=self.name,
                action="SHORT",
                stop_price=stop_px,
                target_price=target_px,
                confidence=Decimal("0.6200"),
                reason="bearish_order_block_retest",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        return PlaybookSignal(
            self.name, "HOLD", None, None, Decimal("0.0000"), "no_ob_retest", bar.index, self.default_hold_bars
        )

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        return self.evaluate(history).to_signal_decision()
