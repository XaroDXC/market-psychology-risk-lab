"""Stop-Hunt Wick Sweep structural playbook (with liquidity-context filtering).

Waits for price to sweep past a 10-bar swing extreme with a dominant rejection
wick, elevated climax volume, and stretched crowd positioning, then closes back
inside the prior range. Requiring both structural sweep geometry and crowd
washout keeps turnover selective enough to survive 2x friction and control tests.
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
    lower_wick,
    q2,
    q4,
    upper_wick,
)
from risklab.psychology_signals import SignalDecision
from risklab.synthetic_market import PublicBarView


class WickSweepPlaybook:
    """Liquidity-context-filtered stop-hunt wick sweep playbook."""

    archetype = "wick_sweep"
    thesis = (
        "Resting retail stops cluster just outside visible swing highs and lows. When "
        "a high-volume tail sweeps those stops while crowd positioning is already washed "
        "out and price snaps back inside the range, forced cover flow creates real edge."
    )
    uses_liquidity_context = True

    def __init__(
        self,
        swing_window: int = 10,
        min_wick_to_body: Decimal = Decimal("2.00"),
        min_wick_to_range: Decimal = Decimal("0.52"),
        min_volume_ratio: Decimal = Decimal("1.65"),
        min_crowd_extreme: Decimal = Decimal("1.40"),
        stop_buffer_atr: Decimal = Decimal("0.45"),
        reward_multiple: Decimal = Decimal("2.20"),
        default_hold_bars: int = 6,
        name: str = "wick_sweep",
    ) -> None:
        self.name = name
        self.swing_window = swing_window
        self.min_wick_to_body = min_wick_to_body
        self.min_wick_to_range = min_wick_to_range
        self.min_volume_ratio = min_volume_ratio
        self.min_crowd_extreme = min_crowd_extreme
        self.stop_buffer_atr = stop_buffer_atr
        self.reward_multiple = reward_multiple
        self.default_hold_bars = default_hold_bars

    def evaluate(self, history: Sequence[PublicBarView]) -> PlaybookSignal:
        bar = history[-1]
        min_bars = max(21, self.swing_window + 2)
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

        vol_ratio = bar.volume / avg_vol
        if vol_ratio < self.min_volume_ratio:
            return PlaybookSignal(
                self.name, "HOLD", None, None, Decimal("0.0000"), "insufficient_sweep_volume", bar.index, self.default_hold_bars
            )

        prior_swing = history[-(self.swing_window + 1) : -1]
        prior_low = min(b.low for b in prior_swing)
        prior_high = max(b.high for b in prior_swing)

        body = max(Decimal("0.01"), candle_body(bar))
        rng = candle_range(bar)
        lw = lower_wick(bar)
        uw = upper_wick(bar)

        # Bullish stop-hunt sweep: pierces below prior 10-bar low, rejects with long lower wick,
        # closes back above prior low while crowd is heavily fearful.
        if (
            bar.low < prior_low
            and bar.close > prior_low
            and bar.crowd_positioning <= -self.min_crowd_extreme
            and lw >= body * self.min_wick_to_body
            and (lw / rng) >= self.min_wick_to_range
        ):
            stop_px = q2(bar.low - atr * self.stop_buffer_atr)
            if stop_px >= bar.close:
                stop_px = q2(bar.close * Decimal("0.970"))
            risk_dist = bar.close - stop_px
            target_px = q2(bar.close + risk_dist * self.reward_multiple)
            conf = min(Decimal("0.9400"), q4(Decimal("0.55") + abs(bar.crowd_positioning) * Decimal("0.15")))
            return PlaybookSignal(
                playbook_name=self.name,
                action="LONG",
                stop_price=stop_px,
                target_price=target_px,
                confidence=conf,
                reason="bullish_stop_hunt_wick_sweep",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        # Bearish stop-hunt sweep: pierces above prior 10-bar high, rejects with long upper wick,
        # closes back below prior high while crowd is heavily euphoric.
        if (
            bar.high > prior_high
            and bar.close < prior_high
            and bar.crowd_positioning >= self.min_crowd_extreme
            and uw >= body * self.min_wick_to_body
            and (uw / rng) >= self.min_wick_to_range
        ):
            stop_px = q2(bar.high + atr * self.stop_buffer_atr)
            if stop_px <= bar.close:
                stop_px = q2(bar.close * Decimal("1.030"))
            risk_dist = stop_px - bar.close
            target_px = q2(bar.close - risk_dist * self.reward_multiple)
            conf = min(Decimal("0.9400"), q4(Decimal("0.55") + abs(bar.crowd_positioning) * Decimal("0.15")))
            return PlaybookSignal(
                playbook_name=self.name,
                action="SHORT",
                stop_price=stop_px,
                target_price=target_px,
                confidence=conf,
                reason="bearish_stop_hunt_wick_sweep",
                bar_index=bar.index,
                hold_bars=self.default_hold_bars,
            )

        return PlaybookSignal(
            self.name, "HOLD", None, None, Decimal("0.0000"), "no_wick_sweep", bar.index, self.default_hold_bars
        )

    def decide(self, history: Sequence[PublicBarView]) -> SignalDecision:
        return self.evaluate(history).to_signal_decision()
