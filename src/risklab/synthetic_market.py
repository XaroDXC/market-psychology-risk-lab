"""Deterministic seeded multi-regime synthetic market generator.

All bars are 100% synthetic and tagged with ``synthetic: True``. Ground-truth
regime labels exist strictly for offline evaluation and episode attribution;
trading policies receive ``PublicBarView`` objects that hide regime labels
and future move metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import random
from typing import Any

REGIMES: tuple[str, ...] = (
    "crowd_panic_reversion",
    "retail_euphoria_fade",
    "structural_breakout_trend",
    "chop_noise",
)

CENT = Decimal("0.01")
FOUR_DP = Decimal("0.0001")


def _q2(value: float | Decimal) -> Decimal:
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)


def _q4(value: float | Decimal) -> Decimal:
    return Decimal(str(value)).quantize(FOUR_DP, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class PublicBarView:
    """Causal market snapshot exposed to signal policies (no ground-truth regime)."""

    index: int
    ts: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    crowd_positioning: Decimal
    sentiment_score: Decimal
    headline_ts: str | None
    headline_text: str | None
    synthetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "ts": self.ts,
            "open": str(self.open),
            "high": str(self.high),
            "low": str(self.low),
            "close": str(self.close),
            "volume": str(self.volume),
            "crowd_positioning": str(self.crowd_positioning),
            "sentiment_score": str(self.sentiment_score),
            "headline_ts": self.headline_ts,
            "headline_text": self.headline_text,
            "synthetic": self.synthetic,
        }


@dataclass(frozen=True)
class MarketBar:
    """Full synthetic bar including ground-truth regime and news-lag attribution."""

    index: int
    ts: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    crowd_positioning: Decimal
    sentiment_score: Decimal
    regime: str
    headline_ts: str | None
    headline_text: str | None
    news_lag_bars: int
    move_origin_index: int | None
    move_origin_ts: str | None
    synthetic: bool = True

    def to_public(self) -> PublicBarView:
        return PublicBarView(
            index=self.index,
            ts=self.ts,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
            crowd_positioning=self.crowd_positioning,
            sentiment_score=self.sentiment_score,
            headline_ts=self.headline_ts,
            headline_text=self.headline_text,
            synthetic=self.synthetic,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "ts": self.ts,
            "open": str(self.open),
            "high": str(self.high),
            "low": str(self.low),
            "close": str(self.close),
            "volume": str(self.volume),
            "crowd_positioning": str(self.crowd_positioning),
            "sentiment_score": str(self.sentiment_score),
            "regime": self.regime,
            "headline_ts": self.headline_ts,
            "headline_text": self.headline_text,
            "news_lag_bars": self.news_lag_bars,
            "move_origin_index": self.move_origin_index,
            "move_origin_ts": self.move_origin_ts,
            "synthetic": self.synthetic,
        }


@dataclass(frozen=True)
class RegimeSegment:
    start: int
    end: int
    regime: str
    headline_lag_bars: int
    headline_text: str | None = None


def default_regime_schedule(total_bars: int = 1008) -> tuple[RegimeSegment, ...]:
    """Four-year synthetic regime schedule (1,008 trading days).

    In-Sample (0..503): fast crowd panic reversions and retail euphoria fades
    plus mean-reverting chop, where contrarians thrive and slow trend followers
    get whipsawed.
    Walk-Forward (504..755): mixed chop noise, panic reversion, and a moderate
    structural breakout that begins stressing contrarian positioning.
    Locked OOS (756..1007): major sustained structural trend breakout that
    steamrolls contrarian crowding fades, followed by panic reversion and chop.
    """
    if total_bars != 1008:
        raise ValueError(f"Default schedule requires total_bars=1008, got {total_bars}")
    return (
        # Year 1-2: In-Sample (0..503)
        RegimeSegment(0, 44, "chop_noise", 0),
        RegimeSegment(
            45,
            84,
            "crowd_panic_reversion",
            3,
            "Synthetic wire: panic narrative spikes days after capitulation low already printed",
        ),
        RegimeSegment(85, 119, "chop_noise", 0),
        RegimeSegment(
            120,
            159,
            "retail_euphoria_fade",
            3,
            "Synthetic wire: mainstream feature celebrates rally after exhaustion peak passed",
        ),
        RegimeSegment(
            160,
            199,
            "crowd_panic_reversion",
            4,
            "Synthetic wire: forced-liquidation story publishes four bars after sellers exhausted",
        ),
        RegimeSegment(200, 234, "chop_noise", 0),
        RegimeSegment(
            235,
            274,
            "retail_euphoria_fade",
            2,
            "Synthetic wire: late-cycle optimism headline trails crowding peak by two sessions",
        ),
        RegimeSegment(
            275,
            314,
            "crowd_panic_reversion",
            3,
            "Synthetic wire: capitulation postmortem arrives after mean reversion already started",
        ),
        RegimeSegment(315, 349, "chop_noise", 0),
        RegimeSegment(
            350,
            389,
            "retail_euphoria_fade",
            3,
            "Synthetic wire: retail inflow report lands three sessions after momentum rolled over",
        ),
        RegimeSegment(
            390,
            429,
            "crowd_panic_reversion",
            3,
            "Synthetic wire: fear index headline prints three bars past the panic low",
        ),
        RegimeSegment(
            430,
            469,
            "retail_euphoria_fade",
            2,
            "Synthetic wire: euphoria profile publishes after crowded longs already unwound",
        ),
        RegimeSegment(470, 503, "chop_noise", 0),
        # Year 3: Walk-Forward (504..755)
        RegimeSegment(504, 555, "chop_noise", 0),
        RegimeSegment(
            556,
            601,
            "crowd_panic_reversion",
            3,
            "Synthetic wire: panic headline circulates three bars after positioning washed out",
        ),
        RegimeSegment(
            602,
            647,
            "structural_breakout_trend",
            4,
            "Synthetic wire: macro repricing explainer lands four bars after breakout cleared range",
        ),
        RegimeSegment(648, 709, "chop_noise", 0),
        RegimeSegment(
            710,
            755,
            "retail_euphoria_fade",
            2,
            "Synthetic wire: crowding warning prints after blow-off high already rejected",
        ),
        # Year 4: Locked Out-of-Sample (756..1007)
        RegimeSegment(756, 789, "chop_noise", 0),
        RegimeSegment(
            790,
            905,
            "structural_breakout_trend",
            5,
            "Synthetic wire: structural trend consensus arrives five bars after institutional breakout",
        ),
        RegimeSegment(
            906,
            951,
            "crowd_panic_reversion",
            3,
            "Synthetic wire: crash retrospective publishes three bars after liquidity flush bottomed",
        ),
        RegimeSegment(952, 1007, "chop_noise", 0),
    )


def _trading_timestamps(count: int) -> list[str]:
    """Generate deterministic weekday UTC market-close timestamps starting 2021-01-04."""
    current = datetime(2021, 1, 4, 16, 0, 0, tzinfo=timezone.utc)
    stamps: list[str] = []
    while len(stamps) < count:
        if current.weekday() < 5:
            stamps.append(current.strftime("%Y-%m-%dT%H:%M:%SZ"))
        current += timedelta(days=1)
    return stamps


def _segment_for_index(
    index: int,
    schedule: tuple[RegimeSegment, ...],
) -> RegimeSegment:
    for seg in schedule:
        if seg.start <= index <= seg.end:
            return seg
    raise ValueError(f"Bar index {index} outside schedule coverage")


def generate_synthetic_market(
    seed: int = 20260417,
    total_bars: int = 1008,
    initial_price: Decimal = Decimal("100.00"),
) -> list[MarketBar]:
    """Generate a deterministic 4-year synthetic market with crowd psychology regimes."""
    rng = random.Random(seed)
    schedule = default_regime_schedule(total_bars=total_bars)
    timestamps = _trading_timestamps(total_bars)

    # Pre-plan synthetic lagging headline attachments strictly AFTER move origin.
    headline_map: dict[int, tuple[int, int, str]] = {}
    for seg in schedule:
        if seg.headline_lag_bars <= 0 or not seg.headline_text:
            continue
        seg_len = seg.end - seg.start + 1
        if seg.regime in ("crowd_panic_reversion", "retail_euphoria_fade"):
            inflection = seg.start + max(4, int(seg_len * 0.24))
            headline_idx = min(seg.end, inflection + seg.headline_lag_bars)
            headline_map[headline_idx] = (
                inflection,
                headline_idx - inflection,
                seg.headline_text,
            )
        elif seg.regime == "structural_breakout_trend":
            origin = seg.start + 3
            headline_idx = min(seg.end, origin + seg.headline_lag_bars)
            headline_map[headline_idx] = (
                origin,
                headline_idx - origin,
                seg.headline_text,
            )

    bars: list[MarketBar] = []
    prev_close = float(initial_price)
    crowd = 0.0

    for idx in range(total_bars):
        seg = _segment_for_index(idx, schedule)
        seg_len = seg.end - seg.start + 1
        offset = idx - seg.start
        progress = offset / max(1, seg_len - 1)

        if seg.regime == "chop_noise":
            # In-Sample chop is range oscillation; WF/OOS chop is noisier whipsaw.
            in_wf_or_oos = idx >= 504
            if in_wf_or_oos:
                cycle = 1.0 if (offset % 6) < 3 else -1.0
                ret = 0.0040 * cycle + rng.gauss(0.0, 0.0115)
                target_crowd = 1.32 * cycle + rng.gauss(0.0, 0.22)
                crowd = max(-1.55, min(1.55, 0.45 * crowd + 0.55 * target_crowd))
            else:
                cycle = 1.0 if (offset % 10) < 5 else -1.0
                ret = -0.0028 * crowd + 0.0032 * cycle + rng.gauss(0.0, 0.0095)
                target_crowd = 1.25 * cycle + rng.gauss(0.0, 0.18)
                crowd = max(-1.52, min(1.52, 0.50 * crowd + 0.50 * target_crowd))
            vol_base = 1050.0 + abs(ret) * 42000.0 + rng.uniform(0.0, 200.0)

        elif seg.regime == "crowd_panic_reversion":
            # Fast V-shaped panic flush (first ~24% of segment), then noisy snapback.
            inflection = max(4, int(seg_len * 0.24))
            if offset <= inflection:
                phase = offset / max(1, inflection)
                drift = -0.0105 - 0.0085 * phase
                ret = drift + rng.gauss(0.0, 0.0075)
                target_crowd = -0.85 - 1.55 * phase
                crowd = max(-2.65, min(0.10, 0.35 * crowd + 0.65 * target_crowd + rng.gauss(0.0, 0.08)))
                vol_base = 2100.0 + 1800.0 * phase + rng.uniform(0.0, 260.0)
            else:
                rem = max(1, seg_len - 1 - inflection)
                rev_phase = (offset - inflection) / rem
                drift = 0.0082 * (1.0 - 0.60 * rev_phase)
                ret = drift + rng.gauss(0.0, 0.0072)
                target_crowd = -2.25 * (1.0 - rev_phase)
                crowd = max(-2.50, min(0.35, 0.45 * crowd + 0.55 * target_crowd + rng.gauss(0.0, 0.09)))
                vol_base = 1650.0 - 520.0 * rev_phase + rng.uniform(0.0, 220.0)

        elif seg.regime == "retail_euphoria_fade":
            # Fast retail blow-off spike (first ~24% of segment), then noisy unwind.
            inflection = max(4, int(seg_len * 0.24))
            if offset <= inflection:
                phase = offset / max(1, inflection)
                drift = 0.0100 + 0.0080 * phase
                ret = drift + rng.gauss(0.0, 0.0075)
                target_crowd = 0.85 + 1.52 * phase
                crowd = max(-0.10, min(2.65, 0.35 * crowd + 0.65 * target_crowd + rng.gauss(0.0, 0.08)))
                vol_base = 1980.0 + 1650.0 * phase + rng.uniform(0.0, 260.0)
            else:
                rem = max(1, seg_len - 1 - inflection)
                rev_phase = (offset - inflection) / rem
                drift = -0.0078 * (1.0 - 0.60 * rev_phase)
                ret = drift + rng.gauss(0.0, 0.0072)
                target_crowd = 2.20 * (1.0 - rev_phase)
                crowd = max(-0.35, min(2.50, 0.45 * crowd + 0.55 * target_crowd + rng.gauss(0.0, 0.09)))
                vol_base = 1580.0 - 480.0 * rev_phase + rng.uniform(0.0, 210.0)

        elif seg.regime == "structural_breakout_trend":
            # Persistent institutional trend with realistic daily noise and brief
            # pause candles that bait contrarian faders into shorting extremes.
            if offset >= 8 and offset % 9 == 0:
                ret = -0.0055 + rng.gauss(0.0, 0.0045)
                target_crowd = 1.98 + rng.gauss(0.0, 0.10)
            else:
                drift = 0.0058 + 0.0014 * (1.0 - progress)
                ret = drift + rng.gauss(0.0, 0.0078)
                target_crowd = 1.75 + 0.72 * min(1.0, offset / 10.0) + rng.gauss(0.0, 0.11)
            crowd = max(1.10, min(2.75, 0.40 * crowd + 0.60 * target_crowd))
            vol_base = 2050.0 + 620.0 * (1.0 - 0.25 * progress) + rng.uniform(0.0, 240.0)

        else:
            raise ValueError(f"Unknown synthetic regime: {seg.regime}")

        open_px = max(1.0, prev_close * (1.0 + rng.gauss(0.0, 0.0011)))
        close_px = max(1.0, prev_close * (1.0 + ret))
        wick_up = abs(rng.gauss(0.0032, 0.0014))
        wick_dn = abs(rng.gauss(0.0032, 0.0014))
        high_px = max(open_px, close_px) * (1.0 + wick_up)
        low_px = max(0.50, min(open_px, close_px) * (1.0 - wick_dn))

        o_dec = _q2(open_px)
        c_dec = _q2(close_px)
        h_dec = max(o_dec, c_dec, _q2(high_px))
        l_dec = min(o_dec, c_dec, _q2(low_px))
        if l_dec <= Decimal("0.00"):
            l_dec = Decimal("0.01")

        crowd_dec = _q4(crowd)
        sentiment = max(-1.0, min(1.0, crowd / 2.5 + rng.gauss(0.0, 0.05)))
        sentiment_dec = _q4(sentiment)
        vol_dec = _q2(max(100.0, vol_base))

        headline_ts: str | None = None
        headline_text: str | None = None
        news_lag_bars = 0
        move_origin_index: int | None = None
        move_origin_ts: str | None = None

        if idx in headline_map:
            origin_idx, lag, text = headline_map[idx]
            headline_ts = timestamps[idx]
            headline_text = text
            news_lag_bars = lag
            move_origin_index = origin_idx
            move_origin_ts = timestamps[origin_idx]

        bars.append(
            MarketBar(
                index=idx,
                ts=timestamps[idx],
                open=o_dec,
                high=h_dec,
                low=l_dec,
                close=c_dec,
                volume=vol_dec,
                crowd_positioning=crowd_dec,
                sentiment_score=sentiment_dec,
                regime=seg.regime,
                headline_ts=headline_ts,
                headline_text=headline_text,
                news_lag_bars=news_lag_bars,
                move_origin_index=move_origin_index,
                move_origin_ts=move_origin_ts,
                synthetic=True,
            )
        )
        prev_close = float(c_dec)

    return bars


def summarize_news_lag(bars: list[MarketBar]) -> dict[str, Any]:
    """Compute summary statistics proving synthetic headlines lag move origins."""
    events = [b for b in bars if b.headline_ts is not None]
    lags = [b.news_lag_bars for b in events]
    strictly_delayed = sum(
        1
        for b in events
        if b.move_origin_ts is not None and b.headline_ts is not None and b.headline_ts > b.move_origin_ts
    )
    sorted_lags = sorted(lags)
    median_lag = sorted_lags[len(sorted_lags) // 2] if sorted_lags else 0
    return {
        "synthetic": True,
        "headline_events": len(events),
        "strictly_lagging_events": strictly_delayed,
        "lag_rate_pct": round((strictly_delayed / len(events) * 100.0), 2) if events else 0.0,
        "min_lag_bars": min(lags) if lags else 0,
        "median_lag_bars": median_lag,
        "max_lag_bars": max(lags) if lags else 0,
    }
