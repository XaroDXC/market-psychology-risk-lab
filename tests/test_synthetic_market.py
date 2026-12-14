"""Deterministic tests for synthetic multi-regime market generator and news_lag."""

from __future__ import annotations

from decimal import Decimal
import unittest

try:
    from tests import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from risklab.synthetic_market import (
    REGIMES,
    generate_synthetic_market,
    summarize_news_lag,
)


class TestSyntheticMarket(unittest.TestCase):
    def test_deterministic_seed_reproducibility(self) -> None:
        bars_a = generate_synthetic_market(seed=20260417)
        bars_b = generate_synthetic_market(seed=20260417)
        bars_diff = generate_synthetic_market(seed=999999)
        self.assertEqual(bars_a, bars_b)
        self.assertNotEqual([b.close for b in bars_a], [b.close for b in bars_diff])

    def test_four_year_length_and_all_regimes_present(self) -> None:
        bars = generate_synthetic_market(seed=20260417, total_bars=1008)
        self.assertEqual(len(bars), 1008)
        observed_regimes = {b.regime for b in bars}
        self.assertEqual(observed_regimes, set(REGIMES))

    def test_ohlc_geometry_and_monotonic_timestamps(self) -> None:
        bars = generate_synthetic_market(seed=20260417)
        for i, bar in enumerate(bars):
            self.assertEqual(bar.index, i)
            self.assertGreater(bar.low, Decimal("0"))
            self.assertLessEqual(bar.low, min(bar.open, bar.close))
            self.assertGreaterEqual(bar.high, max(bar.open, bar.close))
            self.assertGreater(bar.volume, Decimal("0"))
            if i > 0:
                self.assertGreater(bar.ts, bars[i - 1].ts)

    def test_explicit_synthetic_provenance_tags(self) -> None:
        bars = generate_synthetic_market(seed=20260417)
        self.assertTrue(all(b.synthetic is True for b in bars))
        self.assertTrue(all(b.to_dict()["synthetic"] is True for b in bars[:25]))
        self.assertTrue(all(b.to_public().synthetic is True for b in bars[:25]))

    def test_public_bar_view_hides_ground_truth_regime(self) -> None:
        bar = generate_synthetic_market(seed=20260417)[55]
        pub = bar.to_public()
        self.assertFalse(hasattr(pub, "regime"))
        self.assertFalse(hasattr(pub, "move_origin_index"))
        self.assertNotIn("regime", pub.to_dict())

    def test_headlines_strictly_lag_price_moves(self) -> None:
        bars = generate_synthetic_market(seed=20260417)
        summary = summarize_news_lag(bars)
        self.assertTrue(summary["synthetic"])
        self.assertGreaterEqual(summary["headline_events"], 10)
        self.assertEqual(summary["strictly_lagging_events"], summary["headline_events"])
        self.assertEqual(summary["lag_rate_pct"], 100.0)
        self.assertGreaterEqual(summary["min_lag_bars"], 2)
        for b in bars:
            if b.headline_ts is not None:
                self.assertIsNotNone(b.move_origin_ts)
                self.assertGreater(b.headline_ts, b.move_origin_ts)
                self.assertGreaterEqual(b.news_lag_bars, 2)


if __name__ == "__main__":
    unittest.main()
