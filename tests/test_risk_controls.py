import unittest

import pandas as pd

from aave_ai.costs import cost_in_r, estimate_round_trip_cost_pips, pip_size
from aave_ai.news import get_pair_event_risk


class CostTests(unittest.TestCase):
    def test_pip_size_handles_jpy_quote(self):
        self.assertEqual(pip_size("USD/JPY"), 0.01)
        self.assertEqual(pip_size("EUR/USD"), 0.0001)

    def test_round_trip_costs_include_both_sides_slippage_and_swap(self):
        total = estimate_round_trip_cost_pips(
            spread_pips=1.0, slippage_pips_per_side=0.2,
            commission_pips=0.5, swap_pips_per_day=2.0,
            holding_hours=12,
        )
        self.assertAlmostEqual(total, 2.9)

    def test_cost_reduces_net_r(self):
        value = cost_in_r("EUR/USD", 0.0010, spread_pips=1.0,
                          slippage_pips_per_side=0.0,
                          commission_pips=0.0, swap_pips_per_day=0.0)
        self.assertAlmostEqual(value, 0.1)


class EventRiskTests(unittest.TestCase):
    def test_high_impact_us_event_blocks_eurusd_window(self):
        now = pd.Timestamp("2026-12-28T12:00:00Z")
        frame = pd.DataFrame([{
            "country": "US", "impact": "high",
            "time": pd.Timestamp("2026-12-28T12:30:00Z"),
            "event": "Inflation",
        }])
        result = get_pair_event_risk(frame, "EUR/USD", now=now)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0].currency, "USD")

    def test_low_impact_or_unrelated_country_does_not_block(self):
        now = pd.Timestamp("2026-12-28T12:00:00Z")
        frame = pd.DataFrame([
            {"country": "US", "impact": "low", "time": now + pd.Timedelta(minutes=10)},
            {"country": "BR", "impact": "high", "time": now + pd.Timedelta(minutes=10)},
        ])
        self.assertTrue(get_pair_event_risk(frame, "EUR/USD", now=now).empty)


if __name__ == "__main__":
    unittest.main()
