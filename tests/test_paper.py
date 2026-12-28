import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from aave_ai.paper import (
    create_paper_trade,
    load_paper_book,
    process_paper_candle,
    save_paper_book,
)


class PaperTradingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = os.environ.get("AAVE_PAPER_DB")
        os.environ["AAVE_PAPER_DB"] = str(Path(self.tmp.name) / "paper.db")

    def tearDown(self):
        if self.old_db is None:
            os.environ.pop("AAVE_PAPER_DB", None)
        else:
            os.environ["AAVE_PAPER_DB"] = self.old_db
        self.tmp.cleanup()

    def trade(self, side="COMPRA"):
        plan = {
            "action": side, "entry": 1.1000, "stop": 1.0985,
            "target1": 1.1030, "target2": 1.1045, "probability": 0.72,
        }
        return create_paper_trade("EUR/USD", plan, "2026-01-01T10:00:00+00:00")

    def candle(self, hour, open_, high, low):
        return {
            "time": pd.Timestamp(f"2026-01-01T{hour}:00:00+00:00"),
            "open": open_, "high": high, "low": low, "close": open_,
        }

    def test_signal_candle_cannot_trigger_entry(self):
        trades = [self.trade()]
        process_paper_candle(trades, "EUR/USD", self.candle("10", 1.1000, 1.1010, 1.0990))
        self.assertEqual(trades[0]["status"], "PENDENTE")

    def test_stop_wins_when_stop_and_target_are_touched_together(self):
        trades = [self.trade()]
        process_paper_candle(trades, "EUR/USD", self.candle("11", 1.1000, 1.1010, 1.0995))
        self.assertEqual(trades[0]["status"], "ABERTA")
        process_paper_candle(trades, "EUR/USD", self.candle("12", 1.1000, 1.1040, 1.0980))
        self.assertEqual(trades[0]["status"], "ENCERRADA")
        self.assertEqual(trades[0]["motivo_saida"], "STOP")
        self.assertLess(trades[0]["resultado_R"], 0)

    def test_target_two_is_recorded_when_reached(self):
        trades = [self.trade()]
        process_paper_candle(trades, "EUR/USD", self.candle("11", 1.1000, 1.1010, 1.0995))
        process_paper_candle(trades, "EUR/USD", self.candle("12", 1.1000, 1.1050, 1.0995))
        self.assertEqual(trades[0]["motivo_saida"], "ALVO 2 (3R)")
        self.assertAlmostEqual(trades[0]["resultado_bruto_R"], 3.0, places=6)
        self.assertGreater(trades[0]["custos_R"], 0)
        self.assertLess(trades[0]["resultado_R"], 3.0)


    def test_wick_through_trigger_without_close_does_not_enter(self):
        trades = [self.trade()]
        process_paper_candle(trades, "EUR/USD", self.candle("11", 1.0990, 1.1020, 1.0985))
        self.assertEqual(trades[0]["status"], "PENDENTE")

    def test_entry_candle_extremes_do_not_close_trade(self):
        trades = [self.trade()]
        process_paper_candle(trades, "EUR/USD", self.candle("11", 1.1000, 1.1040, 1.0980))
        self.assertEqual(trades[0]["status"], "ABERTA")

    def test_pending_trade_expires_after_72_hours(self):
        trades = [self.trade()]
        expiry_candle = {
            "time": pd.Timestamp("2026-01-04T11:00:00+00:00"),
            "open": 1.1000, "high": 1.1005, "low": 1.0995, "close": 1.1000,
        }
        process_paper_candle(trades, "EUR/USD", expiry_candle)
        self.assertEqual(trades[0]["status"], "EXPIRADA")

    def test_sqlite_persistence_round_trip(self):
        trades = [self.trade()]
        save_paper_book(trades)
        self.assertEqual(load_paper_book(), trades)


if __name__ == "__main__":
    unittest.main()
