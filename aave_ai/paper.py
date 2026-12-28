import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
from aave_ai.costs import cost_in_r, estimate_round_trip_cost_pips


def _db_path():
    return Path(os.environ.get("AAVE_PAPER_DB", "data/paper_trading.db"))


def load_paper_book():
    path = _db_path()
    if not path.exists():
        return []
    try:
        with sqlite3.connect(path) as conn:
            row = conn.execute("SELECT payload FROM paper_book WHERE id=1").fetchone()
        return json.loads(row[0]) if row else []
    except (sqlite3.Error, ValueError, TypeError):
        return []


def save_paper_book(trades):
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(trades, ensure_ascii=False, allow_nan=False)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS paper_book (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)")
        conn.execute(
            "INSERT INTO paper_book(id,payload) VALUES(1,?) "
            "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
            (payload,),
        )


def create_paper_trade(pair, plan, candle_time, cost_config=None):
    """Create a simulated pending trade; never sends a real order."""
    return {
        "par": pair, "lado": plan["action"],
        "gatilho": float(plan["entry"]), "entrada": None,
        "stop": float(plan["stop"]), "alvo1": float(plan["target1"]),
        "alvo2": float(plan["target2"]),
        "risco_preco": abs(float(plan["entry"]) - float(plan["stop"])),
        "probabilidade": float(plan["probability"]),
        "sinal_utc": pd.Timestamp(candle_time).isoformat(),
        "abertura_utc": None, "fechamento_utc": None, "saida": None,
        "resultado_R": None, "status": "PENDENTE",
        "ultimo_candle_processado": None, "motivo_saida": None,
        "custos_config": cost_config or {
            "spread_pips": 1.5, "slippage_pips_per_side": 0.2,
            "commission_pips": 0.0, "swap_pips_per_day": 0.0,
        },
        "resultado_bruto_R": None, "custos_R": None, "custos_pips": None,
    }


def _close_trade(trade, price, candle_time, reason):
    direction = 1 if trade["lado"] == "COMPRA" else -1
    trade["saida"] = float(price)
    trade["fechamento_utc"] = pd.Timestamp(candle_time).isoformat()
    trade["resultado_bruto_R"] = (
        direction * (float(price) - float(trade["entrada"]))
        / max(float(trade["risco_preco"]), 1e-12)
    )
    opened = pd.Timestamp(trade["abertura_utc"])
    held_hours = max(0.0, (pd.Timestamp(candle_time) - opened).total_seconds() / 3600)
    config = trade.get("custos_config", {})
    trade["custos_pips"] = estimate_round_trip_cost_pips(
        **config, holding_hours=held_hours
    )
    trade["custos_R"] = cost_in_r(
        trade["par"], trade["risco_preco"], **config, holding_hours=held_hours
    )
    trade["resultado_R"] = trade["resultado_bruto_R"] - trade["custos_R"]
    trade["status"] = "ENCERRADA"
    trade["motivo_saida"] = reason


def process_paper_candle(trades, pair, candle):
    """Process one completed OHLC candle. Ambiguous stop/target bars hit stop first."""
    ts = pd.Timestamp(candle["time"])
    op, hi, lo = (float(candle[k]) for k in ("open", "high", "low"))

    for trade in trades:
        if trade.get("par") != pair or trade.get("status") not in {"PENDENTE", "ABERTA"}:
            continue
        last_processed = trade.get("ultimo_candle_processado")
        if last_processed and ts <= pd.Timestamp(last_processed):
            continue
        trade["ultimo_candle_processado"] = ts.isoformat()

        if trade["status"] == "PENDENTE":
            signal_time = pd.Timestamp(trade["sinal_utc"])
            # A signal is generated after its candle closes: never fill on that candle.
            if ts <= signal_time:
                continue
            if ts - signal_time > pd.Timedelta(hours=72):
                trade["status"] = "EXPIRADA"
                trade["motivo_saida"] = "Gatilho não acionado em 72 horas"
                continue
            close = float(candle["close"])
            buy = trade["lado"] == "COMPRA"
            # Confirm breakout at candle close; a wick/touch alone is not an entry.
            triggered = close >= trade["gatilho"] if buy else close <= trade["gatilho"]
            if not triggered:
                continue
            entry = close
            trade["entrada"] = float(entry)
            trade["risco_preco"] = abs(float(entry) - float(trade["stop"]))
            trade["abertura_utc"] = ts.isoformat()
            trade["status"] = "ABERTA"
            # OHLC extremes happened before the closing fill; evaluate exits
            # only from the next completed candle.
            continue

        buy = trade["lado"] == "COMPRA"
        stop_hit = lo <= trade["stop"] if buy else hi >= trade["stop"]
        target2_hit = hi >= trade["alvo2"] if buy else lo <= trade["alvo2"]
        target1_hit = hi >= trade["alvo1"] if buy else lo <= trade["alvo1"]
        if stop_hit:
            fill = min(op, trade["stop"]) if buy else max(op, trade["stop"])
            _close_trade(trade, fill, ts, "STOP")
        elif target2_hit:
            _close_trade(trade, trade["alvo2"], ts, "ALVO 2 (3R)")
        elif target1_hit:
            _close_trade(trade, trade["alvo1"], ts, "ALVO 1 (2R)")

    return trades
