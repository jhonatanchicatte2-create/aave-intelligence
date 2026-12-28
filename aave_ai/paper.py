import pandas as pd


def create_paper_trade(pair, plan, candle_time):
    """Create a simulated pending trade; never sends a real order."""
    return {
        "par": pair,
        "lado": plan["action"],
        "gatilho": float(plan["entry"]),
        "entrada": None,
        "stop": float(plan["stop"]),
        "alvo1": float(plan["target1"]),
        "alvo2": float(plan["target2"]),
        "risco_preco": abs(float(plan["entry"]) - float(plan["stop"])),
        "probabilidade": float(plan["probability"]),
        "sinal_utc": pd.Timestamp(candle_time).isoformat(),
        "abertura_utc": None,
        "fechamento_utc": None,
        "saida": None,
        "resultado_R": None,
        "status": "PENDENTE",
        "ultimo_candle_processado": None,
        "motivo_saida": None,
    }


def _close_trade(trade, price, candle_time, reason):
    direction = 1 if trade["lado"] == "COMPRA" else -1
    trade["saida"] = float(price)
    trade["fechamento_utc"] = pd.Timestamp(candle_time).isoformat()
    trade["resultado_R"] = (
        direction * (float(price) - float(trade["entrada"]))
        / max(float(trade["risco_preco"]), 1e-12)
    )
    trade["status"] = "ENCERRADA"
    trade["motivo_saida"] = reason


def process_paper_candle(trades, pair, candle):
    """Advance pending/open simulations using one completed OHLC candle.

    If stop and target are both touched in the same candle, stop wins
    (conservative assumption because intrabar price order is unknown).
    """
    ts = pd.Timestamp(candle["time"])
    op, hi, lo = (float(candle[k]) for k in ("open", "high", "low"))

    for trade in trades:
        if trade.get("par") != pair or trade.get("status") not in {"PENDENTE", "ABERTA"}:
            continue
        if trade.get("ultimo_candle_processado") == ts.isoformat():
            continue

        trade["ultimo_candle_processado"] = ts.isoformat()

        if trade["status"] == "PENDENTE":
            signal_time = pd.Timestamp(trade["sinal_utc"])
            if ts - signal_time > pd.Timedelta(hours=72):
                trade["status"] = "EXPIRADA"
                trade["motivo_saida"] = "Gatilho não acionado em 72 horas"
                continue

            buy = trade["lado"] == "COMPRA"
            triggered = hi >= trade["gatilho"] if buy else lo <= trade["gatilho"]
            if not triggered:
                continue

            # Conservative gap handling: do not assume a better fill than the open.
            entry = max(trade["gatilho"], op) if buy else min(trade["gatilho"], op)
            trade["entrada"] = float(entry)
            trade["abertura_utc"] = ts.isoformat()
            trade["status"] = "ABERTA"

        buy = trade["lado"] == "COMPRA"
        stop_hit = lo <= trade["stop"] if buy else hi >= trade["stop"]
        target2_hit = hi >= trade["alvo2"] if buy else lo <= trade["alvo2"]
        target1_hit = hi >= trade["alvo1"] if buy else lo <= trade["alvo1"]

        # Same-candle ambiguity is resolved against the strategy.
        if stop_hit:
            stop_fill = min(op, trade["stop"]) if buy else max(op, trade["stop"])
            _close_trade(trade, stop_fill, ts, "STOP")
        elif target2_hit:
            _close_trade(trade, trade["alvo2"], ts, "ALVO 2 (3R)")
        elif target1_hit:
            _close_trade(trade, trade["alvo1"], ts, "ALVO 1 (2R)")

    return trades
