import pandas as pd
import yfinance as yf

def normalize_pair(pair):
    value = pair.strip().upper().replace(" ", "").replace("-", "/")
    if value.endswith("=X"): value = value[:-2]
    value = value.replace("/", "")
    if len(value) != 6 or not value.isalpha():
        raise ValueError(f"Par inválido: {pair}. Use EUR/USD.")
    return value[:3] + "/" + value[3:]

def yahoo_symbol(pair):
    return normalize_pair(pair).replace("/", "") + "=X"

def get_forex_history(pair, period="730d", interval="1h"):
    symbol = yahoo_symbol(pair)
    frame = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
    if frame is None or frame.empty:
        raise RuntimeError(f"Sem candles para {pair} na fonte Yahoo Finance.")
    frame = frame.reset_index()
    frame.columns = [str(c).lower() for c in frame.columns]
    time_col = "datetime" if "datetime" in frame.columns else "date"
    frame = frame.rename(columns={time_col:"time"})
    required = ["time","open","high","low","close","volume"]
    missing = [c for c in required if c not in frame.columns]
    if missing: raise RuntimeError(f"Dados incompletos: {missing}")
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    for col in required[1:]: frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame[required].dropna(subset=["time","open","high","low","close"]).sort_values("time").drop_duplicates("time").reset_index(drop=True)
