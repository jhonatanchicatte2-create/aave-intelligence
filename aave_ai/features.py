import numpy as np
import pandas as pd

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def build_features(raw):
    d = raw.copy().sort_values("time").reset_index(drop=True)
    close = d["close"]
    d["ret_1h"] = close.pct_change()
    for n in [3, 6, 12, 24, 72, 168]:
        d[f"ret_{n}h"] = close.pct_change(n)
    for n in [12, 24, 72, 168]:
        d[f"sma_ratio_{n}"] = close / close.rolling(n).mean() - 1
        d[f"volatility_{n}"] = d["ret_1h"].rolling(n).std()
    d["rsi_14"] = rsi(close)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["macd"] = (ema12 - ema26) / close
    d["macd_signal"] = (ema12 - ema26).ewm(span=9, adjust=False).mean() / close
    d["volume_change"] = d["volume"].pct_change()
    d["volume_z_24"] = (d["volume"] - d["volume"].rolling(24).mean()) / d["volume"].rolling(24).std()
    d["btc_ret_24h"] = d["btc_close"].pct_change(24)
    d["eth_ret_24h"] = d["eth_close"].pct_change(24)
    d["hour"] = d["time"].dt.hour
    d["dayofweek"] = d["time"].dt.dayofweek
    return d.replace([np.inf, -np.inf], np.nan)
