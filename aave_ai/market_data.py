import requests
import pandas as pd
from datetime import datetime, timezone

BINANCE_URL = "https://api.binance.com/api/v3/klines"

def get_klines(symbol="AAVEUSDT", interval="1h", limit=1000):
    """Dados públicos de candles da Binance. Não exige chave de API."""
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = requests.get(BINANCE_URL, params=params, timeout=20)
    r.raise_for_status()
    raw = r.json()
    if isinstance(raw, dict):
        raise RuntimeError(raw.get("msg", "Resposta inesperada da Binance"))
    cols = ["open_time","open","high","low","close","volume","close_time",
            "quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]
    df = pd.DataFrame(raw, columns=cols)
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df[["time","open","high","low","close","volume"]].dropna()

def get_market_bundle():
    aave = get_klines("AAVEUSDT")
    btc = get_klines("BTCUSDT")[["time","close"]].rename(columns={"close":"btc_close"})
    eth = get_klines("ETHUSDT")[["time","close"]].rename(columns={"close":"eth_close"})
    df = aave.merge(btc, on="time", how="inner").merge(eth, on="time", how="inner")
    if len(df) < 200:
        raise RuntimeError("Histórico insuficiente recebido da exchange.")
    return df

def get_aave_protocol_tvl():
    """TVL agregado da Aave via endpoint público da DefiLlama; pode falhar temporariamente."""
    url = "https://api.llama.fi/protocol/aave"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    data = r.json()
    tvl = data.get("currentChainTvls", {})
    total = data.get("tvl", [])
    latest = total[-1] if total else {}
    return {
        "chains": tvl,
        "latest_tvl": latest.get("totalLiquidityUSD"),
        "updated_at": latest.get("date")
    }
