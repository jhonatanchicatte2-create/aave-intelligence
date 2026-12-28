import os,requests,pandas as pd
from datetime import datetime,timezone,timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
BASE="https://finnhub.io/api/v1"; analyzer=SentimentIntensityAnalyzer()
def _token():
 try:
  import streamlit as st
  return st.secrets.get("FINNHUB_API_KEY",os.getenv("FINNHUB_API_KEY",""))
 except Exception: return os.getenv("FINNHUB_API_KEY","")
def get_forex_news():
 token=_token()
 if not token: return pd.DataFrame(),"Configure FINNHUB_API_KEY nos Secrets para habilitar notícias."
 try:
  r=requests.get(BASE+"/news",params={"category":"forex","token":token},timeout=20); r.raise_for_status()
 except requests.RequestException as exc:
  return pd.DataFrame(),"Falha ao consultar notícias Finnhub: "+str(exc)
 rows=[]
 for x in r.json()[:100]:
  txt=(x.get("headline","")+" "+x.get("summary","")).strip()
  rows.append({"published":datetime.fromtimestamp(x.get("datetime",0),timezone.utc),"source":x.get("source",""),"headline":x.get("headline",""),"summary":x.get("summary",""),"sentiment":analyzer.polarity_scores(txt)["compound"],"url":x.get("url","")})
 return pd.DataFrame(rows),"Sentimento lexical automático; confirme as notícias originais."
def get_economic_calendar():
 token=_token()
 if not token: return pd.DataFrame(),"Calendário exige FINNHUB_API_KEY."
 now=datetime.now(timezone.utc)
 try:
  r=requests.get(BASE+"/calendar/economic",params={"from":now.strftime("%Y-%m-%d"),"to":(now+timedelta(days=7)).strftime("%Y-%m-%d"),"token":token},timeout=20); r.raise_for_status()
  payload=r.json()
 except (requests.RequestException, ValueError) as exc:
  return pd.DataFrame(),"Falha ao consultar calendário Finnhub: "+str(exc)
 df=pd.DataFrame(payload.get("economicCalendar",[]))
 if not df.empty and "time" in df: df["time"]=pd.to_datetime(df.time,utc=True,errors="coerce")
 return df,"Calendário Finnhub; confira horários e revisões na fonte original."


COUNTRY_CURRENCIES = {
    "US": "USD", "USA": "USD", "UNITED STATES": "USD", "UNITED STATES OF AMERICA": "USD",
    "EU": "EUR", "EUROZONE": "EUR", "GERMANY": "EUR", "FRANCE": "EUR",
    "ITALY": "EUR", "SPAIN": "EUR", "EURO AREA": "EUR",
    "GB": "GBP", "UK": "GBP", "UNITED KINGDOM": "GBP",
    "JP": "JPY", "JAPAN": "JPY",
    "CH": "CHF", "SWITZERLAND": "CHF",
    "AU": "AUD", "AUSTRALIA": "AUD",
    "CA": "CAD", "CANADA": "CAD",
    "NZ": "NZD", "NEW ZEALAND": "NZD",
}


def get_pair_event_risk(calendar, pair, now=None, before_minutes=30, after_minutes=60):
    """Return high-impact events for either currency in a pair near current time.

    Finnhub calendar country codes/names are mapped conservatively. Unknown
    country labels are not guessed and therefore cannot trigger a block.
    """
    if calendar is None or calendar.empty:
        return pd.DataFrame()
    if "country" not in calendar.columns or "time" not in calendar.columns:
        return pd.DataFrame()
    if "impact" not in calendar.columns:
        return pd.DataFrame()
    currencies = {pair.replace("/", "")[:3], pair.replace("/", "")[3:]}
    country = calendar["country"].fillna("").astype(str).str.strip().str.upper()
    mapped = country.map(COUNTRY_CURRENCIES)
    impact = calendar["impact"].fillna("").astype(str).str.strip().str.lower()
    high = impact.isin({"high", "3", "3.0"})
    times = pd.to_datetime(calendar["time"], utc=True, errors="coerce")
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    start = current - pd.Timedelta(minutes=before_minutes)
    end = current + pd.Timedelta(minutes=after_minutes)
    mask = mapped.isin(currencies) & high & times.between(start, end, inclusive="both")
    result = calendar.loc[mask].copy()
    if result.empty:
        return result
    result["time"] = times.loc[result.index]
    result["currency"] = mapped.loc[result.index]
    return result.sort_values("time")
