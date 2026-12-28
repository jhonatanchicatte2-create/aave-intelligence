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
 r=requests.get(BASE+"/news",params={"category":"forex","token":token},timeout=20); r.raise_for_status(); rows=[]
 for x in r.json()[:100]:
  txt=(x.get("headline","")+" "+x.get("summary","")).strip()
  rows.append({"published":datetime.fromtimestamp(x.get("datetime",0),timezone.utc),"source":x.get("source",""),"headline":x.get("headline",""),"summary":x.get("summary",""),"sentiment":analyzer.polarity_scores(txt)["compound"],"url":x.get("url","")})
 return pd.DataFrame(rows),"Sentimento lexical automático; confirme as notícias originais."
def get_economic_calendar():
 token=_token()
 if not token: return pd.DataFrame(),"Calendário exige FINNHUB_API_KEY."
 now=datetime.now(timezone.utc)
 r=requests.get(BASE+"/calendar/economic",params={"from":now.strftime("%Y-%m-%d"),"to":(now+timedelta(days=7)).strftime("%Y-%m-%d"),"token":token},timeout=20); r.raise_for_status()
 df=pd.DataFrame(r.json().get("economicCalendar",[]))
 if not df.empty and "time" in df: df["time"]=pd.to_datetime(df.time,utc=True,errors="coerce")
 return df,"Calendário Finnhub; confira horários e revisões na fonte original."
