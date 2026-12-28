import streamlit as st
from aave_ai.paper import load_paper_book, save_paper_book, create_paper_trade, process_paper_candle
import pandas as pd
import plotly.graph_objects as go
from aave_ai.forex_data import get_forex_history,normalize_pair
from aave_ai.forex_model import HORIZONS,train_predict,timeframe_trends,make_trade_plan
from aave_ai.backtest import walk_forward_diagnostic
from aave_ai.news import get_forex_news,get_economic_calendar,get_pair_event_risk
st.set_page_config(page_title="AAVE Intelligence | Forex",page_icon="🧠",layout="wide")
st.title("AAVE Intelligence | Forex")
st.caption("Radar automático de pares, IA multimodelo, notícias, níveis condicionais e paper trading. Sem ordens reais.")
DEFAULT=["EUR/USD","GBP/USD","USD/JPY","USD/CHF","AUD/USD","USD/CAD","NZD/USD"]
with st.sidebar:
 st.header("Configuração")
 custom=st.text_input("Pares personalizados",", ".join(DEFAULT)); pairs=[]
 for p in custom.split(","):
  try: pairs.append(normalize_pair(p))
  except Exception: pass
 pairs=list(dict.fromkeys(pairs)) or DEFAULT
 pair=st.selectbox("Análise detalhada",pairs); period=st.selectbox("Histórico",["730d","365d","180d"])
 threshold=st.slider("Confiança mínima",.55,.85,.66,.01); refresh=st.button("Atualizar tudo",use_container_width=True)
 st.caption("Cotações indicativas: Yahoo Finance. Notícias/calendário: Finnhub. Sem calendário válido, novos sinais ficam bloqueados.")
 st.caption("Configure FINNHUB_API_KEY em Streamlit Secrets.")
 st.subheader("Custos estimados (paper)")
 spread_cost=st.number_input("Spread (pips)",0.0,10.0,1.5,.1)
 slippage_cost=st.number_input("Slippage por lado (pips)",0.0,5.0,.2,.1)
 commission_cost=st.number_input("Comissão ida e volta (pips)",0.0,10.0,0.0,.1)
 swap_cost=st.number_input("Swap estimado (pips/dia)",0.0,10.0,0.0,.1)
 cost_config={"spread_pips":spread_cost,"slippage_pips_per_side":slippage_cost,"commission_pips":commission_cost,"swap_pips_per_day":swap_cost}
@st.cache_data(ttl=300,show_spinner=False)
def market(p,per):
 frame = get_forex_history(p,period=per,interval="1h")
 # Yahoo's current hourly candle may still be forming; exclude it from signals.
 now = pd.Timestamp.now(tz="UTC")
 return frame.loc[frame["time"] + pd.Timedelta(hours=1) <= now].reset_index(drop=True)
@st.cache_data(ttl=900,show_spinner=False)
def news(): return get_forex_news()
@st.cache_data(ttl=1800,show_spinner=False)
def calendar(): return get_economic_calendar()
if refresh: market.clear(); news.clear(); calendar.clear()
try:
 cal_df, cal_note = calendar()
except Exception as exc:
 cal_df, cal_note = pd.DataFrame(), "Falha ao carregar calendário: "+str(exc)
calendar_ok = str(cal_note).startswith("Calendário Finnhub")
if "paper_book" not in st.session_state: st.session_state.paper_book=load_paper_book()
if "paper_seen" not in st.session_state: st.session_state.paper_seen={}
tabs=st.tabs(["Radar de oportunidades","Análise detalhada","Notícias e eventos","Paper trading","Walk-forward"])
with tabs[0]:
 st.subheader("Ranking automático dos pares")
 ranked=[]; bar=st.progress(0)
 for i,p in enumerate(pairs):
  try:
   rp=market(p,period)
   if len(rp)<300: raise ValueError("Histórico insuficiente")
   pred=train_predict(rp,24); plan=make_trade_plan(rp,pred,threshold); trends=timeframe_trends(rp)
   event_risk=get_pair_event_risk(cal_df,p)
   if not calendar_ok:
    plan={"action":"AGUARDAR","state":"BLOQUEADO: calendário econômico indisponível","reason":"Configure/valide FINNHUB_API_KEY para liberar sinais com filtro de eventos."}
   elif not event_risk.empty:
    plan={"action":"AGUARDAR","state":"BLOQUEADO por evento econômico de alto impacto","reason":"Evento de alto impacto próximo para "+", ".join(event_risk.currency.astype(str).unique())}
   side = "ALTA" if pred["prob_up"] > pred["prob_down"] else "BAIXA"
   aligned = sum(v == side for v in trends.values())
   score=round(max(pred["prob_up"],pred["prob_down"])*55+pred["metrics"]["balanced_accuracy"]*25+aligned*5,1)
   ranked.append({"Par":p,"Direção":plan["action"],"Probabilidade":round(plan.get("probability",max(pred["prob_up"],pred["prob_down"]))*100,1),"Score":score,"Validação":round(pred["metrics"]["balanced_accuracy"]*100,1),"Estado":plan.get("state",plan.get("reason","")),"plano":plan})
  except Exception as e: ranked.append({"Par":p,"Direção":"N/D","Probabilidade":0,"Score":0,"Validação":0,"Estado":str(e),"plano":None})
  bar.progress((i+1)/len(pairs))
 valid=[x for x in ranked if x["plano"] and x["plano"]["action"] in ["COMPRA","VENDA"]]
 ranked.sort(key=lambda x:x["Score"],reverse=True)
 if valid:
  best=max(valid,key=lambda x:x["Score"]); pl=best["plano"]
  st.success(f"Melhor setup detectado: {best['Par']} — {best['Direção']} — score {best['Score']}/100")
  a,b,c,d=st.columns(4); a.metric("Entrada gatilho",f"{pl['entry']:.5f}"); b.metric("Stop loss",f"{pl['stop']:.5f}"); c.metric("Alvo 1 (2R)",f"{pl['target1']:.5f}"); d.metric("Alvo 2 (3R)",f"{pl['target2']:.5f}")
  st.write("Condição: "+pl["state"]+". Justificativa: "+pl["reason"])
  st.caption("Entrada somente após rompimento e fechamento do candle; não entrar apenas no toque do nível.")
 else: st.warning("NENHUMA OPORTUNIDADE QUALIFICADA. O sistema prefere não operar sem confluência.")
 st.dataframe(pd.DataFrame([{k:v for k,v in x.items() if k!="plano"} for x in ranked]),use_container_width=True,hide_index=True)
with tabs[1]:
 try:
  raw=market(pair,period); last=raw.iloc[-1]
  a,b,c,d=st.columns(4); a.metric(pair,f"{last.close:.5f}"); b.metric("Variação 24h",f"{(last.close/raw.close.iloc[-25]-1)*100:+.2f}%"); c.metric("Candles",len(raw)); d.metric("Último candle",last.time.strftime("%d/%m %H:%M UTC"))
  fig=go.Figure(go.Candlestick(x=raw.time,open=raw.open,high=raw.high,low=raw.low,close=raw.close,name=pair)); fig.update_layout(height=400,xaxis_rangeslider_visible=False,template="plotly_dark"); st.plotly_chart(fig,use_container_width=True)
  pair_events=get_pair_event_risk(cal_df,pair)
  if not calendar_ok:
   st.error("Calendário econômico indisponível. Sinais bloqueados até configurar/validar FINNHUB_API_KEY.")
  elif not pair_events.empty:
   st.error("RISCO DE EVENTO: sinal bloqueado para este par. Eventos de alto impacto próximos:")
   st.dataframe(pair_events,use_container_width=True,hide_index=True)
  trends=timeframe_trends(raw); cols=st.columns(4)
  for col,(tf,v) in zip(cols,trends.items()): col.metric(tf,v)
  st.caption("Horizontes calculados em candles horários de mercado (não em horas corridas); fins de semana e feriados não geram candles Forex.")
  results={}; cols=st.columns(4)
  for col,(label,h) in zip(cols,HORIZONS.items()):
   try:
    r=train_predict(raw,h); results[label]=r; col.metric("Prob. alta "+label,f"{r['prob_up']:.1%}"); col.metric("Prob. baixa",f"{r['prob_down']:.1%}"); col.caption(f"Balanced acc. {r['metrics']['balanced_accuracy']:.1%} | Brier {r['metrics']['brier']:.3f}")
   except Exception as e: col.warning(label+": "+str(e))
  if "24h" in results:
   plan=make_trade_plan(raw,results["24h"],threshold)
   if not calendar_ok: plan={"action":"AGUARDAR","reason":"Bloqueado: calendário econômico indisponível."}
   elif not pair_events.empty: plan={"action":"AGUARDAR","reason":"Bloqueado por evento econômico de alto impacto."}
   st.subheader("Plano condicional")
   if plan["action"] in ["COMPRA","VENDA"]:
    st.write(plan["action"]+" — "+plan["state"]); st.write(f"Entrada: {plan['entry']:.5f} | Stop: {plan['stop']:.5f} | Alvo 1: {plan['target1']:.5f} | Alvo 2: {plan['target2']:.5f}"); st.caption(plan["reason"])
   else: st.info("AGUARDAR: "+plan["reason"])
   st.bar_chart(results["24h"]["features"])
 except Exception as e: st.error("Falha na análise: "+str(e))
with tabs[2]:
 try:
  n,note=news(); st.caption(note)
  if n.empty: st.info("Notícias indisponíveis. Configure Finnhub API key.")
  else: st.metric("Sentimento lexical médio",f"{n.sentiment.mean():+.3f}"); st.dataframe(n[["published","source","headline","sentiment","url"]].head(40),use_container_width=True,hide_index=True)
  st.subheader("Calendário econômico — 7 dias"); cal,note=calendar(); st.caption(note)
  if cal.empty: st.info("Calendário indisponível ou sem chave.")
  else: st.dataframe(cal,use_container_width=True,hide_index=True)
 except Exception as e: st.warning(str(e))
with tabs[3]:
 st.subheader("Livro de operações simuladas")
 st.caption("Simulação educativa. Não envia ordens e não representa execução real.")
 enabled=st.toggle("Permitir novos sinais paper",True)
 for p in pairs:
  try:
   rp=market(p,period)
   if len(rp)<300: continue
   # Advance all existing positions with newly completed candles, exactly once.
   active=[t for t in st.session_state.paper_book if t.get("par")==p and t.get("status") in ["PENDENTE","ABERTA"]]
   if active:
    for _, candle_row in rp.iterrows():
     process_paper_candle(st.session_state.paper_book,p,candle_row)
   pred=train_predict(rp,24)
   plan=make_trade_plan(rp,pred,threshold)
   candle=rp.iloc[-1].time.isoformat()
   opened=any((t.get("par")==p and t.get("status") in ["PENDENTE","ABERTA"]) or (t.get("par")==p and t.get("sinal_utc")==candle) for t in st.session_state.paper_book)
   event_risk=get_pair_event_risk(cal_df,p)
   if enabled and calendar_ok and event_risk.empty and plan["action"] in ["COMPRA","VENDA"] and plan.get("state","").startswith("AGUARDAR") and not opened and st.session_state.paper_seen.get(p)!=candle:
    st.session_state.paper_book.insert(0,create_paper_trade(p,plan,candle,cost_config))
    st.session_state.paper_seen[p]=candle
  except Exception as e:
   st.caption(f"{p}: simulação não atualizada ({e})")
 save_paper_book(st.session_state.paper_book)
 if st.session_state.paper_book:
  book=pd.DataFrame(st.session_state.paper_book)
  open_count=int(book.status.isin(["PENDENTE","ABERTA"]).sum())
  closed=book[book.status=="ENCERRADA"]
  a,b,c=st.columns(3)
  a.metric("Operações abertas/pendentes",open_count)
  b.metric("Encerradas",len(closed))
  c.metric("Resultado líquido acumulado (R)",f"{closed.resultado_R.sum():+.2f} R" if len(closed) else "0,00 R")
  if len(closed):
   st.caption(f"Resultado bruto: {closed.resultado_bruto_R.sum():+.2f} R | Custos estimados: {closed.custos_R.sum():.2f} R | Premissas configuradas na barra lateral.")
  st.dataframe(book,use_container_width=True,hide_index=True)
  st.download_button("Exportar CSV",book.to_csv(index=False).encode(),"forex_paper_book.csv","text/csv")
 else: st.info("Nenhuma operação simulada. O sistema não força entradas.")
 if st.button("Limpar livro paper"):
  st.session_state.paper_book=[]
  st.session_state.paper_seen={}
  save_paper_book([])
  st.rerun()
st.divider()
st.warning("Protótipo experimental. Cotações podem atrasar e diferir da corretora; Forex é OTC e não possui volume consolidado. Níveis são cenários condicionais, não ordens. A validação aplica purge temporal, mas ainda não substitui walk-forward e backtest com spread, comissão, swap e slippage. SQLite persiste no disco local; hospedagens com disco efêmero podem perder o histórico. Notícias ainda não bloqueiam automaticamente sinais por moeda. Nunca habilitar ordens reais nesta fase.")


with tabs[4]:
 st.subheader("Diagnóstico walk-forward fora da amostra")
 st.caption("O modelo é refeito em janelas cronológicas. Cada previsão usa apenas rótulos já conhecidos naquele momento.")
 st.warning("Este diagnóstico mede direção após o horizonte e desconta custos estimados. Não simula o gatilho de rompimento, stop, alvos ou execução intrabar; portanto, não é o backtest final da estratégia.")
 wf_horizon=st.selectbox("Horizonte de avaliação",list(HORIZONS.keys()),index=1)
 if st.button("Executar walk-forward",key="run_walk_forward"):
  try:
   with st.spinner("Treinando modelos em janelas históricas. Isso pode levar alguns minutos..."):
    wf_raw=market(pair,period)
    wf=walk_forward_diagnostic(wf_raw,pair,HORIZONS[wf_horizon],threshold,cost_config)
   st.success(f"Avaliação concluída: {wf['folds']} janelas, {wf['trades']} sinais.")
   x1,x2,x3,x4=st.columns(4)
   x1.metric("Cobertura",f"{wf['coverage']:.1%}")
   x2.metric("Trades positivos líquidos",f"{wf['hit_rate']:.1%}" if wf["hit_rate"] is not None else "N/D")
   x3.metric("Média líquida",f"{wf['avg_net_R']:+.3f} R" if wf["avg_net_R"] is not None else "N/D")
   x4.metric("Resultado líquido",f"{wf['total_net_R']:+.2f} R")
   y1,y2,y3=st.columns(3)
   y1.metric("Profit factor",f"{wf['profit_factor']:.2f}" if wf["profit_factor"] is not None else "N/D")
   y2.metric("Drawdown máximo",f"{wf['max_drawdown_R']:.2f} R")
   y3.metric("Brier",f"{wf['brier']:.3f}")
   st.caption(wf["note"])
   st.dataframe(wf["details"],use_container_width=True,hide_index=True)
  except Exception as e:
   st.error("Walk-forward não concluído: "+str(e))
