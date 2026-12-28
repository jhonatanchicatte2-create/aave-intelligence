import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from aave_ai.forex_data import get_forex_history, normalize_pair
from aave_ai.forex_model import HORIZONS, train_predict, timeframe_trends
from aave_ai.news import get_forex_news, get_economic_calendar

st.set_page_config(page_title="AAVE Intelligence | FX",page_icon="🧠",layout="wide")
st.title("🧠 AAVE Intelligence | Forex")
st.caption("Motor experimental de análise multimodal • Paper trading • Sem execução de ordens reais")

with st.sidebar:
    st.header("Universo de mercado")
    pairs_text=st.text_input("Pares (separados por vírgula)","EUR/USD, GBP/USD, USD/JPY")
    pairs=[]
    for p in pairs_text.split(","):
        try: pairs.append(normalize_pair(p))
        except Exception: pass
    pairs=list(dict.fromkeys(pairs))
    if not pairs: pairs=["EUR/USD"]
    pair=st.selectbox("Par principal",pairs)
    period=st.selectbox("Histórico",["730d","365d","180d"],index=0)
    refresh=st.button("Atualizar fontes",use_container_width=True)
    st.caption("Cotações históricas indicativas: Yahoo Finance. Notícias/calendário: Finnhub com chave opcional.")
    st.caption("Configure FINNHUB_API_KEY em Streamlit → App settings → Secrets.")

@st.cache_data(ttl=300,show_spinner=False)
def market(pair,period): return get_forex_history(pair,period=period,interval="1h")
@st.cache_data(ttl=900,show_spinner=False)
def news_data(): return get_forex_news()
@st.cache_data(ttl=1800,show_spinner=False)
def calendar_data(): return get_economic_calendar()
if refresh:
    market.clear(); news_data.clear(); calendar_data.clear()

if "paper_book" not in st.session_state: st.session_state.paper_book=[]
if "paper_last_candle" not in st.session_state: st.session_state.paper_last_candle={}

tab1,tab2,tab3,tab4=st.tabs(["Painel de mercado","Notícias e eventos","Paper trading","Metodologia e qualidade"])
try:
    with st.spinner("Coletando cotações e calculando modelos..."):
        raw=market(pair,period)
    if len(raw)<250: st.error("Dados insuficientes para análise."); st.stop()
    last=raw.iloc[-1]
    with tab1:
        st.subheader(pair)
        a,b,c,d=st.columns(4)
        a.metric("Último preço",f"{last.close:.5f}")
        b.metric("Variação 24h",f"{(last.close/raw.close.iloc[-25]-1)*100:+.2f}%")
        c.metric("Candles",f"{len(raw):,}")
        d.metric("Última atualização",last.time.strftime("%d/%m %H:%M UTC"))
        fig=go.Figure(go.Candlestick(x=raw.time,open=raw.open,high=raw.high,low=raw.low,close=raw.close,name=pair))
        fig.update_layout(height=420,xaxis_rangeslider_visible=False,template="plotly_dark")
        st.plotly_chart(fig,use_container_width=True)
        st.subheader("Confluência multi-timeframe")
        trends=timeframe_trends(raw)
        cols=st.columns(4)
        for col,(tf,value) in zip(cols,trends.items()): col.metric(tf,value)
        st.subheader("Ensemble de modelos")
        results={}
        cols=st.columns(4)
        for col,(label,hours) in zip(cols,HORIZONS.items()):
            try:
                result=train_predict(raw,hours); results[label]=result
                col.metric(f"Prob. alta · {label}",f"{result['prob_up']*100:.1f}%")
                col.metric("Prob. baixa",f"{result['prob_down']*100:.1f}%")
                col.caption(f"Teste: {result['metrics']['test_samples']} | Brier: {result['metrics']['brier']:.3f}")
            except Exception as e: col.warning(f"{label}: {e}")
        st.subheader("Leitura operacional")
        r=results.get("24h")
        if r:
            aligned=sum(1 for v in trends.values() if v=="ALTA") if r["prob_up"]>=.5 else sum(1 for v in trends.values() if v=="BAIXA")
            confidence=max(r["prob_up"],r["prob_down"])
            if confidence>=.65 and aligned>=2:
                st.success(f"Viés { 'COMPRA' if r['prob_up']>=.5 else 'VENDA' } com confluência parcial ({aligned}/4 períodos). Isso ainda é sinal experimental, não ordem.")
            else: st.info("SEM OPERAÇÃO: confiança/confluência insuficiente. Aguardar confirmação.")
            st.write("Principais variáveis do modelo:")
            st.bar_chart(r["features"])
        else: st.info("Sem previsão válida para 24h.")
    with tab2:
        st.subheader("Notícias Forex")
        n,notice=news_data(); st.caption(notice)
        if n.empty: st.info("Notícias indisponíveis. Configure a chave Finnhub gratuita para ativar.")
        else:
            mean=float(n.sentiment.mean())
            st.metric("Sentimento médio lexical das notícias",f"{mean:+.3f}")
            st.dataframe(n[["published","source","headline","sentiment","url"]].head(30),use_container_width=True,hide_index=True)
        st.subheader("Calendário econômico — próximos 7 dias")
        cal,cal_note=calendar_data(); st.caption(cal_note)
        if cal.empty: st.info("Calendário indisponível sem chave Finnhub ou quando a API não retornar eventos.")
        else: st.dataframe(cal,use_container_width=True,hide_index=True)
    with tab3:
        st.subheader("Simulador automático (paper trading)")
        st.write("Sinais avaliados no fechamento de cada candle carregado. Posições simuladas usam ATR para stop e alvo 2R.")
        enabled=st.toggle("Ativar geração de novas posições simuladas",value=True)
        threshold=st.slider("Probabilidade mínima",0.55,0.85,0.68,0.01)
        r=results.get("24h")
        key=f"{pair}:{last.time.isoformat()}"
        open_trade=any(t["pair"]==pair and t["status"]=="ABERTA" for t in st.session_state.paper_book)
        if enabled and r and st.session_state.paper_last_candle.get(pair)!=key and not open_trade:
            direction="COMPRA" if r["prob_up"]>=threshold else ("VENDA" if r["prob_down"]>=threshold else None)
            if direction:
                entry=float(last.close); risk=max(float(r["atr"])*1.5,entry*.0008)
                st.session_state.paper_book.insert(0,{"pair":pair,"lado":direction,"entrada":entry,
                    "stop":entry-risk if direction=="COMPRA" else entry+risk,
                    "alvo":entry+2*risk if direction=="COMPRA" else entry-2*risk,
                    "probabilidade":max(r["prob_up"],r["prob_down"]),"abertura_utc":last.time.isoformat(),"status":"ABERTA"})
            st.session_state.paper_last_candle[pair]=key
        for t in st.session_state.paper_book:
            if t["pair"]!=pair or t["status"]!="ABERTA": continue
            px=float(last.close)
            stop_hit=px<=t["stop"] if t["lado"]=="COMPRA" else px>=t["stop"]
            target_hit=px>=t["alvo"] if t["lado"]=="COMPRA" else px<=t["alvo"]
            if stop_hit or target_hit:
                t["status"]="STOP SIMULADO" if stop_hit else "ALVO SIMULADO"; t["saida"]=px
            t["preco_atual"]=px
        rows=[t for t in st.session_state.paper_book if t["pair"]==pair]
        if rows: st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        else: st.info("Nenhuma posição simulada aberta/fechada para este par.")
        if st.button("Zerar livro simulado deste par"):
            st.session_state.paper_book=[t for t in st.session_state.paper_book if t["pair"]!=pair]
            st.session_state.paper_last_candle.pop(pair,None); st.rerun()
        if st.session_state.paper_book:
            st.download_button("Exportar livro paper CSV",pd.DataFrame(st.session_state.paper_book).to_csv(index=False).encode(), "aave_forex_paper.csv","text/csv")
    with tab4:
        st.subheader("Como o motor decide")
        st.markdown("""
- Ensemble de Random Forest, Extra Trees e Gradient Boosting.
- Horizontes separados: 1h, 24h, 7d e 30d.
- Indicadores de momentum, tendência, volatilidade, ATR e calendário temporal.
- Validação cronológica com purge para reduzir vazamento por sobreposição dos rótulos.
- Métricas de acurácia balanceada e Brier score; desempenho passado não garante desempenho futuro.
- Confluência em 1h, 4h, diário e semanal.
        """)
        st.warning("Limitações atuais: Yahoo Finance não é feed executável de corretora; volume spot Forex não é volume consolidado; sentimento VADER é lexical e não entende plenamente contexto/ironia; calendário/notícias exigem chave Finnhub; custos e spreads reais ainda não são modelados; paper trading fica na sessão e não é persistente.")
except Exception as e:
    st.error(f"Falha ao carregar dados: {e}")
    st.info("Verifique a disponibilidade do provedor e tente novamente.")

st.divider()
st.warning("Uso experimental e educacional. Não é recomendação de investimento. Nenhuma ordem real é executada. Não armazene credenciais da corretora no código. Antes de qualquer uso com dinheiro real, exigir backtest walk-forward, spread/slippage/swaps, teste prolongado e validação independente.")
