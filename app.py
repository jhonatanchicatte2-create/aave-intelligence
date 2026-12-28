import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from aave_ai.market_data import get_market_bundle, get_aave_protocol_tvl
from aave_ai.model import HORIZONS, train_and_predict
from aave_ai.features import build_features

st.set_page_config(page_title="AAVE Intelligence", page_icon="🧠", layout="wide")
st.title("🧠 AAVE Intelligence")
st.caption("Pesquisa experimental de mercado • Somente análise e simulação • Sem execução de ordens")

with st.sidebar:
    st.header("Configurações")
    refresh = st.button("🔄 Atualizar dados", use_container_width=True)
    st.caption("Fonte principal: candles públicos AAVEUSDT, BTCUSDT e ETHUSDT da Binance.")
    st.caption("Atualize manualmente para buscar os dados mais recentes.")

@st.cache_data(ttl=300, show_spinner=False)
def load_data():
    return get_market_bundle()

if refresh:
    load_data.clear()

try:
    with st.spinner("Coletando dados de mercado..."):
        raw = load_data()
    last = raw.iloc[-1]
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("AAVE / USDT", f"${last.close:,.4f}")
    c2.metric("Variação 24h", f"{(last.close/raw.close.iloc[-25]-1)*100:+.2f}%")
    c3.metric("Volume da última hora", f"{last.volume:,.0f} AAVE")
    c4.metric("Candles disponíveis", f"{len(raw):,}")

    st.subheader("Histórico de preço")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=raw.time, open=raw.open, high=raw.high, low=raw.low, close=raw.close, name="AAVE"))
    fig.update_layout(height=430, xaxis_rangeslider_visible=False, template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Previsões por horizonte")
    cols = st.columns(4)
    results = {}
    for col, (name, hours) in zip(cols, HORIZONS.items()):
        with col:
            try:
                with st.spinner(f"Treinando {name}..."):
                    result = train_and_predict(raw, hours)
                results[name] = result
                col.metric("Probabilidade de alta", f"{result['prob_up']*100:.1f}%")
                col.metric("Probabilidade de queda", f"{result['prob_down']*100:.1f}%")
                col.write(f"Cenário estatístico: **${result['scenario_price']:,.4f}**")
                if result["prob_up"] >= 0.60:
                    col.success("Viés estatístico de alta")
                elif result["prob_up"] <= 0.40:
                    col.error("Viés estatístico de baixa")
                else:
                    col.info("Sinal inconclusivo")
                col.caption(f"Acurácia teste temporal: {result['metrics']['accuracy']*100:.1f}% • {result['metrics']['test_samples']} amostras")
            except Exception as e:
                col.warning(str(e))

    st.subheader("Indicadores técnicos")
    f = build_features(raw).iloc[-1]
    a,b,c,d = st.columns(4)
    a.metric("RSI 14", f"{f.rsi_14:.1f}" if pd.notna(f.rsi_14) else "N/D")
    b.metric("MACD normalizado", f"{f.macd:.4f}" if pd.notna(f.macd) else "N/D")
    c.metric("Retorno 24h", f"{f.ret_24h*100:+.2f}%" if pd.notna(f.ret_24h) else "N/D")
    d.metric("Volatilidade 24h", f"{f.volatility_24*100:.2f}%" if pd.notna(f.volatility_24) else "N/D")

    if results:
        st.subheader("O que mais influenciou os modelos")
        horizon_choice = st.selectbox("Horizonte", list(results.keys()))
        imp = results[horizon_choice]["feature_importance"].sort_values()
        st.bar_chart(imp)

    st.subheader("Fundamentos do protocolo Aave")
    try:
        tvl = get_aave_protocol_tvl()
        if tvl.get("latest_tvl"):
            st.metric("TVL agregado informado pela DefiLlama", f"${tvl['latest_tvl']:,.0f}")
        else:
            st.info("TVL indisponível nesta consulta.")
    except Exception:
        st.info("Dados fundamentais temporariamente indisponíveis. As previsões de preço continuam separadas.")

    st.subheader("Dados brutos")
    st.dataframe(raw.tail(30), use_container_width=True, hide_index=True)
    st.download_button("Baixar histórico CSV", raw.to_csv(index=False).encode("utf-8"), "aave_market_data.csv", "text/csv")

except Exception as e:
    st.error(f"Não foi possível carregar os dados: {e}")
    st.info("Verifique sua conexão. A API pública da exchange pode sofrer indisponibilidade ou limitação temporária.")

st.divider()
st.warning(
    "AVISO: protótipo experimental. As probabilidades são estimativas de um modelo treinado em uma amostra limitada, "
    "não são probabilidades calibradas nem recomendações financeiras. O teste temporal apresentado é simplificado e "
    "não inclui custos, slippage ou execução real. Não conecte carteiras nem chaves privadas."
)
