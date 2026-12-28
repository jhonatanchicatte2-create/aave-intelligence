# AAVE Intelligence — Forex Intelligence (experimental)

Plataforma experimental de pesquisa Forex com pares configuráveis, dados de mercado, ensemble de ML, notícias, calendário econômico e paper trading. Não envia ordens reais.

## Recursos
- Pares personalizados no formato EUR/USD, GBP/USD, USD/JPY.
- Cotações e candles horários indicativos via Yahoo Finance/yfinance.
- Indicadores e tendências em 1h, 4h, diário e semanal.
- Ensemble de Random Forest, Extra Trees e Gradient Boosting.
- Horizontes 1h, 24h, 7 dias e 30 dias.
- Validação cronológica com purge, balanced accuracy e Brier score.
- Notícias Forex e calendário econômico Finnhub (chave opcional).
- Sentimento lexical VADER, explicitamente não apresentado como análise semântica profunda.
- Paper trading com ATR, stop e alvo 2R, sem ordens reais.

## Configuração de notícias e calendário
Crie uma chave gratuita na Finnhub: https://finnhub.io/
No Streamlit Community Cloud, abra App settings → Secrets e adicione:
```toml
FINNHUB_API_KEY = "sua_chave"
```
Não publique a chave no GitHub. Sem a chave, o painel continua com cotações e análise técnica, mas notícias/calendário ficam desabilitados.

## Dados e limitações
Yahoo Finance é uma fonte pública indicativa, não um feed de execução da corretora. Cobertura, atraso, intervalo e histórico podem variar. Volume Forex é fragmentado/OTC e não representa volume global consolidado. Finnhub requer API key e possui limites de uso. Consulte os termos dos provedores.

## Paper trading
O simulador usa sinal de 24h, limiar configurável e stop/alvo derivados de ATR. A avaliação ocorre apenas quando o painel atualiza e recebe candles; não é tick-a-tick. O livro atual é mantido em sessão Streamlit e pode se perder em reinicializações. Não inclui spread, comissão, swap, slippage, execução intrabar nem dimensionamento avançado de posição.

## Próximas etapas críticas
1. Selecionar a corretora e integrar API oficial somente leitura para cotações/spread.
2. Persistir o livro paper e os candles num banco durável.
3. Adicionar notícias macro com deduplicação, relevância por moeda e classificação contextual.
4. Adicionar calendário de bancos centrais, juros, inflação, emprego e dados oficiais (FRED/ECB/BoE/BoJ).
5. Backtest walk-forward com custos reais, métricas de drawdown, profit factor e estabilidade por par/regime.
6. Alertas automáticos e agendamento de coleta.

## Segurança e risco
Nunca enviar credenciais, tokens privados ou chaves de trade ao repositório. Não ativar execução automática real. Probabilidades são estimativas, não garantias; acurácia isolada não comprova rentabilidade.
