# AAVE Intelligence — Forex Radar (experimental)
Painel de análise Forex com ranking automático de pares, ensemble de ML, níveis condicionais de entrada/saída, notícias e paper trading. Não executa ordens reais.

## Recursos
- Pares personalizáveis e ranking automático.
- Ensemble Random Forest, Extra Trees e Gradient Boosting.
- Horizontes de 1, 24, 168 e 720 candles horários (tempo de mercado; fins de semana/feriados não contam); tendências 1h/4h/diário/semanal.
- Entrada por rompimento confirmado, stop baseado em ATR e alvos 2R/3R.
- Notícias e calendário Finnhub (chave opcional).
- Paper trading com rompimento confirmado no fechamento, stop/alvos, expiração de gatilho e resultado bruto/líquido em múltiplos de risco (R).
- Custos estimados configuráveis de spread, slippage, comissão e swap no paper trading.
- Bloqueio de novos sinais em janela de eventos econômicos de alto impacto quando país/moeda é reconhecido no calendário Finnhub.
- Histórico do paper trading salvo em SQLite no disco local (`data/paper_trading.db`, ignorado pelo Git).
- Validação cronológica com purge dos rótulos cujo horizonte futuro cruza o início do conjunto de teste.
- Diagnóstico walk-forward expansivo para avaliar previsões em janelas fora da amostra, com custos estimados e métricas líquidas.
- Candles horários ainda em formação são excluídos da análise.

## Ativar notícias
Obtenha uma chave em https://finnhub.io/ e configure no Streamlit Community Cloud em App settings → Secrets como FINNHUB_API_KEY = "sua_chave". Nunca publique a chave no GitHub.

## Fontes e limitações
Cotações indicativas via Yahoo Finance/yfinance; notícias e calendário via Finnhub. Forex é OTC; preços e spreads variam entre corretoras. Cotações públicas podem atrasar. O ranking não garante vantagem estatística. A validação não substitui backtest walk-forward completo. Os custos do simulador são estimativas manuais, não cotações de corretora; valores reais de spread, comissão, swap e slippage ainda precisam ser obtidos de uma fonte de execução. O filtro de eventos só reconhece países mapeados e depende da disponibilidade/qualidade do calendário Finnhub; sem calendário válido, novos sinais ficam bloqueados. O walk-forward atual é um diagnóstico direcional: não simula gatilho de rompimento, stop, alvos ou ordem intrabar. Portanto, seus resultados não equivalem ao desempenho da estratégia operacional completa. SQLite persiste em disco local; ambientes gratuitos com disco efêmero podem perder o histórico ao reiniciar ou redeployar. O simulador usa OHLC horário e regras conservadoras, mas não reproduz a ordem intrabar real nem a execução de uma corretora.

## Segurança
Sem execução de ordens reais. Não inserir credenciais de corretora no repositório. Probabilidades e níveis são estimativas experimentais, não recomendações ou garantias.
