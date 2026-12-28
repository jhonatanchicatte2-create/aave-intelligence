# AAVE Intelligence — V1.0

Protótipo gratuito para análise do token AAVE, com quatro horizontes: 1h, 24h, 7d e 30d.

## O que esta versão faz
- Busca candles horários públicos AAVEUSDT, BTCUSDT e ETHUSDT na Binance.
- Calcula indicadores técnicos e variáveis de contexto.
- Treina um Random Forest separado para cada horizonte.
- Mostra probabilidades estimadas de alta/baixa, cenário estatístico e métricas de teste temporal.
- Consulta TVL agregado da Aave via DefiLlama quando disponível.
- Permite baixar os dados coletados em CSV.

## Requisitos
- Windows 10/11, macOS ou Linux
- Python 3.10 ou superior
- Internet

## Instalação no Windows
1. Extraia o ZIP em uma pasta.
2. Instale Python 3.10+ se ainda não tiver.
3. Dê duplo clique em `run_windows.bat`.
4. O navegador abrirá o painel Streamlit.

Alternativa pelo terminal:
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Fontes
- Binance Spot public klines: https://api.binance.com/api/v3/klines
- DefiLlama protocol endpoint: https://api.llama.fi/protocol/aave
- Documentação CoinGecko para futura integração de histórico/fundamentos: https://docs.coingecko.com/

## Limitações importantes da V1
- O endpoint público de candles da Binance fornece até 1.000 candles por consulta. Isso limita bastante o treinamento dos horizontes de 7 e 30 dias.
- Para 30 dias, há poucas amostras independentes após criar o alvo futuro; a previsão pode não ser disponibilizada por falta de dados.
- A validação é cronológica, mas ainda não é um backtest de estratégia completo e não inclui taxas, spread, slippage ou gestão de risco.
- O modelo não se atualiza sozinho em segundo plano. A atualização ocorre quando o painel consulta novamente os dados.
- O sentimento de notícias, governança e métricas on-chain detalhadas ficam para as próximas versões.
- A aplicação não executa compras ou vendas.

## Próximas melhorias
1. Histórico mais longo e granularidade adequada para cada horizonte.
2. Backtesting walk-forward com custos e benchmark.
3. Calibração de probabilidades e comparação com modelos baseline.
4. Coleta de notícias e classificação de sentimento com fontes citadas.
5. Alertas e agendamento de coleta.
6. Persistência de previsões para acompanhar taxa de acerto real.

## Segurança
Nunca coloque seed phrase, chave privada ou credenciais de exchange neste projeto.
