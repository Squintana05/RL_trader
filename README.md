# RLE_trader

## File structure
trader_ultimate/
├── config.py                 # API keys, hiperparámetros, tickers
├── data/
│   ├── __init__.py
│   ├── downloader.py         # yfinance + FRED + FinBERT + SEC 13F
│   ├── features.py           # feature engineering multi-escala
│   └── dataset.py            # MarketDataset + TimeSeriesSplit con embargo
├── models/
│   ├── __init__.py
│   ├── tft.py                # Temporal Fusion Transformer completo
│   ├── tcn.py                # Temporal Convolutional Network
│   ├── xgboost_model.py      # XGBoost + SHAP
│   ├── hmm.py                # Hidden Markov Model de régimen
│   └── ensemble.py           # Meta-learner + Platt scaling
├── risk/
│   ├── __init__.py
│   ├── portfolio.py          # HRP (Hierarchical Risk Parity)
│   └── sizing.py             # Kelly fraccionado + Monte Carlo + stop-loss
├── live/
│   ├── __init__.py
│   └── ppo_agent.py          # PPO online para timing y sizing live
└── main.py                   # Entry point: train → signal → portfolio → dashboard
