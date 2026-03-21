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
│    
└── wandb_tracker.py  

# 1. Instalar dependencias
pip install -r requirements.txt
pip install wandb tqdm -q

# Login (solo la primera vez)
import wandb
wandb.login()
<!-- API KEY: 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 -->

# Instalar PyTorch con CUDA (ajusta la versión cu121 a tu CUDA):
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2. Poner tu FRED API key en config.py (línea 14)
# o como variable de entorno:
export FRED_API_KEY="tu_key_aqui" #46fc26c3c33f1b22d67b211eab065d83

# 3. Entrenar y ver el dashboard
python main.py --investment 10000 --horizon 30

python main.py --wandb-project ultimate-trader --run-name "run-01-5tickers"

!python main.py --wandb-project ultimate-trader --run-name "run-01-5tickers" --investment 10000 --horizon 30


# Para correr SIN W&B:
!python main.py --no-wandb

# 4. Live trading con PPO online en un ticker específico
python main.py --live NVDA