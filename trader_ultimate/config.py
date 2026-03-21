"""
config.py — Configuración central del Ultimate Trader
======================================================
Todos los hiperparámetros, API keys y tickers en un solo lugar.
Edita este archivo antes de correr main.py.
"""

import os
import torch

# ─────────────────────────────────────────────────────────
# API KEYS — pon las tuyas aquí o en variables de entorno
# ─────────────────────────────────────────────────────────
FRED_API_KEY = os.getenv("FRED_API_KEY", "46fc26c3c33f1b22d67b211eab065d83")
# Consigue tu key gratis en: https://fred.stlouisfed.org/docs/api/api_key.html

# ─────────────────────────────────────────────────────────
# REPRODUCIBILIDAD
# ─────────────────────────────────────────────────────────
SEED = 42

# ─────────────────────────────────────────────────────────
# DATOS
# ─────────────────────────────────────────────────────────
HIST_PERIOD_DAILY  = "10y"     # histórico diario para entrenamiento
HIST_PERIOD_HOURLY = "2y"      # histórico horario (features micro-escala)
INTERVAL_DAILY     = "1d"
INTERVAL_HOURLY    = "1h"

# Ventana de entrada (días hacia atrás que ve el modelo)
WINDOW  = 60

# Horizonte de predicción (días hacia adelante para etiquetar BUY/SELL)
HORIZON = 12

# Umbral de movimiento para considerar BUY o SELL (3%)
THRESHOLD = 0.03

# Gap de embargo entre train y test para evitar data leakage
# Debe ser >= HORIZON para que no haya solapamiento de etiquetas
EMBARGO_GAP = HORIZON + 2

# Número de folds para TimeSeriesSplit
N_FOLDS = 5

# ─────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────
# TICKERS
# ─────────────────────────────────────────────────────────

# Tickers para el análisis de portafolio final
SP500_TICKERS = [
    "AAPL", "MSFT", "NVDA", "META", "GOOG", "TSLA", "AMD",
    # "AVGO", "NFLX", "INTC", "CRM",  "ADBE", "PYPL", "CSCO", "ORCL",
    # "QCOM", "TXN",  "AMAT", "MU",   "SHOP", "UBER", "ABNB",
]

# Tickers para entrenamiento — máxima diversidad sectorial
TRAINING_TICKERS = [
    # Mercado general
    "SPY", "QQQ", #"IWM", "DIA",
    # Tech mega-cap
    "AAPL", "MSFT", "NVDA", #"GOOG", "META", "TSLA", "AMD", "AVGO",
    # Financiero
    "JPM", #"BAC", "GS", "WFC",
    # Salud
    "JNJ", #"UNH", "PFE", "ABBV",
    # Energía
    "XOM", #"CVX",
    # Consumo defensivo
    "KO", #"PEP", "WMT", "PG",
    # Industrial
    "CAT", #"HON",
    # Commodities ETF
    "GLD", #"SLV",
]

# Fondos institucionales SEC 13F a trackear
INSTITUTIONAL_FUNDS = {
    "Berkshire": "0001067983",
    "Blackrock": "0001364742",
    "Vanguard":  "0000102909",
}

# ─────────────────────────────────────────────────────────
# HIPERPARÁMETROS — TFT
# ─────────────────────────────────────────────────────────
TFT_EPOCHS          = 50
TFT_BATCH_SIZE      = 256
TFT_LR              = 3e-4
TFT_WEIGHT_DECAY    = 1e-4
TFT_DROPOUT         = 0.2
TFT_D_MODEL         = 128
TFT_N_HEADS         = 4
TFT_N_LAYERS        = 3
TFT_LSTM_LAYERS     = 2
EARLY_STOP_PATIENCE = 8

# ─────────────────────────────────────────────────────────
# HIPERPARÁMETROS — TCN
# ─────────────────────────────────────────────────────────
TCN_EPOCHS       = 40
TCN_BATCH_SIZE   = 256
TCN_LR           = 1e-3
TCN_CHANNELS     = [64, 128, 128, 64]
TCN_KERNEL_SIZE  = 3
TCN_DROPOUT      = 0.2

# ─────────────────────────────────────────────────────────
# HIPERPARÁMETROS — XGBoost
# ─────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     500,
    "max_depth":        5,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "use_label_encoder": False,
    "eval_metric":      "mlogloss",
    "random_state":     42,
}

# ─────────────────────────────────────────────────────────
# HIPERPARÁMETROS — HMM
# ─────────────────────────────────────────────────────────
HMM_N_STATES    = 3    # bull, bear, lateral
HMM_N_ITER      = 200
HMM_COVARIANCE  = "full"

# ─────────────────────────────────────────────────────────
# HIPERPARÁMETROS — PPO (live agent)
# ─────────────────────────────────────────────────────────
PPO_LR              = 3e-4
PPO_GAMMA           = 0.99
PPO_LAMBDA          = 0.95
PPO_CLIP_EPS        = 0.2
PPO_ENTROPY_COEF    = 0.01
PPO_VALUE_COEF      = 0.5
PPO_UPDATE_STEPS    = 64
PPO_UPDATE_EPOCHS   = 4
PPO_MAX_GRAD_NORM   = 0.5

# ─────────────────────────────────────────────────────────
# GESTIÓN DE RIESGO
# ─────────────────────────────────────────────────────────
INITIAL_BUDGET       = 10_000.0
TRANSACTION_COST     = 0.0005   # 0.05% por operación
SLIPPAGE             = 0.0005

KELLY_FRACTION       = 0.25     # Kelly fraccionado (conservador)
KELLY_MAX_POSITION   = 0.40     # máximo 40% en un solo ticker
MC_SIMULATIONS       = 10_000
VAR_CONFIDENCE       = 0.95
ATR_STOP_MULTIPLIER  = 2.0      # stop-loss = 2 × ATR
CIRCUIT_BREAKER_DD   = 0.15     # pausa si drawdown supera 15%
MAX_CORRELATION      = 0.85     # no incluir tickers con corr > 0.85
SIGNAL_COOLDOWN_DAYS = 3        # días mínimos entre señales opuestas

# Threshold dinámico de señal
BASE_SIGNAL_THRESHOLD     = 0.55   # prob mínima para BUY/SELL en vol normal
HIGH_VOL_THRESHOLD_BONUS  = 0.08   # sube el threshold cuando VIX > 25
HIGH_VIX_LEVEL            = 25.0

# ─────────────────────────────────────────────────────────
# CHECKPOINTS
# ─────────────────────────────────────────────────────────
CHECKPOINT_DIR = "checkpoints"

# ─────────────────────────────────────────────────────────
# PORTAFOLIO
# ─────────────────────────────────────────────────────────
TOP_N_TICKERS    = 6      # tickers en el portafolio final
HORIZON_DAYS     = 30     # días de proyección para el dashboard
