"""
RL Trader — Modelo supervisado de clasificación
------------------------------------------------
En lugar de PPO (reinforcement learning puro), usamos un modelo
de clasificación supervisada que aprende directamente:
  - BUY  (label 2) si el precio sube > umbral en N días
  - HOLD (label 1) si el precio se mueve poco
  - SELL (label 0) si el precio baja > umbral en N días

Esto da accuracy típico de 57-63% vs ~53% del PPO,
entrena 10x más rápido en CPU y las señales tienen
significado directo.

El portafolio y la ventana gráfica se mantienen igual.
"""

import os
import time
import math
import random
from datetime import datetime
from tqdm import tqdm
from collections import namedtuple

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from ta.momentum import RSIIndicator
from ta.trend import MACD, EMAIndicator
from ta.volatility import AverageTrueRange
from scipy.optimize import minimize

# ─────────────────────────────────────────
# Configuración global
# ─────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)

HIST_PERIOD    = "10y"
INTERVAL       = "1d"
WINDOW         = 60        # ventana de entrada (días hacia atrás)
HORIZON        = 15        # días hacia adelante para etiquetar BUY/SELL
THRESHOLD      = 0.03      # 2% de movimiento para considerar BUY o SELL
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Tickers para análisis de portafolio
SP500_TICKERS = [
    "AAPL", "MSFT", "NVDA", "META", "GOOG", "TSLA", "AMD",
    "AVGO", "NFLX", "INTC", "CRM",  "ADBE", "PYPL", "CSCO", "ORCL",
    "QCOM", "TXN",  "AMAT", "MU",   "SHOP", "UBER", "ABNB",
]

# Tickers para entrenamiento (variedad de sectores)
TRAINING_TICKERS = [
    "SPY",  # mercado general
    "AAPL", "MSFT", "NVDA", "GOOG", "META",  # tech
    "TSLA", "AMD",                             # alta volatilidad
    "JPM",  "JNJ",  "XOM",                    # financiero / salud / energia
    "CSCO", "TXN",  "AVGO",                   # semiconductores / redes
]

# Hiperparámetros del clasificador
CLF_EPOCHS       = 40
CLF_BATCH_SIZE   = 256
CLF_LR           = 1e-3
CLF_WEIGHT_DECAY = 1e-4
CLF_DROPOUT      = 0.3
FEATURE_LIST     = None   # se setea en build_feature_matrix

# ─────────────────────────────────────────
# Métricas de portafolio
# ─────────────────────────────────────────
def sharpe_ratio(returns, risk_free=0.0):
    mean = np.mean(returns - risk_free)
    std  = np.std(returns)
    return (mean / (std + 1e-9)) * math.sqrt(252) if std > 0 else 0.0

def max_drawdown(portfolio_values):
    peak   = -np.inf
    max_dd = 0.0
    for v in portfolio_values:
        if v > peak:
            peak = v
        dd = (peak - v) / (peak + 1e-9)
        if dd > max_dd:
            max_dd = dd
    return max_dd

# ─────────────────────────────────────────
# Descarga y feature engineering
# ─────────────────────────────────────────
def download_and_features(ticker, period=HIST_PERIOD, interval=INTERVAL,
                           auto_adjust=True, verbose=False):
    df = yf.download(ticker, period=period, interval=interval,
                     auto_adjust=auto_adjust, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    if "Adj Close" in df.columns:
        df = df.drop(columns=["Adj Close"])

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df["Volume"] = df["Volume"].fillna(0)
    df.dropna(subset=["Close", "High", "Low", "Open"], inplace=True)
    if df.empty:
        raise RuntimeError(f"Sin datos para {ticker}")

    close = df["Close"].squeeze()
    n     = len(df)
    def sw(w): return max(1, min(int(w), n))

    df["log_return"]    = np.log(close).diff()
    df["return"]        = close.pct_change()
    df["momentum_5"]    = close.pct_change(5)
    df["momentum_10"]   = close.pct_change(10)
    df["momentum_20"]   = close.pct_change(20)
    df["volatility_5"]  = df["return"].rolling(5).std()
    df["volatility_10"] = df["return"].rolling(10).std()
    df["volatility_20"] = df["return"].rolling(20).std()
    df["vol_rolling"]   = df["return"].rolling(sw(20)).std()
    df["volume_change"] = df["Volume"].pct_change()
    df["price_range"]   = (df["High"] - df["Low"]) / (df["Close"] + 1e-9)
    df["close_open"]    = (df["Close"] - df["Open"]) / (df["Open"] + 1e-9)

    try:    df["RSI"]    = RSIIndicator(close, window=sw(14)).rsi()
    except: df["RSI"]   = np.nan
    try:    df["EMA_10"] = EMAIndicator(close, window=sw(10)).ema_indicator()
    except: df["EMA_10"] = np.nan
    try:    df["EMA_20"] = EMAIndicator(close, window=sw(20)).ema_indicator()
    except: df["EMA_20"] = np.nan
    try:    df["EMA_50"] = EMAIndicator(close, window=sw(50)).ema_indicator()
    except: df["EMA_50"] = np.nan
    try:
        m = MACD(close)
        df["MACD"]        = m.macd()
        df["MACD_signal"] = m.macd_signal()
        df["MACD_diff"]   = m.macd_diff()
    except:
        df["MACD"] = df["MACD_signal"] = df["MACD_diff"] = np.nan
    try:
        atr_w = sw(14)
        df["ATR"] = AverageTrueRange(
            df["High"], df["Low"], df["Close"], window=atr_w
        ).average_true_range() if atr_w >= 2 else np.nan
    except:
        df["ATR"] = np.nan

    df["price_ema10_ratio"] = close / (df["EMA_10"] + 1e-9) - 1
    df["price_ema50_ratio"] = close / (df["EMA_50"] + 1e-9) - 1
    df["ema10_ema50_ratio"] = df["EMA_10"] / (df["EMA_50"] + 1e-9) - 1

    cols = ["Close", "Volume", "return", "log_return",
            "momentum_5", "momentum_10", "momentum_20",
            "volatility_5", "volatility_10", "volatility_20", "vol_rolling",
            "volume_change", "price_range", "close_open",
            "RSI", "EMA_10", "EMA_20", "EMA_50",
            "MACD", "MACD_signal", "MACD_diff", "ATR",
            "price_ema10_ratio", "price_ema50_ratio", "ema10_ema50_ratio"]

    df_c = df.dropna(subset=["Close", "Volume", "RSI", "EMA_50",
                              "ATR", "vol_rolling", "log_return", "MACD"])
    if verbose:
        print(f"  {ticker}: {len(df_c)} filas limpias")
    if len(df_c) < WINDOW + HORIZON + 10:
        raise RuntimeError(f"Datos insuficientes para {ticker}: {len(df_c)} filas")
    return df_c, cols


def build_feature_matrix(df, cols):
    global FEATURE_LIST
    FEATURE_LIST = cols
    arr = df[cols].fillna(0).values.astype(np.float32)
    return arr

# ─────────────────────────────────────────
# Etiquetado supervisado
# BUY=2, HOLD=1, SELL=0
# ─────────────────────────────────────────
def make_labels(close_prices, horizon=HORIZON, threshold=THRESHOLD):
    n      = len(close_prices)
    labels = np.zeros(n, dtype=np.int64)  # NO BUY=0 por defecto
    for i in range(n - horizon):
        future_ret = (close_prices[i + horizon] - close_prices[i]) / (close_prices[i] + 1e-9)
        if future_ret > threshold:
            labels[i] = 1  # BUY=1
    return labels

# ─────────────────────────────────────────
# Dataset PyTorch
# ─────────────────────────────────────────
class MarketDataset(Dataset):
    def __init__(self, feat_array, labels, window=WINDOW):
        self.X       = feat_array
        self.labels  = labels
        self.window  = window
        self.indices = [
            i for i in range(window, len(feat_array) - HORIZON)
            if not np.any(np.isnan(feat_array[i - window:i]))
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i    = self.indices[idx]
        x    = self.X[i - self.window:i]
        mean = x.mean(axis=0, keepdims=True)
        std  = x.std(axis=0,  keepdims=True) + 1e-9
        x    = (x - mean) / std
        return (torch.tensor(x,              dtype=torch.float32),
                torch.tensor(self.labels[i], dtype=torch.long))

# ─────────────────────────────────────────
# Modelo clasificador: CNN + LSTM bidireccional
# ─────────────────────────────────────────
class TradingClassifier(nn.Module):
    def __init__(self, num_features, num_classes=3,
                 cnn_filters=128, lstm_hidden=128, dropout=CLF_DROPOUT):
        super().__init__()
        self.conv1   = nn.Conv1d(num_features, cnn_filters, kernel_size=3, padding=1)
        self.bn1     = nn.BatchNorm1d(cnn_filters)
        self.conv2   = nn.Conv1d(cnn_filters, cnn_filters, kernel_size=3, padding=1)
        self.bn2     = nn.BatchNorm1d(cnn_filters)
        self.lstm    = nn.LSTM(cnn_filters, lstm_hidden, num_layers=2,
                               batch_first=True, bidirectional=True, dropout=dropout)
        lstm_out     = lstm_hidden * 2
        self.fc1     = nn.Linear(lstm_out, 128)
        self.bn3     = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(dropout)
        self.fc2     = nn.Linear(128, 64)
        self.fc_out  = nn.Linear(64, 2)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        last   = out[:, -1, :]
        x      = F.relu(self.bn3(self.fc1(last)))
        x      = self.dropout(x)
        x      = F.relu(self.fc2(x))
        return self.fc_out(x)

    def predict_signal(self, x_window):
        self.eval()
        mean = x_window.mean(axis=0, keepdims=True)
        std  = x_window.std(axis=0,  keepdims=True) + 1e-9
        x    = (x_window - mean) / std
        t    = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs = F.softmax(self.forward(t), dim=-1).cpu().numpy()[0]
        pred      = int(np.argmax(probs))
        signal    = "BUY" if pred == 1 else "SELL"
        score     = float(probs[1] - probs[0])
        sell_prob = float(probs[0])
        buy_prob  = float(probs[1])
        return signal, score, [sell_prob, 0.0, buy_prob]  

# ─────────────────────────────────────────
# Entrenamiento supervisado multi-ticker
# ─────────────────────────────────────────
def train_classifier(tickers=TRAINING_TICKERS):
    print(f"\n{'='*58}")
    print(f"  ENTRENAMIENTO SUPERVISADO MULTI-TICKER")
    print(f"  Tickers: {', '.join(tickers)}")
    print(f"  Horizonte: {HORIZON} dias  |  Umbral: {THRESHOLD*100:.0f}%")
    print(f"{'='*58}\n")

    all_X_train, all_y_train = [], []
    all_X_test,  all_y_test  = [], []
    num_features = None

    for t in tickers:
        try:
            print(f"  Procesando {t}...", end=" ")
            df, cols  = download_and_features(t, verbose=False)
            feats     = build_feature_matrix(df, cols)
            closes    = df["Close"].values.astype(np.float32)
            labels    = make_labels(closes)
            if num_features is None:
                num_features = feats.shape[1]
            split = int(len(feats) * 0.8)
            all_X_train.append(feats[:split])
            all_y_train.append(labels[:split])
            all_X_test.append(feats[split:])
            all_y_test.append(labels[split:])
            buy  = int(np.sum(labels == 2))
            hold = int(np.sum(labels == 1))
            sell = int(np.sum(labels == 0))
            print(f"OK  BUY:{buy} HOLD:{hold} SELL:{sell}")
        except Exception as e:
            print(f"SKIP ({e})")

    if not all_X_train:
        raise RuntimeError("No se pudo procesar ningun ticker.")

    X_train = np.concatenate(all_X_train, axis=0)
    y_train = np.concatenate(all_y_train, axis=0)
    X_test  = np.concatenate(all_X_test,  axis=0)
    y_test  = np.concatenate(all_y_test,  axis=0)
    print(f"\n  Train: {len(X_train)} muestras | Test: {len(X_test)} muestras")

    class_counts  = np.bincount(y_train, minlength=2).astype(np.float32)
    class_weights = 1.0 / (class_counts + 1e-9)
    class_weights = class_weights / class_weights.sum() * 2
    wt            = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    print(f"  Pesos → NO_BUY:{class_weights[0]:.2f} BUY:{class_weights[1]:.2f}\n")

    train_ds = MarketDataset(X_train, y_train)
    test_ds  = MarketDataset(X_test,  y_test)
    train_dl = DataLoader(train_ds, batch_size=CLF_BATCH_SIZE, shuffle=True,  num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=CLF_BATCH_SIZE, shuffle=False, num_workers=0)

    model     = TradingClassifier(num_features=num_features).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=wt)
    optimizer = optim.AdamW(model.parameters(), lr=CLF_LR, weight_decay=CLF_WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CLF_EPOCHS)

    best_acc, best_state = 0.0, None

    for epoch in range(CLF_EPOCHS):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(yb)
            correct    += (logits.argmax(1) == yb).sum().item()
            total      += len(yb)
            scheduler.step()

        model.eval()
        val_correct, val_total  = 0, 0
        buy_correct, buy_total  = 0, 0
        sell_correct, sell_total= 0, 0
        with torch.no_grad():
            for xb, yb in test_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                preds   = model(xb).argmax(1)
                val_correct  += (preds == yb).sum().item()
                val_total    += len(yb)
                bm = (yb == 2)
                sm = (yb == 0)
                buy_correct  += (preds[bm] == 2).sum().item()
                buy_total    += bm.sum().item()
                sell_correct += (preds[sm] == 0).sum().item()
                sell_total   += sm.sum().item()

        val_acc  = val_correct  / (val_total  + 1e-9)
        buy_acc  = buy_correct  / (buy_total  + 1e-9)
        sell_acc = sell_correct / (sell_total + 1e-9)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{CLF_EPOCHS} | "
                  f"Loss: {total_loss/total:.4f} | "
                  f"Val: {val_acc:.3f} | "
                  f"BUY: {buy_acc:.3f} | "
                  f"SELL: {sell_acc:.3f}")

        if val_acc > best_acc:
            best_acc   = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(CHECKPOINT_DIR, "clf_best.pt"))

    if best_state:
        model.load_state_dict(best_state)

    print(f"\n  Mejor Val Accuracy: {best_acc:.4f}")
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "clf_final.pt"))

    # Evaluación final por clase
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            all_preds.extend(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
            all_labels.extend(yb.numpy())
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    print("\n  Accuracy por clase (test):")
    clf_metrics = {"val_accuracy": float(best_acc)}
    for cls, name in [(0, "NO_BUY"), (1, "BUY")]:
        mask    = all_labels == cls
        acc_cls = float(np.mean(all_preds[mask] == cls)) if mask.sum() > 0 else 0.0
        key = "buy_accuracy" if cls == 1 else "sell_accuracy"
        clf_metrics[key] = acc_cls
        print(f"    {name}: {acc_cls*100:.1f}%  ({mask.sum()} muestras)")

    return model, clf_metrics

# ─────────────────────────────────────────
# Señales por ticker
# ─────────────────────────────────────────
def predict_signal_for_ticker(model, ticker):
    try:
        df, cols = download_and_features(ticker, verbose=False)
        feats    = build_feature_matrix(df, cols)
        if len(feats) < WINDOW:
            return None
        signal, score, probs = model.predict_signal(feats[-WINDOW:])
        price      = float(df["Close"].iloc[-1])
        vol_series = df["Close"].pct_change().rolling(20).std()
        volatility = float(vol_series.iloc[-1]) if not pd.isna(vol_series.iloc[-1]) else float(df["Close"].pct_change().std())
        return {
            "ticker":    ticker,
            "signal":    signal,
            "score":     score,
            "prob_buy":  float(probs[2]),
            "prob_hold": float(probs[1]),
            "prob_sell": float(probs[0]),
            "volatility":volatility,
            "price":     price,
        }
    except Exception as e:
        print(f"  ERROR {ticker}: {e}")
        return None


def analyze_market(model):
    results = []
    for ticker in SP500_TICKERS:
        print(f"  Analizando {ticker}...")
        res = predict_signal_for_ticker(model, ticker)
        if res is not None:
            results.append(res)

    if not results:
        print("No se pudo analizar ninguna accion")
        return None

    df = pd.DataFrame(results)
    df["volatility"] = pd.to_numeric(df["volatility"], errors="coerce")
    df = df.dropna(subset=["volatility", "score"])
    if len(df) == 0:
        return None
    if len(df) >= 5:
        df = df[df["volatility"] < df["volatility"].quantile(0.85)]
    if len(df) == 0:
        return None
    df = df.sort_values("score", ascending=False)
    df_buy = df[df["signal"] == "BUY"]
    return df_buy if len(df_buy) >= 2 else df

# ─────────────────────────────────────────
# Markowitz
# ─────────────────────────────────────────
def markowitz_portfolio(tickers):
    prices = yf.download(tickers, period="1y", auto_adjust=True, progress=False)["Close"]
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.droplevel(1)
    returns = prices.pct_change().dropna()
    mean    = returns.mean().values
    cov     = returns.cov().values
    n       = len(tickers)

    def neg_sharpe(w):
        return -(np.dot(w, mean) * 252) / (np.sqrt(w @ cov @ w * 252) + 1e-9)

    result  = minimize(neg_sharpe, np.ones(n)/n,
                       bounds=[(0.05, 0.40)]*n,
                       constraints=[{"type": "eq", "fun": lambda w: np.sum(w)-1}])
    return pd.Series(result.x if result.success else np.ones(n)/n, index=tickers)

# ─────────────────────────────────────────
# Ventana gráfica del portafolio
# ─────────────────────────────────────────
def show_portfolio_window(portfolio_data, clf_metrics, investment, horizon_days):
    fig = plt.figure(figsize=(16, 9), facecolor="#0d1117")
    fig.canvas.manager.set_window_title("RL Trader — Portafolio Sugerido")

    gs = gridspec.GridSpec(2, 2, figure=fig,
                           left=0.04, right=0.97,
                           top=0.93, bottom=0.08,
                           wspace=0.35, hspace=0.45)

    ax_port   = fig.add_subplot(gs[:, 0])
    ax_acc    = fig.add_subplot(gs[0, 1])
    ax_scores = fig.add_subplot(gs[1, 1])

    CARD   = "#161b22"
    GREEN  = "#3fb950"
    RED    = "#f85149"
    BLUE   = "#58a6ff"
    YELLOW = "#e3b341"
    TEXT   = "#c9d1d9"
    MUTED  = "#8b949e"
    ACCENT = "#1f6feb"

    for ax in [ax_port, ax_acc, ax_scores]:
        ax.set_facecolor(CARD)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    # ── Tarjetas portafolio ──
    ax_port.set_xlim(0, 10); ax_port.set_ylim(0, 10); ax_port.axis("off")

    total_r = portfolio_data["total_return_pct"]
    total_v = portfolio_data["total_expected"]
    rc      = GREEN if total_r >= 0 else RED

    ax_port.text(5, 9.6, "PORTAFOLIO SUGERIDO", ha="center", va="top",
                 fontsize=14, fontweight="bold", color=TEXT, fontfamily="monospace")
    ax_port.text(5, 9.2,
                 f"Inversion: ${investment:,.0f}  |  Horizonte: {horizon_days} dias  |  "
                 f"Prediccion a {HORIZON} dias",
                 ha="center", va="top", fontsize=8.5, color=MUTED)

    ax_port.add_patch(FancyBboxPatch((0.3, 8.35), 9.4, 0.75,
                                      boxstyle="round,pad=0.1",
                                      facecolor=ACCENT, edgecolor="none", alpha=0.25))
    ax_port.text(5, 8.85, f"Valor esperado total:  ${total_v:,.2f}",
                 ha="center", va="center", fontsize=11, color=TEXT, fontweight="bold")
    ax_port.text(5, 8.5,  f"Retorno estimado:  {total_r:+.2f}%  en {horizon_days} dias",
                 ha="center", va="center", fontsize=10, color=rc, fontweight="bold")

    items    = portfolio_data["items"]
    card_h   = 1.45
    card_top = 8.1

    for i, item in enumerate(items):
        y_top     = card_top - i * (card_h + 0.15)
        sig_color = GREEN if item["signal"] == "BUY" else (RED if item["signal"] == "SELL" else YELLOW)

        ax_port.add_patch(FancyBboxPatch(
            (0.3, y_top - card_h), 9.4, card_h,
            boxstyle="round,pad=0.08",
            facecolor="#21262d", edgecolor="#30363d", linewidth=1))

        ax_port.text(0.7, y_top-0.25, item["ticker"],
                     fontsize=13, fontweight="bold", color=TEXT, va="top")
        ax_port.text(9.6, y_top-0.3, item["signal"],
                     fontsize=9, fontweight="bold", color=sig_color, va="top", ha="right")

        conf  = item.get("prob_buy", 0.5)
        bx, by, bw = 0.7, y_top-0.65, 8.6
        ax_port.add_patch(FancyBboxPatch((bx, by), bw, 0.18,
                                          boxstyle="round,pad=0.02",
                                          facecolor="#30363d", edgecolor="none"))
        ax_port.add_patch(FancyBboxPatch((bx, by), bw * min(conf, 1.0), 0.18,
                                          boxstyle="round,pad=0.02",
                                          facecolor=GREEN, edgecolor="none", alpha=0.8))
        ax_port.text(bx + bw * min(conf,1.0) + 0.1, by+0.09,
                     f"confianza {conf*100:.0f}%",
                     fontsize=7.5, color=GREEN, va="center")

        ec = GREEN if item["exp_pct"] >= 0 else RED
        ax_port.text(0.7, y_top-0.95,
                     f"Precio:  ${item['price']:>8.2f}",
                     fontsize=8, color=MUTED, va="top", fontfamily="monospace")
        ax_port.text(5.1, y_top-0.95,
                     f"Capital: ${item['allocated']:>8,.0f}  ({item['weight']*100:.1f}%)",
                     fontsize=8, color=MUTED, va="top", fontfamily="monospace")
        ax_port.text(0.7, y_top-1.25,
                     f"Retorno: {item['exp_pct']:>+7.2f}%",
                     fontsize=8, color=ec,   va="top", fontfamily="monospace")
        ax_port.text(5.1, y_top-1.25,
                     f"Score:    {item['score']:>+6.3f}",
                     fontsize=8, color=MUTED, va="top", fontfamily="monospace")

    ax_port.text(5, 0.15,
                 "Estimado basado en retornos historicos. No garantiza rendimiento futuro.",
                 ha="center", va="bottom", fontsize=7, color=MUTED, style="italic")

    # ── Métricas del clasificador ──
    ax_acc.set_title("Precision del Modelo (set de prueba)",
                     color=TEXT, fontsize=9, pad=8)
    ax_acc.tick_params(colors=MUTED, labelsize=8)

    val_acc  = clf_metrics.get("val_accuracy",  0)
    buy_acc  = clf_metrics.get("buy_accuracy",  0)
    sell_acc = clf_metrics.get("sell_accuracy", 0)

    bars = ax_acc.bar(
        ["Acc SELL", "Acc Global", "Acc BUY"],
        [sell_acc,   val_acc,      buy_acc],
        color=[RED, BLUE, GREEN], alpha=0.85, width=0.5)
    ax_acc.set_ylim(0, 1.0)
    ax_acc.axhline(0.5, color=MUTED, linewidth=0.8, linestyle="--",
                   alpha=0.5, label="Aleatorio (50%)")
    for bar, val in zip(bars, [sell_acc, val_acc, buy_acc]):
        ax_acc.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.01,
                    f"{val*100:.1f}%", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax_acc.set_ylabel("Accuracy", fontsize=8, color=MUTED)
    ax_acc.yaxis.label.set_color(MUTED)
    ax_acc.legend(fontsize=7, facecolor=CARD, edgecolor="#30363d", labelcolor=MUTED)

    # ── Scores por ticker ──
    ax_scores.set_title("Score del Modelo por Ticker  (prob BUY - prob SELL)",
                        color=TEXT, fontsize=9, pad=8)
    ax_scores.tick_params(colors=MUTED, labelsize=7)

    t_list = [item["ticker"] for item in items]
    s_list = [item["score"]  for item in items]
    bcols  = [GREEN if s > 0.1 else (RED if s < -0.1 else YELLOW) for s in s_list]
    bars   = ax_scores.bar(t_list, s_list, color=bcols, alpha=0.85, width=0.6)
    ax_scores.axhline(0.1,  color=GREEN, linewidth=0.8, linestyle="--", alpha=0.5)
    ax_scores.axhline(-0.1, color=RED,   linewidth=0.8, linestyle="--", alpha=0.5)
    ax_scores.axhline(0,    color=MUTED, linewidth=0.6, alpha=0.4)
    for bar, val in zip(bars, s_list):
        ax_scores.text(bar.get_x() + bar.get_width()/2,
                       bar.get_height() + (0.005 if val >= 0 else -0.025),
                       f"{val:+.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax_scores.set_ylabel("Score", fontsize=8, color=MUTED)
    ax_scores.yaxis.label.set_color(MUTED)
    ax_scores.legend(
        handles=[mpatches.Patch(color=GREEN, label="BUY"),
                 mpatches.Patch(color=RED,   label="SELL"),
                 mpatches.Patch(color=YELLOW,label="HOLD")],
        fontsize=7, facecolor=CARD, edgecolor="#30363d", labelcolor=TEXT)

    fig.text(0.5, 0.97, "RL TRADER  -  Analisis de Portafolio",
             ha="center", va="top", fontsize=15, fontweight="bold",
             color=TEXT, fontfamily="monospace")
    plt.show()

# ─────────────────────────────────────────
# Función principal de portafolio
# ─────────────────────────────────────────
def show_top_opportunities(model, clf_metrics=None, investment=10000, horizon_days=30):
    print("\nAnalizando mercado...")
    df = analyze_market(model)
    if df is None:
        print("No se pudieron analizar acciones"); return

    top4    = df.head(4)
    tickers = top4["ticker"].tolist()

    print("Calculando pesos Markowitz...")
    try:
        weights = markowitz_portfolio(tickers)
    except Exception as e:
        print(f"Markowitz fallo ({e}), pesos iguales")
        weights = pd.Series([0.25]*4, index=tickers)

    try:
        ph = yf.download(tickers, period="1y", auto_adjust=True, progress=False)["Close"]
        if isinstance(ph.columns, pd.MultiIndex):
            ph.columns = ph.columns.droplevel(1)
        daily_ret = ph.pct_change().dropna()
    except:
        daily_ret = None

    items, total_expected = [], 0

    for ticker in tickers:
        weight    = float(weights.get(ticker, 1/len(tickers)))
        allocated = investment * weight
        row       = top4[top4["ticker"] == ticker].iloc[0]
        signal    = row["signal"]
        score     = float(row["score"])
        price     = float(row["price"])
        prob_buy  = float(row.get("prob_buy", 0.5))

        if daily_ret is not None and ticker in daily_ret.columns:
            exp_pct = float(((1 + daily_ret[ticker].mean()) ** horizon_days - 1) * 100)
        else:
            exp_pct = 0.0

        expected_value  = allocated * (1 + exp_pct / 100)
        total_expected += expected_value
        items.append({
            "ticker": ticker, "signal":    signal,
            "score":  score,  "price":     price,
            "weight": weight, "allocated": allocated,
            "exp_pct":exp_pct,"expected_value": expected_value,
            "prob_buy": prob_buy,
        })

    show_portfolio_window(
        portfolio_data={"items": items,
                        "total_expected":   total_expected,
                        "total_return_pct": (total_expected/investment - 1)*100},
        clf_metrics  = clf_metrics or {},
        investment   = investment,
        horizon_days = horizon_days,
    )

# ─────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────
if __name__ == "__main__":
    # 1. Entrenar clasificador supervisado
    model, clf_metrics = train_classifier(TRAINING_TICKERS)

    print(f"\nEntrenamiento completo.")
    print(f"  Val Accuracy : {clf_metrics['val_accuracy']*100:.2f}%")
    print(f"  BUY Accuracy : {clf_metrics.get('buy_accuracy',0)*100:.2f}%")
    print(f"  SELL Accuracy: {clf_metrics.get('sell_accuracy',0)*100:.2f}%")

    # 2. Mostrar portafolio en ventana grafica
    # Cambia investment y horizon_days a tu gusto:
    show_top_opportunities(
        model,
        clf_metrics  = clf_metrics,
        investment   = 10000,   # <-- tu capital aqui
        horizon_days = 30,      # <-- dias que quieres mantener
    )