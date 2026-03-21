"""
main.py — Ultimate Trader: Entry Point
=======================================
Pipeline completo:
  1. Cargar datos multi-escala (diario + horario + macro + sentiment + SEC 13F)
  2. Feature engineering multi-escala con purged time series split
  3. Entrenar ensemble: TFT + TCN + XGBoost
  4. Detectar régimen con HMM
  5. Calibrar meta-learner con Platt scaling
  6. Analizar mercado → Top tickers por señal + confianza
  7. Construir portafolio HRP (regime-aware)
  8. Sizing Kelly + Monte Carlo + stop-loss ATR
  9. Inicializar PPO online para live trading
 10. Dashboard gráfico completo

Uso:
  python main.py                   → entrena y muestra portafolio
  python main.py --live AAPL       → activa el agente PPO live en AAPL
  python main.py --skip-train      → carga checkpoints existentes

Optimizaciones v2:
  - tqdm en TODOS los loops (tickers, épocas, batches, análisis)
  - torch.compile() si PyTorch >= 2.0 (25-40% más rápido en T4)
  - pin_memory + num_workers=2 en DataLoaders para GPU
  - torch.cuda.amp (mixed precision) en TFT y TCN
  - scaler GradScaler para fp16 seguro
  - @torch.inference_mode() en validación (más rápido que no_grad)
  - prefetch_factor=2 en DataLoader
  - cudnn benchmark activado al inicio
"""

import os
import sys
import math
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches
import torch
from tqdm import tqdm
from wandb_tracker import tracker as wb

warnings.filterwarnings("ignore")

# ── Optimizaciones GPU globales ────────────────────────
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True   # auto-tuning de kernels
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# ── Asegurar que el directorio padre está en el path ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SEED, SP500_TICKERS, TRAINING_TICKERS, DEVICE,
    CHECKPOINT_DIR, TOP_N_TICKERS, HORIZON_DAYS, INITIAL_BUDGET, WINDOW,
)
from data.downloader  import (download_ohlcv_multiscale, get_spy_daily,
                               get_news_sentiment, load_macro_data)
from data.features    import (build_all_features, to_feature_matrix,
                               compute_market_regime)
from data.dataset     import make_labels, get_final_train_test
from models.tft       import TemporalFusionTransformer, train_tft
from models.tcn       import TCN, train_tcn
from models.xgboost_model import train_xgboost, XGBoostModel, prepare_xgb_features
from models.hmm       import MarketRegimeHMM, get_regime_weights
from models.ensemble  import EnsembleMetaLearner, collect_oof_predictions
from risk.portfolio   import build_hrp_portfolio
from risk.sizing      import (run_monte_carlo, compute_atr_stop,
                               compute_position_size, check_circuit_breaker)

# ── Reproducibilidad ──────────────────────────────────
np.random.seed(SEED)
torch.manual_seed(SEED)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ════════════════════════════════════════════════════════
# PASO 1 — Carga y procesamiento de datos multi-ticker
# ════════════════════════════════════════════════════════

def load_ticker_data(tickers: list[str]) -> tuple[list, list[str] | None]:
    """
    Carga, procesa features y etiqueta cada ticker.
    Retorna (ticker_data, feature_cols).
    ticker_data: [(feat_array, labels), ...]
    """
    spy_df   = get_spy_daily()
    spy_ret  = spy_df["Close"].pct_change().dropna() if spy_df is not None else None
    spy_reg  = compute_market_regime(spy_df["Close"]) if spy_df is not None else None

    load_macro_data()

    ticker_data  = []
    feature_cols = None
    _ticker_log  = []   # para W&B

    # ── tqdm sobre tickers ────────────────────────────
    pbar = tqdm(tickers, desc="📥 Cargando tickers", unit="ticker",
                ncols=90, colour="cyan")

    for ticker in pbar:
        pbar.set_postfix({"actual": ticker})
        try:
            df_daily, df_hourly = download_ohlcv_multiscale(ticker)

            if df_daily is None or len(df_daily) < WINDOW + 30:
                pbar.write(f"  ⚠  {ticker}: SKIP (datos insuficientes)")
                continue

            df_feat, cols = build_all_features(
                df_daily, df_hourly, spy_ret, spy_reg)

            if df_feat is None or cols is None:
                pbar.write(f"  ⚠  {ticker}: SKIP (features fallaron)")
                continue

            feat_arr = to_feature_matrix(df_feat, cols)
            closes   = df_feat["Close"].values.astype(np.float32)
            labels   = make_labels(closes)

            if feature_cols is None:
                feature_cols = cols

            dist = {
                "B": int(np.sum(labels == 2)),
                "H": int(np.sum(labels == 1)),
                "S": int(np.sum(labels == 0)),
            }
            pbar.write(
                f"  ✓  {ticker}: {len(feat_arr)} rows  "
                f"BUY={dist['B']} HOLD={dist['H']} SELL={dist['S']}"
            )
            ticker_data.append((feat_arr, labels))
            # acumular para W&B
            _ticker_log.append({
                "ticker":   ticker,
                "rows":     len(feat_arr),
                "buy":      dist["B"],
                "hold":     dist["H"],
                "sell":     dist["S"],
                "buy_pct":  dist["B"] / max(len(labels), 1) * 100,
                "hold_pct": dist["H"] / max(len(labels), 1) * 100,
                "sell_pct": dist["S"] / max(len(labels), 1) * 100,
                "status":   "OK",
            })

        except Exception as e:
            pbar.write(f"  ✗  {ticker}: SKIP ({e})")
            _ticker_log.append({"ticker": ticker, "rows": 0, "status": f"SKIP: {e}"})

    tqdm.write(f"\n  Total: {len(ticker_data)} tickers procesados\n")
    wb.log_data_summary(_ticker_log)
    return ticker_data, feature_cols


# ════════════════════════════════════════════════════════
# PASO 2 — Entrenamiento del ensemble
# ════════════════════════════════════════════════════════

def train_full_ensemble(ticker_data: list, feature_cols: list[str]) -> dict:
    """
    Entrena TFT, TCN, XGBoost, HMM y el meta-learner.
    Retorna dict con todos los modelos y métricas.
    """
    num_features = len(feature_cols)
    print(f"\n  Features: {num_features}")

    X_train, y_train, X_test, y_test = get_final_train_test(ticker_data)
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    all_metrics = {}

    print(f"\n{'─'*50}")
    tft_model, tft_metrics = train_tft(X_train, y_train, X_test, y_test, num_features)
    all_metrics.update(tft_metrics)

    print(f"\n{'─'*50}")
    tcn_model, tcn_metrics = train_tcn(X_train, y_train, X_test, y_test, num_features)
    all_metrics.update(tcn_metrics)

    print(f"\n{'─'*50}")
    xgb_model, xgb_metrics = train_xgboost(
        X_train, y_train, X_test, y_test, feature_names=feature_cols)
    all_metrics.update(xgb_metrics)

    # ── W&B: XGBoost ──────────────────────────────────
    from data.dataset import MarketDataset
    from models.xgboost_model import prepare_xgb_features
    X_te_xgb, _ = prepare_xgb_features(X_test, y_test)
    wb.log_xgb_metrics(xgb_metrics, xgb_model, X_te_xgb if len(X_te_xgb) > 0 else None)

    print(f"\n{'─'*50}")
    print("  [HMM] Entrenando régimen de mercado...")
    spy_df    = get_spy_daily()
    hmm_model = MarketRegimeHMM()
    if spy_df is not None:
        hmm_model.fit(spy_df["Close"])

    print(f"\n{'─'*50}")
    print("  [Ensemble] Construyendo meta-learner...")

    tft_probs, tcn_probs, xgb_probs = collect_oof_predictions(
        tft_model, tcn_model, xgb_model, X_test, y_test)

    current_regime = "lateral"
    if spy_df is not None:
        current_regime = hmm_model.get_current_regime(spy_df["Close"])
    reg_weights = get_regime_weights(current_regime)

    ensemble = EnsembleMetaLearner()
    ds_test       = MarketDataset(X_test, y_test, window=WINDOW)
    y_val_aligned = np.array([y_test[i] for i in ds_test.indices[:len(tft_probs)]])

    ens_metrics = ensemble.fit(
        tft_probs, tcn_probs, xgb_probs, y_val_aligned, reg_weights)
    all_metrics.update(ens_metrics)

    # ── W&B: Ensemble ─────────────────────────────────
    wb.log_ensemble(all_metrics, current_regime,
                    tft_probs, tcn_probs, xgb_probs, y_val_aligned)

    print(f"\n{'='*60}")
    print(f"  RESUMEN DE ENTRENAMIENTO")
    print(f"{'='*60}")
    print(f"  TFT  F1:      {all_metrics.get('nn_f1', 0)*100:.2f}%")
    print(f"  TCN  F1:      {all_metrics.get('tcn_f1', 0)*100:.2f}%")
    print(f"  XGB  F1:      {all_metrics.get('xgb_f1', 0)*100:.2f}%")
    print(f"  Ensemble F1:  {all_metrics.get('f1_macro', 0)*100:.2f}%")
    print(f"  Régimen actual: {current_regime.upper()}")

    return {
        "tft":      tft_model,
        "tcn":      tcn_model,
        "xgb":      xgb_model,
        "hmm":      hmm_model,
        "ensemble": ensemble,
        "metrics":  all_metrics,
        "feature_cols": feature_cols,
        "num_features": num_features,
        "regime":   current_regime,
    }


# ════════════════════════════════════════════════════════
# PASO 3 — Predicción para un ticker
# ════════════════════════════════════════════════════════

def predict_ticker(ticker: str, models: dict) -> dict | None:
    """Genera señal completa para un ticker usando el ensemble."""
    try:
        spy_df   = get_spy_daily()
        spy_ret  = spy_df["Close"].pct_change().dropna() if spy_df is not None else None
        spy_reg  = compute_market_regime(spy_df["Close"]) if spy_df is not None else None

        df_daily, df_hourly = download_ohlcv_multiscale(ticker)
        if df_daily is None:
            return None

        df_feat, cols = build_all_features(df_daily, df_hourly, spy_ret, spy_reg)
        if df_feat is None:
            return None

        feat_arr = to_feature_matrix(df_feat, cols)
        if len(feat_arr) < WINDOW:
            return None

        window_data = feat_arr[-WINDOW:]

        tft_probs = models["tft"].predict_proba(window_data)
        tcn_probs = models["tcn"].predict_proba(window_data)

        if models["xgb"] is not None:
            last_feat   = feat_arr[-1]
            window_mean = feat_arr[-WINDOW:].mean(axis=0)
            window_std  = feat_arr[-WINDOW:].std(axis=0)
            window_min  = feat_arr[-WINDOW:].min(axis=0)
            window_max  = feat_arr[-WINDOW:].max(axis=0)
            trend       = feat_arr[-1] - feat_arr[-WINDOW]
            combined    = np.concatenate([last_feat, window_mean, window_std,
                                           window_min, window_max, trend])
            combined    = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
            xgb_probs   = models["xgb"].predict_proba(combined)[0]
        else:
            xgb_probs = np.array([1/3, 1/3, 1/3])

        regime = models.get("regime", "lateral")

        from datetime import datetime
        result = models["ensemble"].predict(
            tft_probs, tcn_probs, xgb_probs,
            regime=regime, ticker=ticker,
            current_date=datetime.now(),
        )

        price     = float(df_feat["Close"].iloc[-1])
        atr_val   = float(df_feat["ATR_14"].iloc[-1]) if "ATR_14" in df_feat.columns else price * 0.02
        daily_ret = df_feat["return"].dropna()

        mc        = run_monte_carlo(daily_ret, horizon=HORIZON_DAYS)
        stop_info = compute_atr_stop(price, atr_val, result["signal"])
        vol20     = float(df_feat["vol_rolling_20"].iloc[-1]) if "vol_rolling_20" in df_feat.columns else 0.0
        beta      = float(df_feat["beta_60d"].iloc[-1]) if "beta_60d" in df_feat.columns else 1.0
        sentiment = get_news_sentiment(ticker)

        return {
            "ticker":    ticker,
            "signal":    result["signal"],
            "score":     result["score"],
            "prob_buy":  result["prob_buy"],
            "prob_hold": result["prob_hold"],
            "prob_sell": result["prob_sell"],
            "confidence": result["confidence"],
            "threshold": result["threshold"],
            "regime":    result["regime"],
            "price":     price,
            "atr":       atr_val,
            "volatility": vol20,
            "beta":      beta,
            "sentiment": sentiment,
            "mc":        mc,
            "stop_info": stop_info,
        }

    except Exception as e:
        return None


# ════════════════════════════════════════════════════════
# PASO 4 — Análisis de mercado
# ════════════════════════════════════════════════════════

def analyze_market(models: dict,
                   tickers: list[str] = SP500_TICKERS) -> pd.DataFrame | None:
    """Analiza todos los tickers y retorna DataFrame ordenado por score."""
    results = []

    # ── tqdm sobre tickers de análisis ───────────────
    pbar = tqdm(tickers, desc="🔍 Analizando mercado", unit="ticker",
                ncols=90, colour="green")

    for ticker in pbar:
        pbar.set_postfix({"ticker": ticker})
        res = predict_ticker(ticker, models)
        if res is not None:
            results.append(res)
            pbar.write(
                f"  {ticker:6s}  {res['signal']:4s}  score={res['score']:+.2f}  "
                f"conf={res['confidence']:.0%}"
            )
        else:
            pbar.write(f"  {ticker:6s}  SKIP")

    if not results:
        return None

    df = pd.DataFrame(results)
    df["volatility"] = pd.to_numeric(df["volatility"], errors="coerce")
    df = df.dropna(subset=["volatility", "score"])

    if len(df) >= 5:
        df = df[df["volatility"] < df["volatility"].quantile(0.90)]

    df = df.sort_values("score", ascending=False)
    return df


# ════════════════════════════════════════════════════════
# PASO 5 — Construcción del portafolio
# ════════════════════════════════════════════════════════

def build_portfolio(top_df: pd.DataFrame, investment: float,
                    horizon_days: int, regime: str) -> tuple[list, float]:
    """Construye el portafolio final con HRP + Kelly + Monte Carlo."""
    tickers = top_df["ticker"].tolist()

    print("\n  Calculando pesos HRP...")
    weights = build_hrp_portfolio(tickers, regime=regime, period="1y")

    try:
        import yfinance as yf
        prices_hist = yf.download(tickers, period="1y",
                                   auto_adjust=True, progress=False)["Close"]
        if isinstance(prices_hist.columns, pd.MultiIndex):
            prices_hist.columns = prices_hist.columns.droplevel(1)
        daily_rets = prices_hist.pct_change().dropna()
    except Exception:
        daily_rets = None

    items          = []
    total_expected = 0.0

    # ── tqdm sobre tickers del portafolio ────────────
    for ticker in tqdm(tickers, desc="💼 Construyendo portafolio",
                       unit="ticker", ncols=90, colour="yellow"):
        row      = top_df[top_df["ticker"] == ticker].iloc[0]
        weight   = float(weights.get(ticker, 1/len(tickers)))
        prob_buy = float(row.get("prob_buy", 0.5))

        dr        = daily_rets[ticker] if (daily_rets is not None and ticker in daily_rets.columns) else None
        kelly_amt = compute_position_size(prob_buy, dr, investment * weight)
        allocated = min(kelly_amt, investment * weight)

        mc        = row["mc"] if isinstance(row["mc"], dict) else run_monte_carlo(dr)
        stop_info = row.get("stop_info", {})
        exp_value = allocated * (1 + mc.get("expected_ret", 0) / 100)
        total_expected += exp_value

        items.append({
            "ticker":    ticker,
            "signal":    row["signal"],
            "score":     float(row["score"]),
            "prob_buy":  prob_buy,
            "price":     float(row["price"]),
            "weight":    weight,
            "allocated": allocated,
            "mc":        mc,
            "stop_info": stop_info,
            "beta":      float(row.get("beta", 1.0)),
            "sentiment": float(row.get("sentiment", 0.0)),
            "sharpe":    float(mc.get("expected_ret", 0) / (abs(mc.get("var_95", 1)) + 1e-9)),
            "exp_value": exp_value,
        })

    return items, total_expected


# ════════════════════════════════════════════════════════
# PASO 6 — Dashboard gráfico
# ════════════════════════════════════════════════════════

def show_dashboard(items: list, total_expected: float, investment: float,
                   horizon_days: int, metrics: dict, regime: str) -> None:
    """Dashboard completo con portafolio, métricas, MC y sentiment."""

    CARD   = "#161b22"
    GREEN  = "#3fb950"
    RED    = "#f85149"
    BLUE   = "#58a6ff"
    YELLOW = "#e3b341"
    PURPLE = "#bc8cff"
    TEXT   = "#c9d1d9"
    MUTED  = "#8b949e"
    ACCENT = "#1f6feb"

    fig = plt.figure(figsize=(20, 12), facecolor="#0d1117")
    fig.canvas.manager.set_window_title("Ultimate Trader — Portafolio")

    gs = gridspec.GridSpec(3, 3, figure=fig,
                            left=0.03, right=0.98,
                            top=0.94, bottom=0.06,
                            wspace=0.30, hspace=0.50)

    ax_port   = fig.add_subplot(gs[:, 0])
    ax_acc    = fig.add_subplot(gs[0, 1])
    ax_scores = fig.add_subplot(gs[1, 1])
    ax_mc     = fig.add_subplot(gs[0, 2])
    ax_risk   = fig.add_subplot(gs[1, 2])
    ax_sent   = fig.add_subplot(gs[2, 1])
    ax_regime = fig.add_subplot(gs[2, 2])

    for ax in [ax_port, ax_acc, ax_scores, ax_mc, ax_risk, ax_sent, ax_regime]:
        ax.set_facecolor(CARD)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    # ── Panel portafolio ────────────────────────────────
    ax_port.set_xlim(0, 10); ax_port.set_ylim(0, 10); ax_port.axis("off")
    total_r = (total_expected / investment - 1) * 100
    rc      = GREEN if total_r >= 0 else RED

    ax_port.text(5, 9.65, "PORTAFOLIO SUGERIDO", ha="center", va="top",
                 fontsize=13, fontweight="bold", color=TEXT, fontfamily="monospace")
    ax_port.text(5, 9.35,
                 f"${investment:,.0f}  |  {horizon_days}d  |  "
                 f"HRP+Kelly  |  Régimen: {regime.upper()}",
                 ha="center", va="top", fontsize=8, color=MUTED)

    ax_port.add_patch(FancyBboxPatch((0.3, 8.45), 9.4, 0.72,
        boxstyle="round,pad=0.1", facecolor=ACCENT, edgecolor="none", alpha=0.25))
    ax_port.text(5, 8.93, f"Valor esperado: ${total_expected:,.2f}",
                 ha="center", va="center", fontsize=11, color=TEXT, fontweight="bold")
    ax_port.text(5, 8.63, f"Retorno MC: {total_r:+.2f}%  en {horizon_days} días",
                 ha="center", va="center", fontsize=10, color=rc, fontweight="bold")

    n_items = min(len(items), 5)
    step    = (8.3) / n_items
    for i, item in enumerate(items[:n_items]):
        y0  = 8.2 - i * step
        h_c = step - 0.1
        sc  = GREEN if item["signal"] == "BUY" else (RED if item["signal"] == "SELL" else YELLOW)
        mc  = item.get("mc", {})
        ec  = GREEN if mc.get("expected_ret", 0) >= 0 else RED

        ax_port.add_patch(FancyBboxPatch((0.3, y0 - h_c), 9.4, h_c,
            boxstyle="round,pad=0.06", facecolor="#21262d", edgecolor="#30363d", linewidth=1))

        ax_port.text(0.65, y0 - 0.18, item["ticker"],
                     fontsize=12, fontweight="bold", color=TEXT, va="top")
        ax_port.text(9.6,  y0 - 0.22, item["signal"],
                     fontsize=9,  fontweight="bold", color=sc, va="top", ha="right")

        conf = item.get("prob_buy", 0.5)
        by   = y0 - h_c * 0.55
        ax_port.add_patch(FancyBboxPatch((0.65, by), 8.6, 0.12,
            boxstyle="round,pad=0.02", facecolor="#30363d", edgecolor="none"))
        ax_port.add_patch(FancyBboxPatch((0.65, by), 8.6 * min(conf, 1), 0.12,
            boxstyle="round,pad=0.02", facecolor=GREEN, edgecolor="none", alpha=0.8))
        ax_port.text(0.65 + 8.6 * min(conf, 1) + 0.1, by + 0.06,
                     f"{conf*100:.0f}%", fontsize=7, color=GREEN, va="center")

        stop  = item.get("stop_info", {})
        ax_port.text(0.65, y0 - h_c * 0.78,
                     f"${item['price']:>7.2f}  |  "
                     f"${item['allocated']:>7,.0f}  ({item['weight']*100:.0f}%)  |  "
                     f"Stop: ${stop.get('stop_loss', 0):.2f}",
                     fontsize=7.5, color=MUTED, va="top", fontfamily="monospace")
        ax_port.text(0.65, y0 - h_c * 0.95,
                     f"MC: {mc.get('expected_ret',0):+.1f}%  "
                     f"VaR: {mc.get('var_95',0):+.1f}%  "
                     f"P(+):{mc.get('prob_positive',50):.0f}%  "
                     f"Beta:{item['beta']:.2f}",
                     fontsize=7.5, color=ec, va="top", fontfamily="monospace")

    ax_port.text(5, 0.12,
                 "TFT+TCN+XGB+HMM+HRP+Kelly+FinBERT. No garantiza rendimiento futuro.",
                 ha="center", va="bottom", fontsize=6.5, color=MUTED, style="italic")

    # ── Precisión ensemble ──────────────────────────────
    ax_acc.set_title("Precisión Ensemble (F1 macro)", color=TEXT, fontsize=9, pad=6)
    ax_acc.tick_params(colors=MUTED, labelsize=7)
    lbs  = ["TFT F1", "TCN F1", "XGB F1", "Ens F1", "Buy Acc", "Sell Acc"]
    vals = [metrics.get("nn_f1", 0), metrics.get("tcn_f1", 0),
            metrics.get("xgb_f1", 0), metrics.get("f1_macro", 0),
            metrics.get("buy_accuracy", 0), metrics.get("sell_accuracy", 0)]
    colors_acc = [BLUE, PURPLE, YELLOW, GREEN, GREEN, RED]
    bars = ax_acc.bar(lbs, vals, color=colors_acc, alpha=0.85, width=0.6)
    ax_acc.set_ylim(0, 1)
    ax_acc.axhline(0.33, color=MUTED, linewidth=0.8, linestyle="--", alpha=0.5)
    for bar, val in zip(bars, vals):
        ax_acc.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val*100:.0f}%", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax_acc.set_ylabel("Score", fontsize=7, color=MUTED)
    ax_acc.yaxis.label.set_color(MUTED)

    # ── Scores por ticker ───────────────────────────────
    ax_scores.set_title("Score Ensemble (prob BUY - prob SELL)",
                        color=TEXT, fontsize=9, pad=6)
    ax_scores.tick_params(colors=MUTED, labelsize=7)
    tl   = [it["ticker"] for it in items[:n_items]]
    sl   = [it["score"]  for it in items[:n_items]]
    bc   = [GREEN if s > 0.1 else (RED if s < -0.1 else YELLOW) for s in sl]
    bars = ax_scores.bar(tl, sl, color=bc, alpha=0.85, width=0.6)
    ax_scores.axhline(0.1,  color=GREEN, linewidth=0.8, linestyle="--", alpha=0.5)
    ax_scores.axhline(-0.1, color=RED,   linewidth=0.8, linestyle="--", alpha=0.5)
    ax_scores.axhline(0,    color=MUTED, linewidth=0.5, alpha=0.3)
    for bar, val in zip(bars, sl):
        ax_scores.text(bar.get_x() + bar.get_width()/2,
                       bar.get_height() + (0.005 if val >= 0 else -0.025),
                       f"{val:+.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax_scores.set_ylabel("Score", fontsize=7, color=MUTED)
    ax_scores.yaxis.label.set_color(MUTED)

    # ── Monte Carlo ─────────────────────────────────────
    ax_mc.set_title("MC: Retorno esperado vs VaR 95%", color=TEXT, fontsize=9, pad=6)
    ax_mc.tick_params(colors=MUTED, labelsize=7)
    x_mc = np.arange(n_items)
    er   = [items[i]["mc"].get("expected_ret", 0) for i in range(n_items)]
    vr   = [items[i]["mc"].get("var_95",       0) for i in range(n_items)]
    ci_l = [items[i]["mc"].get("ci_low",  0)      for i in range(n_items)]
    ci_h = [items[i]["mc"].get("ci_high", 0)      for i in range(n_items)]
    ax_mc.bar(x_mc - 0.2, er, 0.35, label="Retorno MC", color=BLUE,  alpha=0.85)
    ax_mc.bar(x_mc + 0.2, vr, 0.35, label="VaR 95%",   color=RED,   alpha=0.85)
    ax_mc.errorbar(x_mc - 0.2, er,
                   yerr=[np.array(er) - np.array(ci_l),
                          np.array(ci_h) - np.array(er)],
                   fmt="none", color=TEXT, capsize=3, linewidth=1, alpha=0.5)
    ax_mc.axhline(0, color=MUTED, linewidth=0.5, alpha=0.4)
    ax_mc.set_xticks(x_mc); ax_mc.set_xticklabels(tl, fontsize=7)
    ax_mc.set_ylabel("%", fontsize=7, color=MUTED)
    ax_mc.yaxis.label.set_color(MUTED)
    ax_mc.legend(fontsize=6, facecolor=CARD, edgecolor="#30363d", labelcolor=TEXT)

    # ── Risk matrix ─────────────────────────────────────
    ax_risk.set_title("Risk matrix: MC Retorno vs Beta", color=TEXT, fontsize=9, pad=6)
    ax_risk.tick_params(colors=MUTED, labelsize=7)
    for item in items[:n_items]:
        c = GREEN if item["mc"].get("expected_ret", 0) > 0 else RED
        ax_risk.scatter(item["beta"], item["mc"].get("expected_ret", 0),
                        s=item["weight"] * 2000, color=c, alpha=0.8, zorder=5)
        ax_risk.annotate(item["ticker"],
                         (item["beta"], item["mc"].get("expected_ret", 0)),
                         textcoords="offset points", xytext=(5, 5),
                         fontsize=8, color=TEXT)
    ax_risk.axhline(0, color=MUTED, linewidth=0.5, alpha=0.4)
    ax_risk.axvline(1, color=MUTED, linewidth=0.5, linestyle="--", alpha=0.4)
    ax_risk.set_xlabel("Beta", fontsize=7, color=MUTED)
    ax_risk.set_ylabel("Retorno MC %", fontsize=7, color=MUTED)
    ax_risk.xaxis.label.set_color(MUTED)
    ax_risk.yaxis.label.set_color(MUTED)

    # ── Sentiment ───────────────────────────────────────
    ax_sent.set_title("Sentiment FinBERT", color=TEXT, fontsize=9, pad=6)
    ax_sent.tick_params(colors=MUTED, labelsize=7)
    sv  = [it.get("sentiment", 0.0) for it in items[:n_items]]
    sc2 = [GREEN if s > 0.1 else (RED if s < -0.1 else YELLOW) for s in sv]
    ax_sent.bar(tl, sv, color=sc2, alpha=0.85, width=0.6)
    ax_sent.axhline(0.1,  color=GREEN, linewidth=0.8, linestyle="--", alpha=0.5)
    ax_sent.axhline(-0.1, color=RED,   linewidth=0.8, linestyle="--", alpha=0.5)
    ax_sent.set_ylim(-1, 1)
    ax_sent.set_ylabel("Score", fontsize=7, color=MUTED)
    ax_sent.yaxis.label.set_color(MUTED)

    # ── Régimen ─────────────────────────────────────────
    ax_regime.set_title("Régimen actual (HMM)", color=TEXT, fontsize=9, pad=6)
    ax_regime.axis("off")
    regime_color = GREEN if regime == "bull" else (RED if regime == "bear" else YELLOW)
    ax_regime.text(0.5, 0.60, regime.upper(),
                   ha="center", va="center", fontsize=36, fontweight="bold",
                   color=regime_color, transform=ax_regime.transAxes)
    ax_regime.text(0.5, 0.35,
                   {"bull":    "Tendencia alcista — máxima exposición",
                    "bear":    "Tendencia bajista — reducir exposición",
                    "lateral": "Mercado lateral — pesos balanceados"}.get(regime, ""),
                   ha="center", va="center", fontsize=9, color=MUTED,
                   transform=ax_regime.transAxes)

    fig.text(0.5, 0.97,
             "ULTIMATE TRADER  |  TFT + TCN + XGBoost + HMM + HRP + Kelly + FinBERT + FRED",
             ha="center", va="top", fontsize=11, fontweight="bold",
             color=TEXT, fontfamily="monospace")

    plt.show()


# ════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Ultimate Trader")
    parser.add_argument("--skip-train",  action="store_true",
                        help="Cargar checkpoints existentes sin reentrenar")
    parser.add_argument("--live",        type=str,   default=None,
                        help="Activar agente PPO live en el ticker especificado")
    parser.add_argument("--investment",  type=float, default=INITIAL_BUDGET,
                        help="Capital a invertir")
    parser.add_argument("--horizon",     type=int,   default=HORIZON_DAYS,
                        help="Días de horizonte para proyecciones")
    parser.add_argument("--no-wandb",    action="store_true",
                        help="Deshabilitar Weights & Biases para este run")
    parser.add_argument("--wandb-project", type=str, default="ultimate-trader",
                        help="Nombre del proyecto en W&B (default: ultimate-trader)")
    parser.add_argument("--run-name",    type=str,   default=None,
                        help="Nombre del run en W&B (auto si no se especifica)")
    args = parser.parse_args()

    t0 = time.time()

    # ── Info de sistema ────────────────────────────────
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_vram = (torch.cuda.get_device_properties(0).total_memory / 1e9
                if torch.cuda.is_available() else 0)

    print(f"\n{'='*60}")
    print(f"  ULTIMATE TRADER")
    print(f"  Device : {DEVICE}  ({gpu_name})")
    if torch.cuda.is_available():
        print(f"  VRAM   : {gpu_vram:.1f} GB")
    print(f"  Budget : ${args.investment:,.0f}")
    print(f"{'='*60}\n")

    # ── Inicializar W&B ────────────────────────────────
    # Importa todos los hiperparámetros del config para registrarlos
    from config import (
        TFT_EPOCHS, TFT_BATCH_SIZE, TFT_LR, TFT_D_MODEL, TFT_N_HEADS,
        TFT_N_LAYERS, TFT_LSTM_LAYERS, TFT_DROPOUT, EARLY_STOP_PATIENCE,
        TCN_EPOCHS, TCN_BATCH_SIZE, TCN_LR, TCN_CHANNELS, TCN_KERNEL_SIZE,
        TCN_DROPOUT, XGB_PARAMS, HMM_N_STATES, WINDOW, HORIZON, THRESHOLD,
        N_FOLDS, EMBARGO_GAP, KELLY_FRACTION, KELLY_MAX_POSITION,
        MC_SIMULATIONS, VAR_CONFIDENCE, ATR_STOP_MULTIPLIER,
        CIRCUIT_BREAKER_DD, MAX_CORRELATION, BASE_SIGNAL_THRESHOLD,
        HIGH_VIX_LEVEL, SEED,
    )

    wb_config = {
        # — Datos —
        "seed":              SEED,
        "window":            WINDOW,
        "horizon":           HORIZON,
        "threshold":         THRESHOLD,
        "n_folds":           N_FOLDS,
        "embargo_gap":       EMBARGO_GAP,
        "training_tickers":  len(TRAINING_TICKERS),
        "sp500_tickers":     len(SP500_TICKERS),
        # — TFT —
        "tft_epochs":        TFT_EPOCHS,
        "tft_batch_size":    TFT_BATCH_SIZE,
        "tft_lr":            TFT_LR,
        "tft_d_model":       TFT_D_MODEL,
        "tft_n_heads":       TFT_N_HEADS,
        "tft_n_layers":      TFT_N_LAYERS,
        "tft_lstm_layers":   TFT_LSTM_LAYERS,
        "tft_dropout":       TFT_DROPOUT,
        "early_stop_patience": EARLY_STOP_PATIENCE,
        # — TCN —
        "tcn_epochs":        TCN_EPOCHS,
        "tcn_batch_size":    TCN_BATCH_SIZE,
        "tcn_lr":            TCN_LR,
        "tcn_channels":      str(TCN_CHANNELS),
        "tcn_kernel_size":   TCN_KERNEL_SIZE,
        "tcn_dropout":       TCN_DROPOUT,
        # — XGBoost —
        **{f"xgb_{k}": v for k, v in XGB_PARAMS.items()
           if not isinstance(v, bool)},
        # — HMM —
        "hmm_n_states":      HMM_N_STATES,
        # — Riesgo —
        "kelly_fraction":    KELLY_FRACTION,
        "kelly_max_pos":     KELLY_MAX_POSITION,
        "mc_simulations":    MC_SIMULATIONS,
        "var_confidence":    VAR_CONFIDENCE,
        "atr_stop_mult":     ATR_STOP_MULTIPLIER,
        "circuit_breaker_dd": CIRCUIT_BREAKER_DD,
        "max_correlation":   MAX_CORRELATION,
        "signal_threshold":  BASE_SIGNAL_THRESHOLD,
        "high_vix_level":    HIGH_VIX_LEVEL,
        # — Portafolio —
        "investment":        args.investment,
        "horizon_days":      args.horizon,
        # — Hardware —
        "device":            str(DEVICE),
        "gpu":               gpu_name,
        "gpu_vram_gb":       round(gpu_vram, 1),
        "amp_enabled":       torch.cuda.is_available(),
    }

    wb.init(
        config   = wb_config,
        project  = args.wandb_project,
        run_name = args.run_name,
        enabled  = not args.no_wandb,
    )

    try:
        # ── Entrenamiento ──────────────────────────────
        ticker_data, feature_cols = load_ticker_data(TRAINING_TICKERS)

        if not ticker_data:
            print("ERROR: No se pudo procesar ningún ticker.")
            wb.finish()
            return

        models = train_full_ensemble(ticker_data, feature_cols)

        # ── Análisis de mercado ────────────────────────
        df_market = analyze_market(models)
        if df_market is None or df_market.empty:
            print("No se pudo analizar el mercado.")
            wb.finish()
            return

        top_df = df_market.head(TOP_N_TICKERS)
        print(f"\n  Top {TOP_N_TICKERS} oportunidades:")
        print(top_df[["ticker", "signal", "score", "prob_buy", "regime"]].to_string(index=False))

        # ── Portafolio ─────────────────────────────────
        items, total_expected = build_portfolio(
            top_df, args.investment, args.horizon, models["regime"])

        elapsed = time.time() - t0
        print(f"\n  ⏱  Tiempo total: {elapsed/60:.1f} min ({elapsed:.0f} s)")

        # ── W&B: portafolio final ──────────────────────
        wb.log_portfolio(items, total_expected, args.investment,
                         models["regime"], models["metrics"])

        # ── Dashboard local ────────────────────────────
        show_dashboard(
            items, total_expected, args.investment,
            args.horizon, models["metrics"], models["regime"],
        )

        # ── Live trading (opcional) ────────────────────
        if args.live:
            print(f"\n  Activando agente PPO live en {args.live}...")
            from live.ppo_agent import LivePPOAgent, LiveTradingEnv

            spy_df   = get_spy_daily()
            spy_ret  = spy_df["Close"].pct_change().dropna() if spy_df is not None else None
            spy_reg  = compute_market_regime(spy_df["Close"]) if spy_df is not None else None

            df_d, df_h = download_ohlcv_multiscale(args.live)
            df_f, cols = build_all_features(df_d, df_h, spy_ret, spy_reg)
            feat_arr   = to_feature_matrix(df_f, cols)
            obs_dim    = feat_arr.shape[1] + 5

            agent = LivePPOAgent(obs_dim=obs_dim)
            env   = LiveTradingEnv(feat_arr)
            obs   = env.reset()

            print(f"  PPO online iniciado. Ctrl+C para parar.")
            try:
                while True:
                    action, value = agent.act(obs)
                    obs, reward, done, info = env.step(action)
                    agent.observe(reward, done)

                    if done:
                        print(f"\n  Simulación terminada. PV final: ${info.get('pv', 0):,.2f}")
                        break
            except KeyboardInterrupt:
                print("\n  Agente detenido.")
                agent.save(os.path.join(CHECKPOINT_DIR, "ppo_live.pt"))

    finally:
        # ── Siempre cerrar W&B, incluso si hay excepción ──
        wb.finish()


if __name__ == "__main__":
    main()