"""
wandb_tracker.py — Módulo central de Weights & Biases para Ultimate Trader
===========================================================================
Centraliza TODA la integración con W&B en un solo archivo para no
contaminar los modelos con imports de wandb directamente.

Uso:
    from wandb_tracker import tracker
    tracker.init(config)          # al inicio de main()
    tracker.log_epoch_tft(...)    # dentro del loop de TFT
    tracker.log_final_metrics(...)# al terminar el entrenamiento
    tracker.finish()              # al final de main()

Flujo completo de un run:
  ┌─ init() ──────────────────────────────────────────────┐
  │  FASE 1 — Datos                                        │
  │    log_data_summary()  → tabla de tickers procesados   │
  │  FASE 2 — TFT                                          │
  │    log_epoch_tft()     × N épocas                      │
  │    log_model_summary() → métricas finales TFT          │
  │  FASE 3 — TCN                                          │
  │    log_epoch_tcn()     × N épocas                      │
  │    log_model_summary() → métricas finales TCN          │
  │  FASE 4 — XGBoost                                      │
  │    log_xgb_metrics()   → F1, feature importance, SHAP  │
  │  FASE 5 — Ensemble                                     │
  │    log_ensemble()      → F1 macro, calibration plot    │
  │  FASE 6 — Portafolio                                   │
  │    log_portfolio()     → señales, pesos, MC, riesgo    │
  └─ finish() ────────────────────────────────────────────┘
"""

from __future__ import annotations
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # sin ventana — necesario en Colab/server
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("  [W&B] wandb no instalado. Instala con: pip install wandb")


# ══════════════════════════════════════════════════════════
# Singleton tracker
# ══════════════════════════════════════════════════════════

class WandbTracker:
    """
    Singleton que encapsula todas las llamadas a wandb.
    Si wandb no está disponible o el usuario no lo activa,
    todas las llamadas son no-ops silenciosos.
    """

    def __init__(self):
        self._run      = None
        self._enabled  = False
        self._step_tft = 0
        self._step_tcn = 0
        self._t_start  = None

    # ──────────────────────────────────────────────────────
    # Ciclo de vida
    # ──────────────────────────────────────────────────────

    def init(self, config: dict, project: str = "ultimate-trader",
             run_name: str | None = None, enabled: bool = True) -> None:
        """
        Inicializa el run de W&B.

        Args:
            config   : hiperparámetros y settings del proyecto (del config.py)
            project  : nombre del proyecto en W&B
            run_name : nombre del run (auto si None)
            enabled  : False → deshabilita W&B completamente (modo dry-run)
        """
        self._enabled = enabled and WANDB_AVAILABLE
        self._t_start = time.time()

        if not self._enabled:
            if not WANDB_AVAILABLE:
                print("  [W&B] Deshabilitado (wandb no instalado)")
            else:
                print("  [W&B] Deshabilitado por parámetro enabled=False")
            return

        try:
            self._run = wandb.init(
                project=project,
                name=run_name,
                config=config,
                reinit=True,
            )
            print(f"  [W&B] ✓ Run iniciado → {self._run.url}")
        except Exception as e:
            print(f"  [W&B] Error al iniciar: {e}")
            self._enabled = False

    def finish(self) -> None:
        """Cierra el run y sube todos los artefactos pendientes."""
        if not self._enabled or self._run is None:
            return
        elapsed = time.time() - (self._t_start or time.time())
        wandb.log({"total_time_min": elapsed / 60}, commit=True)
        wandb.finish()
        print(f"  [W&B] ✓ Run finalizado en {elapsed/60:.1f} min")

    def _log(self, data: dict, step: int | None = None, commit: bool = True) -> None:
        """Wrapper interno seguro para wandb.log."""
        if not self._enabled:
            return
        try:
            wandb.log(data, step=step, commit=commit)
        except Exception as e:
            print(f"  [W&B] log error: {e}")

    def _log_table(self, key: str, df: pd.DataFrame) -> None:
        """Loguea un DataFrame como tabla interactiva en W&B."""
        if not self._enabled:
            return
        try:
            wandb.log({key: wandb.Table(dataframe=df)}, commit=False)
        except Exception as e:
            print(f"  [W&B] table error: {e}")

    def _log_figure(self, key: str, fig: plt.Figure) -> None:
        """Loguea una figura matplotlib en W&B y la cierra."""
        if not self._enabled:
            return
        try:
            wandb.log({key: wandb.Image(fig)}, commit=False)
        except Exception as e:
            print(f"  [W&B] figure error: {e}")
        finally:
            plt.close(fig)

    # ──────────────────────────────────────────────────────
    # FASE 1 — Datos
    # ──────────────────────────────────────────────────────

    def log_data_summary(self, ticker_results: list[dict]) -> None:
        """
        Loguea resumen de tickers procesados como tabla W&B.

        ticker_results: lista de dicts con keys:
            ticker, rows, buy, hold, sell, status
        """
        if not self._enabled or not ticker_results:
            return

        df = pd.DataFrame(ticker_results)
        self._log_table("data/ticker_summary", df)

        # Métricas globales de datos
        ok = [r for r in ticker_results if r.get("status") == "OK"]
        self._log({
            "data/tickers_total":     len(ticker_results),
            "data/tickers_ok":        len(ok),
            "data/tickers_skip":      len(ticker_results) - len(ok),
            "data/total_rows":        sum(r.get("rows", 0) for r in ok),
            "data/avg_buy_pct":       float(np.mean([r.get("buy_pct", 0) for r in ok])) if ok else 0,
            "data/avg_sell_pct":      float(np.mean([r.get("sell_pct", 0) for r in ok])) if ok else 0,
            "data/avg_hold_pct":      float(np.mean([r.get("hold_pct", 0) for r in ok])) if ok else 0,
        }, commit=True)

        # Gráfico distribución de clases por ticker
        if len(ok) > 0:
            fig, ax = plt.subplots(figsize=(max(8, len(ok) * 0.6), 4),
                                   facecolor="#0d1117")
            ax.set_facecolor("#161b22")
            tickers = [r["ticker"] for r in ok]
            buys    = [r.get("buy_pct",  0) for r in ok]
            holds   = [r.get("hold_pct", 0) for r in ok]
            sells   = [r.get("sell_pct", 0) for r in ok]
            x = np.arange(len(tickers))
            ax.bar(x, buys,  label="BUY",  color="#3fb950", alpha=0.85)
            ax.bar(x, holds, bottom=buys, label="HOLD", color="#e3b341", alpha=0.85)
            ax.bar(x, sells, bottom=[b+h for b, h in zip(buys, holds)],
                   label="SELL", color="#f85149", alpha=0.85)
            ax.set_xticks(x); ax.set_xticklabels(tickers, rotation=45, ha="right",
                                                   color="#c9d1d9", fontsize=8)
            ax.set_ylabel("% muestras", color="#8b949e")
            ax.set_title("Distribución de clases por ticker", color="#c9d1d9")
            ax.legend(facecolor="#161b22", labelcolor="#c9d1d9")
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")
            plt.tight_layout()
            self._log_figure("data/class_distribution", fig)

    # ──────────────────────────────────────────────────────
    # FASE 2 & 3 — TFT y TCN (por época)
    # ──────────────────────────────────────────────────────

    def log_epoch_tft(self, epoch: int, loss: float, f1: float,
                      acc: float, lr: float, best_f1: float) -> None:
        """Loguea métricas de una época del TFT."""
        self._step_tft = epoch
        self._log({
            "tft/loss":     loss,
            "tft/f1_macro": f1,
            "tft/accuracy": acc,
            "tft/lr":       lr,
            "tft/best_f1":  best_f1,
        }, step=epoch, commit=True)

    def log_epoch_tcn(self, epoch: int, loss: float, f1: float,
                      acc: float, lr: float, best_f1: float) -> None:
        """Loguea métricas de una época del TCN."""
        self._step_tcn = epoch
        self._log({
            "tcn/loss":     loss,
            "tcn/f1_macro": f1,
            "tcn/accuracy": acc,
            "tcn/lr":       lr,
            "tcn/best_f1":  best_f1,
        }, step=epoch, commit=True)

    # ──────────────────────────────────────────────────────
    # FASE 2 & 3 — Resumen final de modelo neuronal
    # ──────────────────────────────────────────────────────

    def log_model_summary(self, model_name: str, metrics: dict,
                          all_preds: np.ndarray,
                          all_labels: np.ndarray) -> None:
        """
        Loguea métricas finales + confusion matrix + curvas F1 por clase.

        model_name: "tft" o "tcn"
        """
        if not self._enabled:
            return

        prefix = model_name.lower()

        # Métricas escalares
        self._log({
            f"{prefix}/final_f1_macro":  metrics.get(f"{prefix if prefix != 'tft' else 'nn'}_f1", 0),
            f"{prefix}/final_accuracy":  metrics.get(f"{prefix if prefix != 'tft' else 'nn'}_accuracy", 0),
            f"{prefix}/sell_f1":         metrics.get(f"{'sell' if prefix == 'tft' else 'tcn_sell'}_f1", 0),
            f"{prefix}/hold_f1":         metrics.get(f"{'hold' if prefix == 'tft' else 'tcn_hold'}_f1", 0),
            f"{prefix}/buy_f1":          metrics.get(f"{'buy'  if prefix == 'tft' else 'tcn_buy'}_f1",  0),
        }, commit=False)

        # Confusion matrix
        try:
            from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
            cm  = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
            fig, ax = plt.subplots(figsize=(5, 4), facecolor="#0d1117")
            ax.set_facecolor("#161b22")
            disp = ConfusionMatrixDisplay(cm, display_labels=["SELL", "HOLD", "BUY"])
            disp.plot(ax=ax, colorbar=False, cmap="Blues")
            ax.set_title(f"{model_name.upper()} Confusion Matrix", color="#c9d1d9")
            ax.tick_params(colors="#c9d1d9")
            ax.xaxis.label.set_color("#8b949e")
            ax.yaxis.label.set_color("#8b949e")
            plt.tight_layout()
            self._log_figure(f"{prefix}/confusion_matrix", fig)
        except Exception as e:
            print(f"  [W&B] confusion matrix error: {e}")

        # Classification report como tabla
        try:
            from sklearn.metrics import classification_report
            report = classification_report(
                all_labels, all_preds,
                target_names=["SELL", "HOLD", "BUY"],
                output_dict=True, zero_division=0,
            )
            rows = []
            for cls in ["SELL", "HOLD", "BUY", "macro avg", "weighted avg"]:
                if cls in report:
                    r = report[cls]
                    rows.append({
                        "class":     cls,
                        "precision": round(r["precision"], 4),
                        "recall":    round(r["recall"],    4),
                        "f1-score":  round(r["f1-score"],  4),
                        "support":   int(r.get("support", 0)),
                    })
            self._log_table(f"{prefix}/classification_report", pd.DataFrame(rows))
        except Exception as e:
            print(f"  [W&B] report error: {e}")

        self._log({}, commit=True)

    # ──────────────────────────────────────────────────────
    # FASE 4 — XGBoost
    # ──────────────────────────────────────────────────────

    def log_xgb_metrics(self, metrics: dict, model,
                         X_test: np.ndarray | None = None) -> None:
        """
        Loguea métricas de XGBoost + feature importance + SHAP summary.
        """
        if not self._enabled:
            return

        self._log({
            "xgb/f1_macro":  metrics.get("xgb_f1",       0),
            "xgb/accuracy":  metrics.get("xgb_accuracy",  0),
            "xgb/sell_f1":   metrics.get("xgb_sell_f1",   0),
            "xgb/hold_f1":   metrics.get("xgb_hold_f1",   0),
            "xgb/buy_f1":    metrics.get("xgb_buy_f1",    0),
        }, commit=False)

        # Feature importance como tabla y gráfico
        if model is not None:
            top_feats = model.get_top_features(20)
            if top_feats:
                df_fi = pd.DataFrame(top_feats, columns=["feature", "importance"])
                self._log_table("xgb/feature_importance_table", df_fi)

                fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0d1117")
                ax.set_facecolor("#161b22")
                names  = [f[0] for f in top_feats[:15]]
                values = [f[1] for f in top_feats[:15]]
                y_pos  = np.arange(len(names))
                ax.barh(y_pos, values, color="#58a6ff", alpha=0.85)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(names, color="#c9d1d9", fontsize=8)
                ax.set_xlabel("Importance", color="#8b949e")
                ax.set_title("XGBoost — Top 15 Features", color="#c9d1d9")
                ax.tick_params(colors="#8b949e")
                for spine in ax.spines.values():
                    spine.set_edgecolor("#30363d")
                plt.tight_layout()
                self._log_figure("xgb/feature_importance_plot", fig)

            # SHAP summary si hay datos de test
            if X_test is not None:
                shap_vals = model.get_shap_values(X_test, max_samples=150)
                if shap_vals is not None:
                    # Usar clase BUY (índice 2) como más relevante para trading
                    try:
                        import shap
                        fig, ax = plt.subplots(figsize=(9, 6), facecolor="#0d1117")
                        ax.set_facecolor("#161b22")
                        feat_names = (model.feature_names[:X_test.shape[1]]
                                      if model.feature_names else None)
                        shap.summary_plot(
                            shap_vals[2] if shap_vals.ndim == 3 else shap_vals,
                            X_test[:150],
                            feature_names=feat_names,
                            max_display=15,
                            show=False,
                            plot_type="bar",
                        )
                        plt.title("SHAP — Importancia para señal BUY",
                                  color="#c9d1d9")
                        plt.tight_layout()
                        self._log_figure("xgb/shap_summary", fig)
                    except Exception as e:
                        print(f"  [W&B] SHAP plot error: {e}")

        self._log({}, commit=True)

    # ──────────────────────────────────────────────────────
    # FASE 5 — Ensemble
    # ──────────────────────────────────────────────────────

    def log_ensemble(self, metrics: dict, regime: str,
                     tft_probs: np.ndarray | None = None,
                     tcn_probs: np.ndarray | None = None,
                     xgb_probs: np.ndarray | None = None,
                     all_labels: np.ndarray | None = None) -> None:
        """
        Loguea métricas del ensemble y gráfico de calibración de probabilidades.
        """
        if not self._enabled:
            return

        self._log({
            "ensemble/f1_macro":    metrics.get("f1_macro",     0),
            "ensemble/buy_acc":     metrics.get("buy_accuracy",  0),
            "ensemble/sell_acc":    metrics.get("sell_accuracy", 0),
            "ensemble/regime":      ["bear", "lateral", "bull"].index(regime)
                                    if regime in ["bear", "lateral", "bull"] else 1,
            "ensemble/regime_str":  regime,
        }, commit=False)

        # Resumen comparativo de todos los modelos
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0d1117")
        for ax in axes:
            ax.set_facecolor("#161b22")
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")

        # Panel izquierdo: barras de F1 por modelo
        ax = axes[0]
        models_names = ["TFT", "TCN", "XGBoost", "Ensemble"]
        f1_values    = [
            metrics.get("nn_f1",    0),
            metrics.get("tcn_f1",   0),
            metrics.get("xgb_f1",   0),
            metrics.get("f1_macro", 0),
        ]
        colors = ["#58a6ff", "#bc8cff", "#e3b341", "#3fb950"]
        bars   = ax.bar(models_names, f1_values, color=colors, alpha=0.85, width=0.5)
        ax.set_ylim(0, 1)
        ax.axhline(0.33, color="#8b949e", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_title("F1 Macro por modelo", color="#c9d1d9")
        ax.tick_params(colors="#8b949e")
        ax.set_ylabel("F1 Score", color="#8b949e")
        for bar, val in zip(bars, f1_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val*100:.1f}%", ha="center", va="bottom",
                    fontsize=9, color="#c9d1d9")

        # Panel derecho: F1 por clase (SELL/HOLD/BUY) por modelo
        ax = axes[1]
        classes       = ["SELL", "HOLD", "BUY"]
        tft_by_class  = [metrics.get("sell_f1",     0),
                         metrics.get("hold_f1",     0),
                         metrics.get("buy_f1",      0)]
        tcn_by_class  = [metrics.get("tcn_sell_f1", 0),
                         metrics.get("tcn_hold_f1", 0),
                         metrics.get("tcn_buy_f1",  0)]
        xgb_by_class  = [metrics.get("xgb_sell_f1", 0),
                         metrics.get("xgb_hold_f1", 0),
                         metrics.get("xgb_buy_f1",  0)]
        x     = np.arange(3)
        width = 0.25
        ax.bar(x - width, tft_by_class, width, label="TFT",     color="#58a6ff", alpha=0.85)
        ax.bar(x,         tcn_by_class, width, label="TCN",     color="#bc8cff", alpha=0.85)
        ax.bar(x + width, xgb_by_class, width, label="XGBoost", color="#e3b341", alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(classes, color="#c9d1d9")
        ax.set_ylim(0, 1)
        ax.set_title("F1 por clase y modelo", color="#c9d1d9")
        ax.tick_params(colors="#8b949e")
        ax.legend(facecolor="#161b22", labelcolor="#c9d1d9", fontsize=8)

        fig.suptitle(f"Ensemble — Régimen: {regime.upper()}", color="#c9d1d9",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        self._log_figure("ensemble/model_comparison", fig)
        self._log({}, commit=True)

    # ──────────────────────────────────────────────────────
    # FASE 6 — Portafolio
    # ──────────────────────────────────────────────────────

    def log_portfolio(self, items: list[dict], total_expected: float,
                      investment: float, regime: str,
                      all_metrics: dict) -> None:
        """
        Loguea el portafolio final con señales, pesos, MC y dashboard completo.
        """
        if not self._enabled or not items:
            return

        total_return_pct = (total_expected / investment - 1) * 100

        # Métricas escalares del portafolio
        self._log({
            "portfolio/investment":       investment,
            "portfolio/expected_value":   total_expected,
            "portfolio/expected_return":  total_return_pct,
            "portfolio/n_positions":      len(items),
            "portfolio/regime":           regime,
            "portfolio/n_buy":  sum(1 for i in items if i["signal"] == "BUY"),
            "portfolio/n_sell": sum(1 for i in items if i["signal"] == "SELL"),
            "portfolio/n_hold": sum(1 for i in items if i["signal"] == "HOLD"),
            "portfolio/avg_beta":     float(np.mean([i.get("beta",     1.0) for i in items])),
            "portfolio/avg_sentiment": float(np.mean([i.get("sentiment", 0.0) for i in items])),
        }, commit=False)

        # Tabla de posiciones
        rows = []
        for item in items:
            mc        = item.get("mc", {})
            stop_info = item.get("stop_info", {})
            rows.append({
                "ticker":       item["ticker"],
                "signal":       item["signal"],
                "score":        round(float(item.get("score",     0)), 4),
                "prob_buy":     round(float(item.get("prob_buy",  0)), 4),
                "price":        round(float(item.get("price",     0)), 2),
                "weight_pct":   round(float(item.get("weight",    0)) * 100, 2),
                "allocated_$":  round(float(item.get("allocated", 0)), 2),
                "mc_return_%":  round(float(mc.get("expected_ret",  0)), 2),
                "var_95_%":     round(float(mc.get("var_95",        0)), 2),
                "prob_positive": round(float(mc.get("prob_positive", 0)), 1),
                "beta":         round(float(item.get("beta",         1)), 3),
                "sentiment":    round(float(item.get("sentiment",    0)), 4),
                "stop_loss":    round(float(stop_info.get("stop_loss", 0)), 2),
                "sharpe":       round(float(item.get("sharpe",       0)), 3),
            })
        df_portfolio = pd.DataFrame(rows)
        self._log_table("portfolio/positions", df_portfolio)

        # Dashboard del portafolio
        fig = self._build_portfolio_figure(items, total_expected,
                                            investment, regime, all_metrics)
        self._log_figure("portfolio/dashboard", fig)

        # Gráfico de pesos (pie chart)
        fig2, (ax_pie, ax_mc) = plt.subplots(1, 2, figsize=(11, 5),
                                              facecolor="#0d1117")
        for ax in [ax_pie, ax_mc]:
            ax.set_facecolor("#161b22")
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")

        # Pie de pesos
        weights  = [i["weight"] for i in items]
        tickers  = [i["ticker"] for i in items]
        palette  = ["#58a6ff", "#3fb950", "#bc8cff", "#e3b341", "#f85149", "#79c0ff"]
        ax_pie.pie(weights, labels=tickers,
                   colors=palette[:len(items)],
                   autopct="%1.1f%%", textprops={"color": "#c9d1d9"},
                   wedgeprops={"edgecolor": "#0d1117"})
        ax_pie.set_title("Pesos HRP+Kelly", color="#c9d1d9")

        # MC retorno esperado vs VaR
        mc_ret = [i["mc"].get("expected_ret", 0) for i in items]
        mc_var = [i["mc"].get("var_95",       0) for i in items]
        x      = np.arange(len(items))
        ax_mc.bar(x - 0.2, mc_ret, 0.35, label="Retorno MC %", color="#58a6ff", alpha=0.85)
        ax_mc.bar(x + 0.2, mc_var, 0.35, label="VaR 95 %",     color="#f85149", alpha=0.85)
        ax_mc.axhline(0, color="#8b949e", linewidth=0.5, alpha=0.4)
        ax_mc.set_xticks(x); ax_mc.set_xticklabels(tickers, color="#c9d1d9", fontsize=8)
        ax_mc.set_title("Monte Carlo vs VaR por posición", color="#c9d1d9")
        ax_mc.tick_params(colors="#8b949e")
        ax_mc.legend(facecolor="#161b22", labelcolor="#c9d1d9", fontsize=8)

        fig2.suptitle(f"Portafolio — {len(items)} posiciones  |  "
                      f"Retorno esperado: {total_return_pct:+.2f}%",
                      color="#c9d1d9", fontsize=11, fontweight="bold")
        plt.tight_layout()
        self._log_figure("portfolio/weights_and_mc", fig2)

        self._log({}, commit=True)
        print(f"  [W&B] ✓ Portafolio logueado ({len(items)} posiciones, "
              f"retorno={total_return_pct:+.2f}%)")

    # ──────────────────────────────────────────────────────
    # Dashboard privado (idéntico al de main.py pero
    # renderizado off-screen para W&B)
    # ──────────────────────────────────────────────────────

    def _build_portfolio_figure(self, items, total_expected,
                                 investment, regime, metrics) -> plt.Figure:
        CARD   = "#161b22"; GREEN  = "#3fb950"; RED    = "#f85149"
        BLUE   = "#58a6ff"; YELLOW = "#e3b341"; PURPLE = "#bc8cff"
        TEXT   = "#c9d1d9"; MUTED  = "#8b949e"; ACCENT = "#1f6feb"

        fig = plt.figure(figsize=(20, 11), facecolor="#0d1117")
        gs  = gridspec.GridSpec(3, 3, figure=fig,
                                left=0.03, right=0.98,
                                top=0.93, bottom=0.06,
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

        from matplotlib.patches import FancyBboxPatch
        ax_port.set_xlim(0, 10); ax_port.set_ylim(0, 10); ax_port.axis("off")
        total_r = (total_expected / investment - 1) * 100
        rc      = GREEN if total_r >= 0 else RED
        n_items = min(len(items), 5)

        ax_port.text(5, 9.65, "PORTAFOLIO SUGERIDO", ha="center", va="top",
                     fontsize=13, fontweight="bold", color=TEXT, fontfamily="monospace")
        ax_port.add_patch(FancyBboxPatch((0.3, 8.45), 9.4, 0.72,
            boxstyle="round,pad=0.1", facecolor=ACCENT, edgecolor="none", alpha=0.25))
        ax_port.text(5, 8.93, f"Valor esperado: ${total_expected:,.2f}",
                     ha="center", va="center", fontsize=11, color=TEXT, fontweight="bold")
        ax_port.text(5, 8.63, f"Retorno MC: {total_r:+.2f}%  |  Régimen: {regime.upper()}",
                     ha="center", va="center", fontsize=10, color=rc, fontweight="bold")

        step = 8.3 / max(n_items, 1)
        for i, item in enumerate(items[:n_items]):
            y0  = 8.2 - i * step; h_c = step - 0.1
            sc  = GREEN if item["signal"] == "BUY" else (RED if item["signal"] == "SELL" else YELLOW)
            mc  = item.get("mc", {}); ec = GREEN if mc.get("expected_ret", 0) >= 0 else RED
            ax_port.add_patch(FancyBboxPatch((0.3, y0-h_c), 9.4, h_c,
                boxstyle="round,pad=0.06", facecolor="#21262d", edgecolor="#30363d", linewidth=1))
            ax_port.text(0.65, y0 - 0.18, item["ticker"],
                         fontsize=12, fontweight="bold", color=TEXT, va="top")
            ax_port.text(9.6,  y0 - 0.22, item["signal"],
                         fontsize=9, fontweight="bold", color=sc, va="top", ha="right")
            conf = item.get("prob_buy", 0.5); by = y0 - h_c * 0.55
            ax_port.add_patch(FancyBboxPatch((0.65, by), 8.6, 0.12,
                boxstyle="round,pad=0.02", facecolor="#30363d", edgecolor="none"))
            ax_port.add_patch(FancyBboxPatch((0.65, by), 8.6 * min(conf, 1), 0.12,
                boxstyle="round,pad=0.02", facecolor=GREEN, edgecolor="none", alpha=0.8))
            stop = item.get("stop_info", {})
            ax_port.text(0.65, y0 - h_c * 0.78,
                         f"${item['price']:>7.2f}  |  ${item['allocated']:>7,.0f}  "
                         f"({item['weight']*100:.0f}%)  |  Stop: ${stop.get('stop_loss',0):.2f}",
                         fontsize=7.5, color=MUTED, va="top", fontfamily="monospace")
            ax_port.text(0.65, y0 - h_c * 0.95,
                         f"MC: {mc.get('expected_ret',0):+.1f}%  "
                         f"VaR: {mc.get('var_95',0):+.1f}%  Beta:{item['beta']:.2f}",
                         fontsize=7.5, color=ec, va="top", fontfamily="monospace")

        # Barras F1
        ax_acc.set_title("F1 por modelo", color=TEXT, fontsize=9, pad=6)
        ax_acc.tick_params(colors=MUTED, labelsize=7)
        lbs  = ["TFT", "TCN", "XGB", "Ens", "Buy", "Sell"]
        vals = [metrics.get("nn_f1", 0), metrics.get("tcn_f1", 0),
                metrics.get("xgb_f1", 0), metrics.get("f1_macro", 0),
                metrics.get("buy_accuracy", 0), metrics.get("sell_accuracy", 0)]
        cols = [BLUE, PURPLE, YELLOW, GREEN, GREEN, RED]
        bars = ax_acc.bar(lbs, vals, color=cols, alpha=0.85, width=0.6)
        ax_acc.set_ylim(0, 1)
        ax_acc.axhline(0.33, color=MUTED, linewidth=0.8, linestyle="--", alpha=0.5)
        for bar, val in zip(bars, vals):
            ax_acc.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f"{val*100:.0f}%", ha="center", va="bottom", fontsize=7, color=TEXT)

        # Scores
        ax_scores.set_title("Score Ensemble", color=TEXT, fontsize=9, pad=6)
        ax_scores.tick_params(colors=MUTED, labelsize=7)
        tl = [it["ticker"] for it in items[:n_items]]
        sl = [it["score"]  for it in items[:n_items]]
        bc = [GREEN if s > 0.1 else (RED if s < -0.1 else YELLOW) for s in sl]
        bars = ax_scores.bar(tl, sl, color=bc, alpha=0.85, width=0.6)
        ax_scores.axhline(0, color=MUTED, linewidth=0.5, alpha=0.3)
        for bar, val in zip(bars, sl):
            ax_scores.text(bar.get_x() + bar.get_width()/2,
                           bar.get_height() + (0.005 if val >= 0 else -0.025),
                           f"{val:+.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)

        # MC plot
        ax_mc.set_title("MC Retorno vs VaR 95%", color=TEXT, fontsize=9, pad=6)
        ax_mc.tick_params(colors=MUTED, labelsize=7)
        x_mc = np.arange(n_items)
        er = [items[i]["mc"].get("expected_ret", 0) for i in range(n_items)]
        vr = [items[i]["mc"].get("var_95",       0) for i in range(n_items)]
        ax_mc.bar(x_mc - 0.2, er, 0.35, color=BLUE,  alpha=0.85, label="Retorno")
        ax_mc.bar(x_mc + 0.2, vr, 0.35, color=RED,   alpha=0.85, label="VaR")
        ax_mc.axhline(0, color=MUTED, linewidth=0.5, alpha=0.4)
        ax_mc.set_xticks(x_mc); ax_mc.set_xticklabels(tl, fontsize=7)
        ax_mc.legend(fontsize=6, facecolor=CARD, labelcolor=TEXT)

        # Risk matrix
        ax_risk.set_title("Beta vs Retorno MC", color=TEXT, fontsize=9, pad=6)
        ax_risk.tick_params(colors=MUTED, labelsize=7)
        for item in items[:n_items]:
            c = GREEN if item["mc"].get("expected_ret", 0) > 0 else RED
            ax_risk.scatter(item["beta"], item["mc"].get("expected_ret", 0),
                            s=item["weight"]*2000, color=c, alpha=0.8, zorder=5)
            ax_risk.annotate(item["ticker"],
                             (item["beta"], item["mc"].get("expected_ret", 0)),
                             textcoords="offset points", xytext=(5, 5),
                             fontsize=8, color=TEXT)
        ax_risk.axhline(0, color=MUTED, linewidth=0.5, alpha=0.4)
        ax_risk.axvline(1, color=MUTED, linewidth=0.5, linestyle="--", alpha=0.4)

        # Sentiment
        ax_sent.set_title("Sentiment FinBERT", color=TEXT, fontsize=9, pad=6)
        ax_sent.tick_params(colors=MUTED, labelsize=7)
        sv  = [it.get("sentiment", 0) for it in items[:n_items]]
        sc2 = [GREEN if s > 0.1 else (RED if s < -0.1 else YELLOW) for s in sv]
        ax_sent.bar(tl, sv, color=sc2, alpha=0.85, width=0.6)
        ax_sent.set_ylim(-1, 1)

        # Régimen
        ax_regime.axis("off")
        rc2 = GREEN if regime == "bull" else (RED if regime == "bear" else YELLOW)
        ax_regime.text(0.5, 0.6, regime.upper(), ha="center", va="center",
                       fontsize=36, fontweight="bold", color=rc2,
                       transform=ax_regime.transAxes)
        ax_regime.text(0.5, 0.35,
                       {"bull": "Alcista", "bear": "Bajista", "lateral": "Lateral"}.get(regime, ""),
                       ha="center", va="center", fontsize=9, color=MUTED,
                       transform=ax_regime.transAxes)

        fig.text(0.5, 0.97,
                 "ULTIMATE TRADER  |  TFT + TCN + XGBoost + HMM + HRP + Kelly + FinBERT",
                 ha="center", fontsize=10, fontweight="bold", color=TEXT,
                 fontfamily="monospace")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        return fig


# ── Singleton global ──────────────────────────────────────
tracker = WandbTracker()