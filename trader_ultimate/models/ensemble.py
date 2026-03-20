"""
models/ensemble.py — Meta-learner con Platt scaling
=====================================================
Combina TFT + TCN + XGBoost en un ensemble por stacking.

Componentes:
  1. Recolección de probabilidades de cada modelo base
  2. Meta-learner: Logistic Regression entrenada sobre esas probs
  3. Platt scaling: calibra las probabilidades finales para que
     P(BUY=0.7) signifique realmente un 70% de acierto histórico
  4. Threshold dinámico: sube en alta volatilidad / bear market
  5. Filtro anti-whipsaw: cooldown mínimo entre señales opuestas

Calibración de probabilidades (Platt scaling):
  Sin calibración, los modelos de clasificación tienden a producir
  probabilidades extremas (0.9+) que no corresponden a su accuracy real.
  Platt scaling ajusta una función sigmoide post-entrenamiento para
  que las probabilidades sean confiables.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model  import LogisticRegression
from sklearn.calibration   import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics       import f1_score, accuracy_score

from config import (
    BASE_SIGNAL_THRESHOLD, SIGNAL_COOLDOWN_DAYS, WINDOW,
)
from models.hmm import get_regime_weights, get_regime_threshold_bonus


# ════════════════════════════════════════════════════════
# Meta-learner
# ════════════════════════════════════════════════════════

class EnsembleMetaLearner:
    """
    Meta-learner de stacking para combinar TFT, TCN y XGBoost.

    Entrenamiento:
      1. Usar las probabilidades de los modelos base sobre el set de
         validación como features del meta-learner (out-of-fold predictions)
      2. Entrenar Logistic Regression calibrada (Platt scaling) con esas probs
      3. El meta-learner aprende cuándo confiar más en cada modelo base

    Inferencia:
      1. Obtener probs de cada modelo base
      2. Concatenar y pasar por el meta-learner
      3. Aplicar threshold dinámico
      4. Aplicar filtro anti-whipsaw
    """

    def __init__(self):
        self.meta_model  = None
        self.scaler      = StandardScaler()
        self._last_signal: dict[str, tuple[str, datetime]] = {}
        self._is_fitted  = False

    def _build_meta_features(self,
                              probs_tft: np.ndarray,
                              probs_tcn: np.ndarray,
                              probs_xgb: np.ndarray,
                              regime_weights: dict[str, float]) -> np.ndarray:
        """
        Construye el vector de features para el meta-learner:
          [probs_tft × 3, probs_tcn × 3, probs_xgb × 3,
           weighted_avg × 3, score_buy, score_sell, max_conf]
        Total: 9 probs base + 3 weighted avg + 3 extra = 15 features
        """
        wt  = regime_weights.get("tft", 0.33)
        wc  = regime_weights.get("tcn", 0.33)
        wx  = regime_weights.get("xgb", 0.34)

        weighted_avg = (wt * probs_tft + wc * probs_tcn + wx * probs_xgb)

        score_buy  = float(weighted_avg[2] - weighted_avg[0])  # BUY - SELL
        score_sell = float(weighted_avg[0] - weighted_avg[2])  # SELL - BUY
        max_conf   = float(np.max(weighted_avg))

        return np.concatenate([
            probs_tft, probs_tcn, probs_xgb,
            weighted_avg,
            [score_buy, score_sell, max_conf],
        ])

    def fit(self,
            tft_probs_val:  np.ndarray,   # (N, 3)
            tcn_probs_val:  np.ndarray,   # (N, 3)
            xgb_probs_val:  np.ndarray,   # (N, 3)
            y_val:          np.ndarray,   # (N,)
            regime_weights: dict[str, float] | None = None) -> dict:
        """
        Entrena el meta-learner sobre predicciones out-of-fold.
        """
        if regime_weights is None:
            regime_weights = {"tft": 0.33, "tcn": 0.33, "xgb": 0.34}

        # Construir matriz de meta-features
        meta_X = np.array([
            self._build_meta_features(
                tft_probs_val[i], tcn_probs_val[i], xgb_probs_val[i],
                regime_weights,
            )
            for i in range(len(y_val))
        ])

        meta_X_scaled = self.scaler.fit_transform(meta_X)

        # Logistic Regression con Platt scaling (calibración)
        base_lr = LogisticRegression(
            C=1.0, max_iter=500, random_state=42,
            class_weight="balanced", multi_class="multinomial",
        )
        self.meta_model = CalibratedClassifierCV(
            base_lr, method="sigmoid", cv=3,
        )
        self.meta_model.fit(meta_X_scaled, y_val)
        self._is_fitted = True

        preds = self.meta_model.predict(meta_X_scaled)
        f1    = f1_score(y_val, preds, average="macro",  zero_division=0)
        acc   = accuracy_score(y_val, preds)

        per_class = f1_score(y_val, preds, average=None, zero_division=0)
        metrics = {
            "f1_macro":       float(f1),
            "val_accuracy":   float(acc),
            "sell_accuracy":  float(per_class[0]) if len(per_class) > 0 else 0.0,
            "hold_accuracy":  float(per_class[1]) if len(per_class) > 1 else 0.0,
            "buy_accuracy":   float(per_class[2]) if len(per_class) > 2 else 0.0,
        }
        print(f"  [Ensemble] F1 macro={f1:.4f} | Acc={acc:.4f}")
        return metrics

    def predict(self,
                probs_tft: np.ndarray,
                probs_tcn: np.ndarray,
                probs_xgb: np.ndarray,
                regime: str = "lateral",
                ticker: str = "",
                current_date: datetime | None = None) -> dict:
        """
        Genera señal final con confianza, threshold dinámico y anti-whipsaw.

        Retorna:
          signal      : "BUY" | "SELL" | "HOLD"
          prob_buy    : float
          prob_hold   : float
          prob_sell   : float
          score       : float (prob_buy - prob_sell)
          confidence  : float (prob de la clase predicha)
          threshold   : float (threshold dinámico aplicado)
          regime      : str
        """
        reg_weights  = get_regime_weights(regime)
        reg_thresh_b = get_regime_threshold_bonus(regime)

        meta_feat = self._build_meta_features(
            probs_tft, probs_tcn, probs_xgb, reg_weights,
        ).reshape(1, -1)

        if self._is_fitted and self.meta_model is not None:
            meta_feat_sc = self.scaler.transform(meta_feat)
            probs_final  = self.meta_model.predict_proba(meta_feat_sc)[0]
        else:
            # Fallback: promedio ponderado por régimen
            wt = reg_weights["tft"]
            wc = reg_weights["tcn"]
            wx = reg_weights["xgb"]
            probs_final = wt * probs_tft + wc * probs_tcn + wx * probs_xgb

        prob_sell = float(probs_final[0])
        prob_hold = float(probs_final[1])
        prob_buy  = float(probs_final[2])
        score     = prob_buy - prob_sell

        # Threshold dinámico
        threshold = BASE_SIGNAL_THRESHOLD + reg_thresh_b

        # Señal cruda
        if prob_buy >= threshold:
            raw_signal = "BUY"
        elif prob_sell >= threshold:
            raw_signal = "SELL"
        else:
            raw_signal = "HOLD"

        # Filtro anti-whipsaw
        signal = self._apply_cooldown(raw_signal, ticker, current_date)

        return {
            "signal":    signal,
            "prob_buy":  prob_buy,
            "prob_hold": prob_hold,
            "prob_sell": prob_sell,
            "score":     score,
            "confidence": float(np.max(probs_final)),
            "threshold": threshold,
            "regime":    regime,
        }

    def _apply_cooldown(self, signal: str, ticker: str,
                         current_date: datetime | None) -> str:
        """
        Evita señales opuestas en ventanas cortas.
        Si la última señal fue BUY y hace menos de COOLDOWN días
        el modelo quiere SELL, retorna HOLD en su lugar.
        """
        if not ticker or current_date is None:
            return signal

        last = self._last_signal.get(ticker)
        if last is not None:
            last_sig, last_date = last
            days_ago = (current_date - last_date).days

            if days_ago < SIGNAL_COOLDOWN_DAYS:
                if (last_sig == "BUY" and signal == "SELL") or \
                   (last_sig == "SELL" and signal == "BUY"):
                    return "HOLD"   # demasiado pronto para invertir

        # Registrar la nueva señal activa
        if signal != "HOLD":
            self._last_signal[ticker] = (signal, current_date or datetime.now())

        return signal


# ════════════════════════════════════════════════════════
# Colección de probs out-of-fold para entrenar meta-learner
# ════════════════════════════════════════════════════════

def collect_oof_predictions(tft_model,
                              tcn_model,
                              xgb_model,
                              X_val: np.ndarray,
                              y_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Recoge predicciones de cada modelo base sobre el set de validación.
    Retorna (probs_tft, probs_tcn, probs_xgb) cada uno (N, 3).
    """
    from data.dataset import MarketDataset
    from torch.utils.data import DataLoader
    import torch

    ds = MarketDataset(X_val, y_val, window=WINDOW)
    dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)

    # TFT
    tft_probs_list = []
    if tft_model is not None:
        tft_model.eval()
        import torch.nn.functional as F
        with torch.no_grad():
            for xb, _ in dl:
                from config import DEVICE
                logits = tft_model(xb.to(DEVICE))
                tft_probs_list.extend(F.softmax(logits, dim=-1).cpu().numpy())
    tft_probs = np.array(tft_probs_list) if tft_probs_list else np.full((len(ds), 3), 1/3)

    # TCN
    tcn_probs_list = []
    if tcn_model is not None:
        tcn_model.eval()
        import torch.nn.functional as F
        with torch.no_grad():
            for xb, _ in dl:
                from config import DEVICE
                logits = tcn_model(xb.to(DEVICE))
                tcn_probs_list.extend(F.softmax(logits, dim=-1).cpu().numpy())
    tcn_probs = np.array(tcn_probs_list) if tcn_probs_list else np.full((len(ds), 3), 1/3)

    # XGBoost — usa features estáticos (último timestep)
    xgb_probs_list = []
    if xgb_model is not None:
        from models.xgboost_model import prepare_xgb_features
        # Reconstruir indices válidos del dataset
        for i in ds.indices:
            window_data = X_val[i - WINDOW:i]
            last_feat   = X_val[i - 1]
            window_mean = window_data.mean(axis=0)
            window_std  = window_data.std(axis=0)
            window_min  = window_data.min(axis=0)
            window_max  = window_data.max(axis=0)
            trend       = X_val[i-1] - X_val[i-WINDOW]
            combined    = np.concatenate([last_feat, window_mean, window_std,
                                           window_min, window_max, trend])
            combined    = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
            xgb_probs_list.append(xgb_model.predict_proba(combined)[0])
    xgb_probs = np.array(xgb_probs_list) if xgb_probs_list else np.full((len(ds), 3), 1/3)

    # Alinear longitudes (por si los datasets tienen tamaños ligeramente diferentes)
    min_len = min(len(tft_probs), len(tcn_probs), len(xgb_probs))
    return tft_probs[:min_len], tcn_probs[:min_len], xgb_probs[:min_len]
