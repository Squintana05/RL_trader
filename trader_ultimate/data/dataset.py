"""
data/dataset.py — Dataset PyTorch + Purged TimeSeriesSplit
===========================================================
Dos componentes críticos:

1. PurgedTimeSeriesSplit:
   Implementa la validación cruzada de López de Prado (2018).
   Agrega un "embargo gap" entre train y test para asegurar que
   ninguna etiqueta del set de test tenga información del futuro
   que solape con el set de entrenamiento.
   Esto elimina el data leakage temporal presente en las versiones
   anteriores (trader.py, rl_trader.py, trading.py).

2. MarketDataset:
   - Normalización Z-score LOCAL por ventana (no global)
     → evita que estadísticas del futuro contaminen ventanas pasadas
   - Soporte para WeightedRandomSampler (clases desbalanceadas)
   - Labels: 0=SELL, 1=HOLD, 2=BUY
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import TimeSeriesSplit

from config import WINDOW, HORIZON, THRESHOLD, EMBARGO_GAP, N_FOLDS


# ════════════════════════════════════════════════════════
# ETIQUETADO SUPERVISADO
# BUY=2, HOLD=1, SELL=0
# ════════════════════════════════════════════════════════

def make_labels(close_prices: np.ndarray,
                horizon: int = HORIZON,
                threshold: float = THRESHOLD) -> np.ndarray:
    """
    Etiqueta cada punto t según el retorno en t+horizon:
      retorno > +threshold  → BUY  (2)
      retorno < -threshold  → SELL (0)
      |retorno| <= threshold → HOLD (1)

    Los últimos `horizon` puntos no pueden etiquetarse y se marcan como HOLD.
    """
    n      = len(close_prices)
    labels = np.full(n, 1, dtype=np.int64)   # HOLD por defecto

    for i in range(n - horizon):
        p0  = close_prices[i]
        pt  = close_prices[i + horizon]
        ret = (pt - p0) / (p0 + 1e-9)

        if ret > threshold:
            labels[i] = 2   # BUY
        elif ret < -threshold:
            labels[i] = 0   # SELL
        # else: queda HOLD (1)

    return labels


# ════════════════════════════════════════════════════════
# PURGED TIME SERIES SPLIT (López de Prado, 2018)
# ════════════════════════════════════════════════════════

class PurgedTimeSeriesSplit:
    """
    TimeSeriesSplit con embargo gap.

    El embargo elimina los primeros `embargo_gap` índices del set de test
    para evitar que etiquetas que se solapan con el entrenamiento
    contaminen la evaluación.

    Uso:
        splitter = PurgedTimeSeriesSplit(n_splits=5, embargo_gap=14)
        for train_idx, test_idx in splitter.split(X):
            ...
    """

    def __init__(self, n_splits: int = N_FOLDS,
                 embargo_gap: int = EMBARGO_GAP):
        self.n_splits    = n_splits
        self.embargo_gap = embargo_gap
        self._tss        = TimeSeriesSplit(n_splits=n_splits)

    def split(self, X, y=None, groups=None):
        for train_idx, test_idx in self._tss.split(X):
            # Eliminar del test los primeros embargo_gap índices
            # (evita que labels que se calcularon con datos del train contaminen el test)
            embargoed_test = test_idx[test_idx > train_idx[-1] + self.embargo_gap]
            if len(embargoed_test) == 0:
                continue
            yield train_idx, embargoed_test

    def get_n_splits(self):
        return self.n_splits


# ════════════════════════════════════════════════════════
# MARKET DATASET
# ════════════════════════════════════════════════════════

class MarketDataset(Dataset):
    """
    Dataset PyTorch para series temporales de mercado.

    Normalización LOCAL por ventana:
      Para cada muestra i, calcula mean/std SOLO sobre los datos
      de la ventana [i-window, i]. Nunca usa estadísticas del futuro.

    Parámetros:
      feat_array : (N, F) float32 — features en escala original
      labels     : (N,) int64    — 0=SELL, 1=HOLD, 2=BUY
      window     : int           — longitud de la ventana de entrada
      indices    : list[int]     — índices válidos (se filtran NaN)
    """

    def __init__(self, feat_array: np.ndarray, labels: np.ndarray,
                 window: int = WINDOW):
        self.X      = feat_array
        self.labels = labels
        self.window = window

        # Solo incluir índices donde la ventana no tiene NaN
        self.indices = [
            i for i in range(window, len(feat_array) - HORIZON)
            if not np.any(np.isnan(feat_array[i - window:i]))
               and not np.any(np.isinf(feat_array[i - window:i]))
        ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i   = self.indices[idx]
        x   = self.X[i - self.window:i].copy()

        # Limpieza residual
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        # Normalización Z-score LOCAL por ventana y por feature
        mean = x.mean(axis=0, keepdims=True)
        std  = x.std(axis=0,  keepdims=True) + 1e-9
        x    = (x - mean) / std

        # Segunda limpieza post-normalización (por si std ≈ 0 en features constantes)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        return (
            torch.tensor(x,              dtype=torch.float32),
            torch.tensor(self.labels[i], dtype=torch.long),
        )

    def get_sample_weights(self) -> torch.Tensor:
        """
        Pesos por muestra para WeightedRandomSampler.
        Balancea las tres clases (SELL, HOLD, BUY) inversamente
        proporcional a su frecuencia.
        """
        label_list   = [self.labels[i] for i in self.indices]
        class_counts = np.bincount(label_list, minlength=3).astype(np.float32)
        class_counts = np.maximum(class_counts, 1.0)   # evitar división por cero
        class_weight = 1.0 / class_counts
        sample_w = np.array([class_weight[l] for l in label_list], dtype=np.float32)
        return torch.tensor(sample_w, dtype=torch.float32)

    def class_distribution(self) -> dict:
        """Retorna distribución de clases (útil para diagnóstico)."""
        label_list = [self.labels[i] for i in self.indices]
        counts = np.bincount(label_list, minlength=3)
        total  = len(label_list)
        return {
            "SELL": int(counts[0]), "SELL%": counts[0]/total*100,
            "HOLD": int(counts[1]), "HOLD%": counts[1]/total*100,
            "BUY":  int(counts[2]), "BUY%":  counts[2]/total*100,
            "total": total,
        }


# ════════════════════════════════════════════════════════
# CONSTRUCCIÓN DE SPLITS MULTI-TICKER
# ════════════════════════════════════════════════════════

def build_multiticker_splits(
        ticker_data: list[tuple[np.ndarray, np.ndarray]],
        n_splits: int = N_FOLDS,
        embargo_gap: int = EMBARGO_GAP,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """
    Construye splits de entrenamiento y validación para múltiples tickers.

    Para cada ticker aplica PurgedTimeSeriesSplit y concatena todos los
    tickers en cada fold. Usa el último fold como conjunto de test final.

    Retorna:
      train_data : [(X_train_fold_k, y_train_fold_k), ...]
      test_data  : [(X_test_fold_k,  y_test_fold_k),  ...]
    """
    splitter = PurgedTimeSeriesSplit(n_splits=n_splits, embargo_gap=embargo_gap)

    # Acumular splits por fold
    folds_train: list[list] = [[] for _ in range(n_splits)]
    folds_test:  list[list] = [[] for _ in range(n_splits)]

    for feat_arr, labels in ticker_data:
        fold_idx = 0
        for train_idx, test_idx in splitter.split(feat_arr):
            folds_train[fold_idx].append((feat_arr[train_idx], labels[train_idx]))
            folds_test[fold_idx].append( (feat_arr[test_idx],  labels[test_idx]))
            fold_idx += 1
            if fold_idx >= n_splits:
                break

    # Concatenar por fold
    train_data, test_data = [], []
    for k in range(n_splits):
        if folds_train[k]:
            X_tr = np.concatenate([x for x, _ in folds_train[k]], axis=0)
            y_tr = np.concatenate([y for _, y in folds_train[k]], axis=0)
            X_te = np.concatenate([x for x, _ in folds_test[k]],  axis=0)
            y_te = np.concatenate([y for _, y in folds_test[k]],   axis=0)
            train_data.append((X_tr, y_tr))
            test_data.append( (X_te, y_te))

    return train_data, test_data


def get_final_train_test(
        ticker_data: list[tuple[np.ndarray, np.ndarray]],
        embargo_gap: int = EMBARGO_GAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split simple train/test para entrenamiento final (80/20 con embargo).
    Usa todos los tickers concatenados.
    """
    all_X_train, all_y_train = [], []
    all_X_test,  all_y_test  = [], []

    for feat_arr, labels in ticker_data:
        n     = len(feat_arr)
        split = int(n * 0.80)
        # El embargo elimina los puntos entre train y test
        test_start = min(split + embargo_gap, n - 1)

        all_X_train.append(feat_arr[:split])
        all_y_train.append(labels[:split])
        all_X_test.append( feat_arr[test_start:])
        all_y_test.append(  labels[test_start:])

    X_train = np.concatenate(all_X_train, axis=0)
    y_train = np.concatenate(all_y_train, axis=0)
    X_test  = np.concatenate(all_X_test,  axis=0)
    y_test  = np.concatenate(all_y_test,  axis=0)

    return X_train, y_train, X_test, y_test
