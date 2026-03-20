"""
models/xgboost_model.py — XGBoost + SHAP explainability
=========================================================
XGBoost es complementario a TFT y TCN: opera sobre el último
vector de features (no sobre la secuencia completa), lo que lo
hace eficiente para capturar relaciones no-lineales entre features
estáticos/macro sin el costo de procesar la secuencia entera.

Ventajas en este contexto:
  - Maneja features macro (VIX, fed_rate, beta) mejor que redes temporales
  - SHAP permite detectar qué features drivean cada señal
  - Robusto a outliers y features con distribuciones raras
  - Feature importance detecta drift en producción

Nota: XGBoost no usa la secuencia completa, solo el ÚLTIMO timestep
(el estado actual del mercado). Esto es complementario al TFT/TCN.
"""

import numpy as np
import warnings
warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("  [xgb] XGBoost no instalado: pip install xgboost")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from config import XGB_PARAMS, WINDOW


# ════════════════════════════════════════════════════════
# Preparación de datos para XGBoost
# (aplana el último timestep de cada ventana)
# ════════════════════════════════════════════════════════

def prepare_xgb_features(feat_array: np.ndarray,
                           labels: np.ndarray,
                           window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """
    Extrae el ÚLTIMO vector de features de cada ventana válida.
    XGBoost recibe (N_samples, num_features) — no secuencias.

    Esto captura el estado actual del mercado sin procesar historia.
    """
    from config import HORIZON
    X_list, y_list = [], []

    for i in range(window, len(feat_array) - HORIZON):
        window_data = feat_array[i - window:i]
        if np.any(np.isnan(window_data)) or np.any(np.isinf(window_data)):
            continue

        # Usar el último timestep + estadísticas de resumen de la ventana
        last_feat  = feat_array[i - 1]                      # estado actual
        window_mean = window_data.mean(axis=0)               # media histórica
        window_std  = window_data.std(axis=0)                # volatilidad histórica
        window_min  = window_data.min(axis=0)
        window_max  = window_data.max(axis=0)
        trend       = feat_array[i-1] - feat_array[i-window] # tendencia total

        combined = np.concatenate([last_feat, window_mean, window_std,
                                    window_min, window_max, trend])
        combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)

        X_list.append(combined)
        y_list.append(labels[i])

    if not X_list:
        return np.array([]), np.array([])

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


def get_xgb_feature_names(base_feature_names: list[str]) -> list[str]:
    """Genera nombres para los features expandidos de XGBoost."""
    suffixes = ["last", "mean", "std", "min", "max", "trend"]
    names = []
    for suffix in suffixes:
        names.extend([f"{f}_{suffix}" for f in base_feature_names])
    return names


# ════════════════════════════════════════════════════════
# Modelo XGBoost
# ════════════════════════════════════════════════════════

class XGBoostModel:
    """Wrapper del clasificador XGBoost con SHAP integrado."""

    def __init__(self, feature_names: list[str] | None = None):
        self.model         = None
        self.feature_names = feature_names
        self.shap_explainer = None

        if not XGB_AVAILABLE:
            raise ImportError("XGBoost no está instalado.")

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray) -> dict:
        """
        Entrena XGBoost con early stopping en el set de validación.
        """
        params = dict(XGB_PARAMS)
        params["tree_method"] = "hist"

        self.model = xgb.XGBClassifier(**params)

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        preds      = self.model.predict(X_val)
        from sklearn.metrics import f1_score, accuracy_score
        f1  = f1_score(y_val, preds, average="macro", zero_division=0)
        acc = accuracy_score(y_val, preds)

        per_class = f1_score(y_val, preds, average=None, zero_division=0)

        metrics = {
            "xgb_f1":       float(f1),
            "xgb_accuracy": float(acc),
            "xgb_sell_f1":  float(per_class[0]) if len(per_class) > 0 else 0,
            "xgb_hold_f1":  float(per_class[1]) if len(per_class) > 1 else 0,
            "xgb_buy_f1":   float(per_class[2]) if len(per_class) > 2 else 0,
        }
        print(f"  [XGB] F1={f1:.4f} | Acc={acc:.4f}")

        # Inicializar SHAP explainer
        if SHAP_AVAILABLE:
            try:
                self.shap_explainer = shap.TreeExplainer(self.model)
                print("  [XGB] SHAP explainer inicializado")
            except Exception as e:
                print(f"  [XGB] SHAP skip: {e}")

        return metrics

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Retorna probabilidades para cada clase.
        X puede ser 1D (un sample) o 2D (batch).
        """
        if self.model is None:
            n = 1 if X.ndim == 1 else len(X)
            return np.full((n, 3), 1/3)

        if X.ndim == 1:
            X = X.reshape(1, -1)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return self.model.predict_proba(X)

    def get_shap_values(self, X: np.ndarray,
                        max_samples: int = 200) -> np.ndarray | None:
        """
        Calcula SHAP values para diagnóstico e interpretabilidad.
        Retorna array (samples, features, classes) o None.
        """
        if self.shap_explainer is None or not SHAP_AVAILABLE:
            return None
        try:
            X_sample = X[:max_samples] if len(X) > max_samples else X
            X_sample = np.nan_to_num(X_sample, nan=0.0, posinf=0.0, neginf=0.0)
            shap_vals = self.shap_explainer.shap_values(X_sample)
            return np.array(shap_vals)
        except Exception as e:
            print(f"  [XGB] SHAP error: {e}")
            return None

    def get_top_features(self, n: int = 10) -> list[tuple[str, float]]:
        """
        Retorna los N features más importantes según XGBoost.
        Útil para detectar feature drift en producción.
        """
        if self.model is None:
            return []
        importance = self.model.feature_importances_
        if self.feature_names and len(self.feature_names) == len(importance):
            pairs = list(zip(self.feature_names, importance))
        else:
            pairs = [(f"f{i}", v) for i, v in enumerate(importance)]
        return sorted(pairs, key=lambda x: x[1], reverse=True)[:n]

    def save(self, path: str) -> None:
        if self.model:
            self.model.save_model(path)

    def load(self, path: str) -> None:
        self.model = xgb.XGBClassifier()
        self.model.load_model(path)


# ════════════════════════════════════════════════════════
# Función de entrenamiento de alto nivel
# ════════════════════════════════════════════════════════

def train_xgboost(X_train_seq: np.ndarray, y_train: np.ndarray,
                   X_test_seq: np.ndarray,  y_test: np.ndarray,
                   feature_names: list[str] | None = None) -> tuple["XGBoostModel", dict]:
    """
    Pipeline completo de entrenamiento XGBoost:
      1. Aplanar secuencias → features estáticos (último timestep + stats)
      2. Entrenar con early stopping
      3. Retornar modelo y métricas
    """
    if not XGB_AVAILABLE:
        print("  [XGB] Saltando — XGBoost no disponible")
        return None, {"xgb_f1": 0.0, "xgb_accuracy": 0.0}

    print("\n  [XGB] Preparando features estáticos...")
    X_tr, y_tr = prepare_xgb_features(X_train_seq, y_train)
    X_te, y_te = prepare_xgb_features(X_test_seq,  y_test)

    if len(X_tr) == 0 or len(X_te) == 0:
        print("  [XGB] Datos insuficientes")
        return None, {"xgb_f1": 0.0, "xgb_accuracy": 0.0}

    print(f"  [XGB] Train={len(X_tr)} | Test={len(X_te)} | Features={X_tr.shape[1]}")

    # Generar nombres de features expandidos
    xgb_feat_names = get_xgb_feature_names(feature_names) if feature_names else None

    model = XGBoostModel(feature_names=xgb_feat_names)

    print("  [XGB] Entrenando...")
    metrics = model.fit(X_tr, y_tr, X_te, y_te)

    # Top features para diagnóstico
    top_feats = model.get_top_features(10)
    if top_feats:
        print("  [XGB] Top-5 features:")
        for fname, fimport in top_feats[:5]:
            print(f"    {fname:40s}: {fimport:.4f}")

    return model, metrics
