"""
models/hmm.py — Hidden Markov Model para régimen de mercado
============================================================
Detecta el régimen de mercado actual usando un HMM de 3 estados:
  Estado 0: Bajista (bear) — alta volatilidad, retornos negativos
  Estado 1: Lateral       — baja volatilidad, retornos cercanos a 0
  Estado 2: Alcista (bull) — baja/media volatilidad, retornos positivos

El régimen condiciona los pesos del ensemble:
  - Bull:  más peso a TFT (mejor en tendencias largas)
  - Bear:  más peso a XGBoost (más conservador, mejor con macro)
  - Lateral: pesos balanceados

También ajusta el threshold de señal y el sizing de posición.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

try:
    from hmmlearn import hmm as hmmlearn
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    print("  [hmm] hmmlearn no instalado: pip install hmmlearn")

from config import HMM_N_STATES, HMM_N_ITER, HMM_COVARIANCE


# ════════════════════════════════════════════════════════
# Preparación de features para HMM
# ════════════════════════════════════════════════════════

def prepare_hmm_features(close_series: pd.Series) -> np.ndarray:
    """
    Extrae features relevantes para detectar régimen de mercado:
      - Retorno diario
      - Volatilidad realizada (rolling 5d)
      - Magnitud del retorno (volatilidad instantánea)
    """
    ret  = close_series.pct_change().fillna(0)
    vol5 = ret.rolling(5).std().fillna(0)
    mag  = ret.abs()

    X = np.column_stack([ret.values, vol5.values, mag.values]).astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


# ════════════════════════════════════════════════════════
# Modelo HMM
# ════════════════════════════════════════════════════════

class MarketRegimeHMM:
    """
    HMM gaussiano para detección de régimen de mercado.
    Usa covarianza 'full' para capturar correlaciones entre features.
    """

    def __init__(self, n_states: int = HMM_N_STATES):
        self.n_states = n_states
        self.model    = None
        self.state_map = {}    # {estado_hmm: nombre_régimen}
        self._is_fitted = False

    def fit(self, close_series: pd.Series) -> "MarketRegimeHMM":
        """
        Entrena el HMM sobre el histórico de SPY (o cualquier índice).
        Asigna automáticamente nombres a los estados según volatilidad media.
        """
        if not HMM_AVAILABLE:
            print("  [hmm] hmmlearn no disponible — usando régimen EMA simple")
            self._is_fitted = False
            return self

        X = prepare_hmm_features(close_series)

        try:
            self.model = hmmlearn.GaussianHMM(
                n_components=self.n_states,
                covariance_type=HMM_COVARIANCE,
                n_iter=HMM_N_ITER,
                random_state=42,
                tol=1e-4,
            )
            self.model.fit(X)
            self._is_fitted = True

            # Nombrar estados por volatilidad media (feature index 1 = vol5)
            state_vols = [self.model.means_[s][1] for s in range(self.n_states)]
            sorted_states = np.argsort(state_vols)   # menor vol → mayor vol

            # El estado de menor volatilidad con retorno + = bull
            # El estado de mayor volatilidad = bear
            # El del medio = lateral
            for rank, state_id in enumerate(sorted_states):
                mean_ret = self.model.means_[state_id][0]
                if rank == 0:
                    self.state_map[state_id] = "bull" if mean_ret > 0 else "lateral"
                elif rank == len(sorted_states) - 1:
                    self.state_map[state_id] = "bear"
                else:
                    self.state_map[state_id] = "lateral"

            print(f"  [hmm] Entrenado | Estados: {self.state_map}")

        except Exception as e:
            print(f"  [hmm] Error entrenando: {e}")
            self._is_fitted = False

        return self

    def predict_regime(self, close_series: pd.Series) -> pd.Series:
        """
        Predice el régimen para cada día de la serie.
        Retorna Serie con valores 'bull', 'bear', 'lateral'.
        """
        if not self._is_fitted or self.model is None:
            return self._ema_fallback(close_series)

        X = prepare_hmm_features(close_series)
        try:
            states      = self.model.predict(X)
            regime_names = pd.Series(
                [self.state_map.get(s, "lateral") for s in states],
                index=close_series.index,
            )
            return regime_names
        except Exception:
            return self._ema_fallback(close_series)

    def get_current_regime(self, close_series: pd.Series) -> str:
        """Retorna el régimen del último punto de la serie."""
        regimes = self.predict_regime(close_series)
        return str(regimes.iloc[-1])

    def get_regime_posterior(self, close_series: pd.Series) -> np.ndarray:
        """
        Retorna las probabilidades posteriores del último estado.
        Array (n_states,) — útil para pesos suaves en el ensemble.
        """
        if not self._is_fitted or self.model is None:
            return np.array([1/self.n_states] * self.n_states)

        X = prepare_hmm_features(close_series)
        try:
            log_posteriors = self.model.predict_proba(X)
            return log_posteriors[-1]   # último timestep
        except Exception:
            return np.array([1/self.n_states] * self.n_states)

    @staticmethod
    def _ema_fallback(close_series: pd.Series) -> pd.Series:
        """Fallback simple: EMA20 vs EMA50."""
        ema20  = close_series.ewm(span=20, adjust=False).mean()
        ema50  = close_series.ewm(span=50, adjust=False).mean()
        regime = pd.Series("lateral", index=close_series.index)
        regime[ema20 > ema50 * 1.005] = "bull"
        regime[ema20 < ema50 * 0.995] = "bear"
        return regime


# ════════════════════════════════════════════════════════
# Ensemble weights por régimen
# ════════════════════════════════════════════════════════

def get_regime_weights(regime: str) -> dict[str, float]:
    """
    Retorna pesos sugeridos para el meta-learner según el régimen.
    Lógica:
      - Bull:    TFT captura bien las tendencias largas → más peso
      - Bear:    XGBoost + macro más conservador → más peso
      - Lateral: pesos balanceados
    """
    weights = {
        "bull":    {"tft": 0.50, "tcn": 0.30, "xgb": 0.20},
        "bear":    {"tft": 0.25, "tcn": 0.30, "xgb": 0.45},
        "lateral": {"tft": 0.35, "tcn": 0.35, "xgb": 0.30},
    }
    return weights.get(regime, weights["lateral"])


def get_regime_threshold_bonus(regime: str, base_vix: float = 0.0) -> float:
    """
    Bonus al threshold de señal según régimen y VIX.
    En bear market o alta volatilidad, exigimos más confianza para señalar.
    """
    from config import HIGH_VOL_THRESHOLD_BONUS, HIGH_VIX_LEVEL
    bonus = 0.0
    if regime == "bear":
        bonus += 0.05
    if base_vix > HIGH_VIX_LEVEL:
        bonus += HIGH_VOL_THRESHOLD_BONUS
    return bonus
