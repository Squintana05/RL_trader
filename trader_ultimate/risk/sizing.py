"""
risk/sizing.py — Kelly fraccionado + Monte Carlo + stop-loss ATR
=================================================================
Tres capas de gestión de riesgo:

1. Kelly fraccionado (sizing):
   Determina qué fracción del capital asignar a cada posición
   basado en el edge histórico del modelo.
   Usamos 0.25× Kelly (fracción conservadora) para evitar
   ruina en rachas perdedoras.

2. Monte Carlo (simulación de riesgo):
   Simula 10,000 trayectorias usando retornos con distribución
   t-Student (colas pesadas, más realista que normal).
   Calcula: retorno esperado, VaR 95%, CVaR (Expected Shortfall),
   probabilidad de resultado positivo, intervalo de confianza 90%.

3. Stop-loss dinámico ATR:
   Stop = precio_entrada - ATR × multiplicador.
   El ATR captura la volatilidad real del instrumento,
   haciendo el stop adaptativo en lugar de fijo.
   Incluye circuit breaker: pausa automática si drawdown > 15%.
"""

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
import warnings
warnings.filterwarnings("ignore")

from config import (
    KELLY_FRACTION, KELLY_MAX_POSITION,
    MC_SIMULATIONS, VAR_CONFIDENCE,
    ATR_STOP_MULTIPLIER, CIRCUIT_BREAKER_DD,
    HORIZON_DAYS,
)


# ════════════════════════════════════════════════════════
# KELLY FRACCIONADO
# ════════════════════════════════════════════════════════

def kelly_position_size(prob_win: float,
                         win_loss_ratio: float,
                         kelly_fraction: float = KELLY_FRACTION,
                         max_position: float = KELLY_MAX_POSITION) -> float:
    """
    Calcula el tamaño de posición óptimo usando Kelly fraccionado.

    Kelly formula: f* = (p × b - q) / b
    donde:
      p = probabilidad de ganar
      q = 1 - p (probabilidad de perder)
      b = ratio ganancia/pérdida esperada

    Se aplica kelly_fraction para conservadurismo.

    Retorna fracción del capital [0, max_position].
    """
    if prob_win <= 0 or prob_win >= 1 or win_loss_ratio <= 0:
        return 0.0

    p = prob_win
    q = 1 - p
    b = win_loss_ratio

    kelly_full = (p * b - q) / b

    if kelly_full <= 0:
        return 0.0

    # Aplicar fracción conservadora y cap máximo
    size = kelly_full * kelly_fraction
    return float(np.clip(size, 0.0, max_position))


def compute_win_loss_ratio(returns_series: pd.Series) -> float:
    """
    Calcula el ratio ganancia/pérdida promedio desde histórico.
    ratio = mean(|retornos positivos|) / mean(|retornos negativos|)
    """
    pos_returns = returns_series[returns_series > 0]
    neg_returns = returns_series[returns_series < 0]

    if len(pos_returns) == 0 or len(neg_returns) == 0:
        return 1.0

    avg_win  = pos_returns.mean()
    avg_loss = abs(neg_returns.mean())

    return float(avg_win / (avg_loss + 1e-9))


def compute_position_size(prob_buy: float,
                            daily_returns: pd.Series | None,
                            investment: float) -> float:
    """
    Calcula el monto en $ a invertir en un ticker.
    Combina Kelly con la confianza del modelo (prob_buy).
    """
    if daily_returns is not None and len(daily_returns) > 20:
        win_loss = compute_win_loss_ratio(daily_returns)
    else:
        win_loss = 1.5   # supuesto conservador por defecto

    size_fraction = kelly_position_size(prob_buy, win_loss)
    return float(investment * size_fraction)


# ════════════════════════════════════════════════════════
# MONTE CARLO con distribución t-Student
# ════════════════════════════════════════════════════════

def run_monte_carlo(daily_returns: pd.Series | np.ndarray,
                    horizon: int = HORIZON_DAYS,
                    n_simulations: int = MC_SIMULATIONS,
                    confidence: float = VAR_CONFIDENCE) -> dict:
    """
    Simula retornos futuros con distribución t-Student (grados de libertad
    estimados del histórico). Más realista que normal: captura colas pesadas.

    Retorna:
      expected_ret  : retorno esperado (%)
      var_95        : Value at Risk 95% (pérdida máxima con 95% de confianza) (%)
      cvar_95       : Expected Shortfall (pérdida media en el peor 5%) (%)
      prob_positive : probabilidad de retorno positivo (%)
      ci_low        : percentil 5 de la distribución (%)
      ci_high       : percentil 95 de la distribución (%)
      best_case     : percentil 95 escenario (%)
      worst_case    : percentil 5 escenario (%)
    """
    if daily_returns is None or len(daily_returns) < 20:
        return _empty_mc()

    r = np.array(daily_returns, dtype=np.float64)
    r = r[np.isfinite(r)]

    if len(r) < 10:
        return _empty_mc()

    # Estimar parámetros de t-Student
    try:
        df_t, loc_t, scale_t = t_dist.fit(r, floc=np.mean(r))
        df_t = np.clip(df_t, 3, 30)   # limitar grados de libertad
    except Exception:
        df_t, loc_t, scale_t = 5.0, np.mean(r), np.std(r)

    # Simulación Monte Carlo
    rng = np.random.default_rng(42)
    sim_daily = t_dist.rvs(df=df_t, loc=loc_t, scale=scale_t,
                            size=(n_simulations, horizon),
                            random_state=rng)

    # Retorno compuesto total por simulación
    total_returns = np.prod(1 + sim_daily, axis=1) - 1   # retorno total
    total_pct     = total_returns * 100

    expected_ret  = float(np.mean(total_pct))
    var_level     = float(np.percentile(total_pct, (1 - confidence) * 100))
    cvar_level    = float(np.mean(total_pct[total_pct <= var_level]))
    prob_positive = float(np.mean(total_pct > 0) * 100)
    ci_low        = float(np.percentile(total_pct, 5))
    ci_high       = float(np.percentile(total_pct, 95))

    return {
        "expected_ret":  expected_ret,
        "var_95":        var_level,
        "cvar_95":       cvar_level,
        "prob_positive": prob_positive,
        "ci_low":        ci_low,
        "ci_high":       ci_high,
        "best_case":     float(np.percentile(total_pct, 95)),
        "worst_case":    float(np.percentile(total_pct, 5)),
        "n_sims":        n_simulations,
    }


def _empty_mc() -> dict:
    return {
        "expected_ret": 0.0, "var_95": 0.0, "cvar_95": 0.0,
        "prob_positive": 50.0, "ci_low": 0.0, "ci_high": 0.0,
        "best_case": 0.0, "worst_case": 0.0, "n_sims": 0,
    }


# ════════════════════════════════════════════════════════
# STOP-LOSS DINÁMICO ATR
# ════════════════════════════════════════════════════════

def compute_atr_stop(entry_price: float,
                      atr_value: float,
                      signal: str,
                      multiplier: float = ATR_STOP_MULTIPLIER) -> dict:
    """
    Calcula stop-loss y take-profit basados en ATR.

    Para BUY:
      stop_loss   = entry - ATR × multiplier
      take_profit = entry + ATR × multiplier × 1.5  (ratio 1:1.5)

    Para SELL (short):
      stop_loss   = entry + ATR × multiplier
      take_profit = entry - ATR × multiplier × 1.5

    Retorna dict con stop_loss, take_profit, risk_pct, reward_pct.
    """
    if atr_value <= 0 or entry_price <= 0:
        return {"stop_loss": entry_price * 0.95, "take_profit": entry_price * 1.075,
                "risk_pct": 5.0, "reward_pct": 7.5}

    risk_amount   = atr_value * multiplier
    reward_amount = risk_amount * 1.5   # ratio riesgo/recompensa 1:1.5

    if signal == "BUY":
        stop_loss   = entry_price - risk_amount
        take_profit = entry_price + reward_amount
    else:  # SELL
        stop_loss   = entry_price + risk_amount
        take_profit = entry_price - reward_amount

    risk_pct   = abs(entry_price - stop_loss)   / entry_price * 100
    reward_pct = abs(take_profit - entry_price) / entry_price * 100

    return {
        "stop_loss":   float(stop_loss),
        "take_profit": float(take_profit),
        "risk_pct":    float(risk_pct),
        "reward_pct":  float(reward_pct),
        "atr":         float(atr_value),
    }


# ════════════════════════════════════════════════════════
# CIRCUIT BREAKER
# ════════════════════════════════════════════════════════

def check_circuit_breaker(portfolio_values: list[float],
                            threshold: float = CIRCUIT_BREAKER_DD) -> bool:
    """
    Retorna True si el drawdown desde el máximo supera el threshold.
    En ese caso, el sistema debería pausar las operaciones.
    """
    if len(portfolio_values) < 2:
        return False

    pv   = np.array(portfolio_values)
    peak = np.maximum.accumulate(pv)
    dd   = (peak - pv) / (peak + 1e-9)

    current_dd = float(dd[-1])
    return current_dd >= threshold
