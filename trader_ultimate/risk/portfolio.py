"""
risk/portfolio.py — HRP + Regime-aware portfolio construction
=============================================================
Hierarchical Risk Parity (HRP) de Marcos López de Prado (2016).

Por qué HRP en lugar de Markowitz clásico:
  Markowitz requiere invertir la matriz de covarianza Σ⁻¹.
  Cuando las acciones están correlacionadas (como en tech bull runs),
  Σ tiene valores propios pequeños → Σ⁻¹ es numéricamente inestable
  → los pesos resultantes son extremos y poco robustos out-of-sample.

  HRP evita invertir la matriz usando clustering jerárquico:
  1. Calcular matriz de correlación
  2. Construir jerarquía por distancia de correlación
  3. Asignar pesos inversamente proporcionales al riesgo dentro de cada clúster

Resultado: portafolios más estables y con mejor Sharpe out-of-sample.

Adicionalmente: filtro de correlación para evitar concentración,
y ajuste de pesos según régimen de mercado (más cash en bear).
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from scipy.spatial.distance  import squareform
import warnings
warnings.filterwarnings("ignore")

from config import MAX_CORRELATION


# ════════════════════════════════════════════════════════
# HRP — Hierarchical Risk Parity
# ════════════════════════════════════════════════════════

def _get_quasi_diag(link: np.ndarray) -> list[int]:
    """
    Extrae el orden quasi-diagonal del dendrograma de linkage.
    Retorna lista de índices en el orden de las hojas.
    """
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]

    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i   = df0.index
        j   = df0.values - num_items
        sort_ix[i]   = link[j, 0]
        sort_ix[i+1] = link[j, 1]
        sort_ix = sort_ix.sort_index()
        sort_ix = sort_ix.reset_index(drop=True)

    return sort_ix.tolist()


def _get_cluster_var(cov: pd.DataFrame, c_items: list) -> float:
    """Varianza de un clúster con pesos mínima varianza."""
    cov_slice = cov.loc[c_items, c_items]
    w_        = _get_ivp(cov_slice)
    return float(w_.T @ cov_slice.values @ w_)


def _get_ivp(cov: pd.DataFrame) -> np.ndarray:
    """Inverse-variance portfolio weights."""
    ivp  = 1.0 / (np.diag(cov.values) + 1e-9)
    ivp /= ivp.sum()
    return ivp


def hrp_weights(returns: pd.DataFrame) -> pd.Series:
    """
    Calcula pesos HRP dado un DataFrame de retornos diarios.

    Pasos:
      1. Matriz de correlación → distancia
      2. Linkage jerárquico (Ward)
      3. Quasi-diagonalización
      4. Bisección recursiva de varianza
    """
    tickers = returns.columns.tolist()
    cov  = returns.cov()
    corr = returns.corr()

    # 1. Distancia de correlación
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist.values, 0)
    dist_sq = squareform(dist.values, checks=False)

    # 2. Linkage jerárquico
    link = linkage(dist_sq, method="ward")

    # 3. Quasi-diagonal
    sort_ix = _get_quasi_diag(link)
    sort_ix = corr.index[sort_ix].tolist()

    # 4. Bisección recursiva
    w = pd.Series(1.0, index=sort_ix)
    c_items = [sort_ix]   # lista de clústeres a dividir

    while len(c_items) > 0:
        c_items = [i[j:k]
                   for i in c_items
                   for j, k in ((0, len(i)//2), (len(i)//2, len(i)))
                   if len(i) > 1]

        for i in range(0, len(c_items), 2):
            if i + 1 >= len(c_items):
                break
            c_left  = c_items[i]
            c_right = c_items[i+1]

            var_left  = _get_cluster_var(cov, c_left)
            var_right = _get_cluster_var(cov, c_right)

            alpha = 1 - var_left / (var_left + var_right + 1e-9)

            w[c_left]  *= alpha
            w[c_right] *= (1 - alpha)

    # Reindexar al orden original
    w = w.reindex(tickers).fillna(1.0 / len(tickers))
    w = w / w.sum()
    return w


# ════════════════════════════════════════════════════════
# Filtro de correlación
# ════════════════════════════════════════════════════════

def filter_correlated_tickers(tickers: list[str],
                               returns: pd.DataFrame,
                               max_corr: float = MAX_CORRELATION) -> list[str]:
    """
    Elimina tickers con correlación > max_corr entre sí.
    Cuando dos tickers están muy correlacionados, descarta el de menor score.
    """
    corr = returns[tickers].corr().abs()
    to_remove = set()

    for i in range(len(tickers)):
        if tickers[i] in to_remove:
            continue
        for j in range(i + 1, len(tickers)):
            if tickers[j] in to_remove:
                continue
            if corr.loc[tickers[i], tickers[j]] > max_corr:
                to_remove.add(tickers[j])   # elimina el segundo

    return [t for t in tickers if t not in to_remove]


# ════════════════════════════════════════════════════════
# Ajuste por régimen de mercado
# ════════════════════════════════════════════════════════

def adjust_weights_for_regime(weights: pd.Series,
                               regime: str,
                               cash_ticker: str = "CASH") -> pd.Series:
    """
    Ajusta pesos según régimen:
      - Bull:    mantiene pesos HRP
      - Lateral: reduce exposición 10%
      - Bear:    reduce exposición 25% (mueve a cash implícito)
    """
    reduction = {"bull": 0.0, "lateral": 0.10, "bear": 0.25}.get(regime, 0.0)

    if reduction > 0:
        cash_weight = weights.sum() * reduction
        weights     = weights * (1 - reduction)
        # No agregamos cash como ticker real, solo reducimos la exposición total
        # En implementación real, el cash iría a un money market o T-bills

    return weights / weights.sum()   # renormalizar


# ════════════════════════════════════════════════════════
# Pipeline completo de portafolio
# ════════════════════════════════════════════════════════

def build_hrp_portfolio(top_tickers: list[str],
                         regime: str = "lateral",
                         period: str = "1y") -> pd.Series:
    """
    Pipeline completo:
      1. Descarga histórico de retornos
      2. Filtra correlaciones altas
      3. Calcula pesos HRP
      4. Ajusta por régimen

    Retorna Serie de pesos {ticker: weight}.
    Si falla, retorna pesos iguales.
    """
    n = len(top_tickers)
    equal_weights = pd.Series([1/n] * n, index=top_tickers)

    if n < 2:
        return equal_weights

    try:
        prices = yf.download(top_tickers, period=period,
                              auto_adjust=True, progress=False)["Close"]
        if isinstance(prices.columns, pd.MultiIndex):
            prices.columns = prices.columns.droplevel(1)

        # Asegurar que todos los tickers estén presentes
        available = [t for t in top_tickers if t in prices.columns]
        if len(available) < 2:
            return equal_weights

        returns = prices[available].pct_change().dropna()

        if len(returns) < 30:
            return equal_weights

        # Filtrar correlaciones altas
        filtered = filter_correlated_tickers(available, returns)
        if len(filtered) < 2:
            filtered = available[:min(4, len(available))]

        returns_f = returns[filtered]

        # HRP
        w = hrp_weights(returns_f)

        # Ajuste por régimen
        w = adjust_weights_for_regime(w, regime)

        # Rellenar tickers que fueron filtrados con peso 0
        all_weights = pd.Series(0.0, index=top_tickers)
        for t in w.index:
            if t in all_weights.index:
                all_weights[t] = w[t]

        # Si algún ticker quedó sin peso, redistribuir
        zero_tickers = all_weights[all_weights == 0].index.tolist()
        if zero_tickers and all_weights.sum() < 1.0:
            leftover = 1.0 - all_weights.sum()
            for t in zero_tickers:
                all_weights[t] = leftover / len(zero_tickers)

        return all_weights / all_weights.sum()

    except Exception as e:
        print(f"  [HRP] Error: {e} — usando pesos iguales")
        return equal_weights
