"""
data/features.py — Feature engineering multi-escala
=====================================================
Construye features en múltiples ventanas temporales:
  - Escala diaria  : momentum, volatilidad, indicadores técnicos, beta, régimen
  - Escala horaria : microestructura, momentum intradiario, volumen imbalance
  - Escala macro   : FRED, VIX, spread de tasas
  - Escala sentim. : FinBERT score, score institucional SEC 13F

Principio clave: la normalización se hace POR VENTANA en el Dataset,
no aquí. Aquí solo calculamos features en escala de precio/retorno.
Esto evita data leakage al normalizar.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from ta.momentum  import RSIIndicator
from ta.trend     import MACD, EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

from config import WINDOW, HORIZON


# ════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════

def _sw(w: int, n: int) -> int:
    """Safe window: clamp w entre 2 y n."""
    return max(2, min(int(w), n))


def _safe_indicator(fn, fallback=np.nan):
    """Wrapper para indicadores ta que pueden fallar."""
    try:
        return fn()
    except Exception:
        return fallback


# ════════════════════════════════════════════════════════
# BETA rolling (CAPM)
# ════════════════════════════════════════════════════════

def compute_beta_series(ticker_ret: pd.Series,
                        market_ret: pd.Series,
                        window: int = 60) -> pd.Series:
    """
    Beta rolling de 60 días usando covarianza / varianza del mercado.
    Retorna Serie con el mismo índice que ticker_ret.
    """
    common = ticker_ret.index.intersection(market_ret.index)
    if len(common) < window:
        return pd.Series(1.0, index=ticker_ret.index)

    t = ticker_ret.loc[common]
    m = market_ret.loc[common]

    cov    = t.rolling(window).cov(m)
    var_m  = m.rolling(window).var()
    beta   = (cov / (var_m + 1e-9)).reindex(ticker_ret.index).fillna(1.0)
    return beta.clip(-3.0, 3.0)


# ════════════════════════════════════════════════════════
# RÉGIMEN DE MERCADO (EMA crossover sobre SPY)
# ════════════════════════════════════════════════════════

def compute_market_regime(spy_close: pd.Series) -> pd.Series:
    """
    Régimen simple basado en EMA20 vs EMA50 de SPY.
    +1 = alcista, -1 = bajista, 0 = lateral.
    """
    n = len(spy_close)
    if n < 50:
        return pd.Series(0.0, index=spy_close.index)

    ema20 = spy_close.ewm(span=20, adjust=False).mean()
    ema50 = spy_close.ewm(span=50, adjust=False).mean()

    regime = pd.Series(0.0, index=spy_close.index)
    regime[ema20 > ema50 * 1.005] =  1.0   # alcista claro
    regime[ema20 < ema50 * 0.995] = -1.0   # bajista claro

    return regime


# ════════════════════════════════════════════════════════
# FEATURES ESCALA DIARIA
# ════════════════════════════════════════════════════════

def build_daily_features(df: pd.DataFrame,
                          spy_ret: pd.Series | None = None,
                          spy_regime: pd.Series | None = None) -> tuple[pd.DataFrame, list[str]]:
    """
    Construye todos los features en escala diaria.
    Agrega beta rolling y régimen de mercado si spy_ret / spy_regime disponibles.
    """
    df = df.copy()
    close = df["Close"].squeeze()
    n     = len(df)

    # ── Retornos base ────────────────────────────────────
    df["return"]     = close.pct_change()
    df["log_return"] = np.log(close + 1e-9).diff()

    # ── Momentum multi-ventana ───────────────────────────
    for w in [5, 10, 20, 60]:
        df[f"momentum_{w}d"] = close.pct_change(w)

    # ── Volatilidad realizada ────────────────────────────
    for w in [5, 10, 20]:
        df[f"volatility_{w}d"] = df["return"].rolling(w).std()

    df["vol_rolling_20"] = df["return"].rolling(_sw(20, n)).std()

    # ── Volumen ──────────────────────────────────────────
    df["volume_change"]  = df["Volume"].pct_change()
    df["volume_ma_ratio"] = df["Volume"] / (df["Volume"].rolling(_sw(20, n)).mean() + 1e-9)

    # ── Precio range ────────────────────────────────────
    df["price_range"]  = (df["High"] - df["Low"]) / (df["Close"] + 1e-9)
    df["close_open"]   = (df["Close"] - df["Open"]) / (df["Open"] + 1e-9)
    df["high_close"]   = (df["High"] - df["Close"]) / (df["Close"] + 1e-9)
    df["low_close"]    = (df["Close"] - df["Low"])  / (df["Close"] + 1e-9)

    # ── RSI ──────────────────────────────────────────────
    df["RSI_14"] = _safe_indicator(
        lambda: RSIIndicator(close, window=_sw(14, n)).rsi())
    df["RSI_7"]  = _safe_indicator(
        lambda: RSIIndicator(close, window=_sw(7, n)).rsi())

    # RSI divergencia (momentum del RSI)
    df["RSI_slope"] = df["RSI_14"].diff(3)

    # ── EMA ratios ───────────────────────────────────────
    for w in [10, 20, 50, 200]:
        col = f"EMA_{w}"
        df[col] = _safe_indicator(
            lambda w=w: EMAIndicator(close, window=_sw(w, n)).ema_indicator())
        df[f"price_ema{w}_ratio"] = close / (df[col] + 1e-9) - 1

    df["ema10_ema50_ratio"]  = df["EMA_10"]  / (df["EMA_50"]  + 1e-9) - 1
    df["ema20_ema200_ratio"] = df["EMA_20"]  / (df["EMA_200"] + 1e-9) - 1

    # ── MACD ─────────────────────────────────────────────
    try:
        m = MACD(close)
        df["MACD"]        = m.macd()
        df["MACD_signal"] = m.macd_signal()
        df["MACD_diff"]   = m.macd_diff()
        df["MACD_slope"]  = df["MACD_diff"].diff(3)
    except Exception:
        df["MACD"] = df["MACD_signal"] = df["MACD_diff"] = df["MACD_slope"] = np.nan

    # ── ATR ──────────────────────────────────────────────
    df["ATR_14"] = _safe_indicator(
        lambda: AverageTrueRange(df["High"], df["Low"], df["Close"],
                                 window=_sw(14, n)).average_true_range())
    df["ATR_norm"] = df["ATR_14"] / (close + 1e-9)   # ATR normalizado por precio

    # ── Bollinger Bands ──────────────────────────────────
    try:
        bb = BollingerBands(close, window=_sw(20, n))
        df["BB_pct"]   = bb.bollinger_pband()
        df["BB_width"] = bb.bollinger_wband()
        df["BB_high_dist"] = (bb.bollinger_hband() - close) / (close + 1e-9)
        df["BB_low_dist"]  = (close - bb.bollinger_lband())  / (close + 1e-9)
    except Exception:
        df["BB_pct"] = df["BB_width"] = df["BB_high_dist"] = df["BB_low_dist"] = np.nan

    # ── Beta rolling ─────────────────────────────────────
    if spy_ret is not None:
        df["beta_60d"] = compute_beta_series(df["return"].dropna(), spy_ret, 60)
        df["beta_20d"] = compute_beta_series(df["return"].dropna(), spy_ret, 20)
    else:
        df["beta_60d"] = 1.0
        df["beta_20d"] = 1.0

    # ── Régimen de mercado ───────────────────────────────
    if spy_regime is not None:
        df["market_regime"] = spy_regime.reindex(df.index, method="ffill").fillna(0)
    else:
        df["market_regime"] = 0.0

    # ── Lista de columnas de features diarios ───────────
    daily_cols = [
        "Close", "Volume",
        "return", "log_return",
        "momentum_5d", "momentum_10d", "momentum_20d", "momentum_60d",
        "volatility_5d", "volatility_10d", "volatility_20d", "vol_rolling_20",
        "volume_change", "volume_ma_ratio",
        "price_range", "close_open", "high_close", "low_close",
        "RSI_14", "RSI_7", "RSI_slope",
        "EMA_10", "EMA_20", "EMA_50", "EMA_200",
        "price_ema10_ratio", "price_ema20_ratio", "price_ema50_ratio", "price_ema200_ratio",
        "ema10_ema50_ratio", "ema20_ema200_ratio",
        "MACD", "MACD_signal", "MACD_diff", "MACD_slope",
        "ATR_14", "ATR_norm",
        "BB_pct", "BB_width", "BB_high_dist", "BB_low_dist",
        "beta_60d", "beta_20d", "market_regime",
    ]

    return df, daily_cols


# ════════════════════════════════════════════════════════
# FEATURES MICRO-ESCALA (desde datos horarios → agregados a diario)
# ════════════════════════════════════════════════════════

def build_hourly_features(df_hourly: pd.DataFrame) -> pd.DataFrame | None:
    """
    Calcula features de microestructura en datos horarios y los agrega a escala diaria.
    Features resultantes:
      - intraday_range_mean  : rango H-L promedio diario (proxy de volatilidad intradiaria)
      - intraday_vol_std     : desviación estándar del volumen horario por día
      - vol_imbalance        : asimetría de volumen en sesión (compra vs venta proxy)
      - momentum_4h          : retorno de las últimas 4 horas (más reciente disponible)
      - overnight_gap        : gap de apertura vs cierre previo
    """
    if df_hourly is None or df_hourly.empty:
        return None

    try:
        h = df_hourly.copy()
        h["return_h"] = h["Close"].pct_change()

        # Normalizar índice a fecha (sin hora)
        if hasattr(h.index, 'tz') and h.index.tz is not None:
            h.index = h.index.tz_localize(None)
        h["date"] = h.index.normalize()

        # Agregaciones diarias
        daily_agg = h.groupby("date").agg(
            intraday_range_mean = ("Close", lambda x: ((h.loc[x.index, "High"] -
                                                         h.loc[x.index, "Low"]) /
                                                        (x + 1e-9)).mean()),
            intraday_vol_std    = ("Volume", "std"),
            total_vol_daily     = ("Volume", "sum"),
        ).fillna(0)

        # Volume imbalance: fracción de volumen en horas positivas
        def vol_imbalance(group_idx):
            group = h.loc[group_idx]
            pos_vol = group.loc[group["return_h"] > 0, "Volume"].sum()
            total   = group["Volume"].sum()
            return pos_vol / (total + 1e-9) - 0.5   # centrado en 0

        vol_imb = h.groupby("date").apply(
            lambda g: g.loc[g["return_h"] > 0, "Volume"].sum() / (g["Volume"].sum() + 1e-9) - 0.5
        )
        daily_agg["vol_imbalance"] = vol_imb

        # Momentum de las últimas 4 velas horarias (cierre más reciente del día)
        momentum_4h = h.groupby("date")["Close"].apply(
            lambda x: x.iloc[-1] / (x.iloc[-min(4, len(x))] + 1e-9) - 1
        )
        daily_agg["momentum_4h"] = momentum_4h

        # Overnight gap: open del día vs close del día anterior
        daily_open  = h.groupby("date")["Open"].first()
        daily_close = h.groupby("date")["Close"].last()
        overnight   = daily_open / (daily_close.shift(1) + 1e-9) - 1
        daily_agg["overnight_gap"] = overnight

        daily_agg.index = pd.to_datetime(daily_agg.index)
        daily_agg = daily_agg.replace([np.inf, -np.inf], np.nan).fillna(0)

        return daily_agg

    except Exception as e:
        print(f"  [features] hourly features failed: {e}")
        return None


HOURLY_FEATURE_COLS = [
    "intraday_range_mean", "intraday_vol_std", "total_vol_daily",
    "vol_imbalance", "momentum_4h", "overnight_gap",
]


def merge_hourly_to_daily(df_daily: pd.DataFrame,
                           df_hourly_agg: pd.DataFrame | None) -> tuple[pd.DataFrame, list[str]]:
    """
    Fusiona features horarios (ya agregados a diario) con el DataFrame diario.
    Si df_hourly_agg es None, rellena con ceros.
    """
    if df_hourly_agg is not None:
        # Normalizar índice del horario para coincidir con el diario
        h_idx = df_hourly_agg.index
        if hasattr(h_idx, 'tz') and h_idx.tz is not None:
            df_hourly_agg.index = h_idx.tz_localize(None)

        d_idx = df_daily.index
        if hasattr(d_idx, 'tz') and d_idx.tz is not None:
            d_idx = d_idx.tz_localize(None)
            df_daily.index = d_idx

        for col in HOURLY_FEATURE_COLS:
            if col in df_hourly_agg.columns:
                df_daily[col] = df_hourly_agg[col].reindex(df_daily.index, method="ffill").fillna(0)
            else:
                df_daily[col] = 0.0
    else:
        for col in HOURLY_FEATURE_COLS:
            df_daily[col] = 0.0

    return df_daily, HOURLY_FEATURE_COLS


# ════════════════════════════════════════════════════════
# PIPELINE COMPLETO DE FEATURES PARA UN TICKER
# ════════════════════════════════════════════════════════

def build_all_features(df_daily: pd.DataFrame,
                        df_hourly: pd.DataFrame | None,
                        spy_ret: pd.Series | None,
                        spy_regime: pd.Series | None,
                        macro_available: bool = True) -> tuple[pd.DataFrame, list[str]] | tuple[None, None]:
    """
    Pipeline completo:
      1. Features diarios (técnicos + beta + régimen)
      2. Features horarios (microestructura, agregados a diario)
      3. Features macro (FRED + VIX, alineados por fecha)

    Retorna (df_con_features, lista_de_columnas) o (None, None) si falla.
    """
    try:
        from data.downloader import align_macro_to_df

        # 1. Features diarios
        df, daily_cols = build_daily_features(df_daily, spy_ret, spy_regime)

        # 2. Features horarios → agrega como columnas diarias
        hourly_agg = build_hourly_features(df_hourly)
        df, hourly_cols = merge_hourly_to_daily(df, hourly_agg)

        # 3. Macro
        df, macro_cols = align_macro_to_df(df)

        all_cols = daily_cols + hourly_cols + macro_cols

        # Limpieza final
        critical = ["Close", "Volume", "return", "RSI_14", "EMA_50", "ATR_14",
                    "vol_rolling_20", "MACD", "log_return"]
        df_clean = df.dropna(subset=[c for c in critical if c in df.columns])
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)

        # Filtrar columnas que existen
        all_cols = [c for c in all_cols if c in df_clean.columns]

        if len(df_clean) < WINDOW + HORIZON + 10:
            return None, None

        return df_clean, all_cols

    except Exception as e:
        print(f"  [features] build_all_features failed: {e}")
        return None, None


# ════════════════════════════════════════════════════════
# FEATURE MATRIX
# ════════════════════════════════════════════════════════

def to_feature_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """
    Convierte DataFrame a matriz numpy float32.
    Limpia NaN e Inf residuales.
    """
    arr = df[cols].fillna(0).values.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr
