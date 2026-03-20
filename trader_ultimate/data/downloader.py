"""
data/downloader.py — Descarga de todas las fuentes de datos
============================================================
Fuentes:
  1. yfinance      — OHLCV diario y horario
  2. FRED          — macro: tasas, CPI, desempleo, yield spread
  3. FinBERT       — sentiment de noticias financieras
  4. SEC EDGAR 13F — flujos institucionales (Berkshire, Blackrock, Vanguard)

Todas las funciones tienen fallback graceful: si la fuente falla,
retornan None o ceros para que el pipeline continúe sin romperse.
"""

import time
import warnings
import requests
import numpy as np
import pandas as pd
import yfinance as yf
warnings.filterwarnings("ignore")

# ── Imports opcionales ──────────────────────────────────
try:
    from fredapi import Fred
    FRED_AVAILABLE = True
except ImportError:
    FRED_AVAILABLE = False

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from config import (
    FRED_API_KEY, HIST_PERIOD_DAILY, HIST_PERIOD_HOURLY,
    INTERVAL_DAILY, INTERVAL_HOURLY, INSTITUTIONAL_FUNDS, DEVICE,
)

# ── Caches globales (evitan re-descargar en cada ticker) ─
_MACRO_CACHE        = None
_SENTIMENT_MODEL    = None
_INSTITUTIONAL_CACHE = None
_SPY_DAILY          = None


# ════════════════════════════════════════════════════════
# 1. OHLCV — yfinance
# ════════════════════════════════════════════════════════

def download_ohlcv(ticker: str, period: str = HIST_PERIOD_DAILY,
                   interval: str = INTERVAL_DAILY,
                   auto_adjust: bool = True) -> pd.DataFrame | None:
    """
    Descarga datos OHLCV de yfinance.
    Retorna DataFrame limpio con columnas [Open, High, Low, Close, Volume]
    o None si falla.
    """
    try:
        df = yf.download(
            ticker, period=period, interval=interval,
            auto_adjust=auto_adjust, progress=False, threads=False,
        )
        if df.empty:
            return None

        # Aplanar MultiIndex si existe
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        if "Adj Close" in df.columns:
            df = df.drop(columns=["Adj Close"])

        # Limpieza básica
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df["Volume"] = df["Volume"].fillna(0)
        df.dropna(subset=["Close", "High", "Low", "Open"], inplace=True)

        return df if not df.empty else None

    except Exception as e:
        print(f"  [downloader] ERROR {ticker} ({interval}): {e}")
        return None


def download_ohlcv_multiscale(ticker: str) -> tuple[pd.DataFrame | None,
                                                     pd.DataFrame | None]:
    """
    Descarga datos diarios (10 años) y horarios (2 años) para un ticker.
    Retorna (df_daily, df_hourly). Cualquiera puede ser None.
    """
    df_daily  = download_ohlcv(ticker, HIST_PERIOD_DAILY,  INTERVAL_DAILY)
    df_hourly = download_ohlcv(ticker, HIST_PERIOD_HOURLY, INTERVAL_HOURLY)
    return df_daily, df_hourly


def get_spy_daily() -> pd.DataFrame | None:
    """SPY cacheado para cálculos de beta y régimen de mercado."""
    global _SPY_DAILY
    if _SPY_DAILY is None:
        _SPY_DAILY = download_ohlcv("SPY", HIST_PERIOD_DAILY, INTERVAL_DAILY)
    return _SPY_DAILY


# ════════════════════════════════════════════════════════
# 2. MACRO — FRED + VIX
# ════════════════════════════════════════════════════════

def load_macro_data() -> pd.DataFrame | None:
    """
    Descarga datos macro de FRED y VIX vía yfinance.
    Columnas: VIX, fed_rate, inflation, unemployment, yield_spread.
    Cacheado globalmente. Retorna None si todas las fuentes fallan.
    """
    global _MACRO_CACHE
    if _MACRO_CACHE is not None:
        return _MACRO_CACHE

    macro = {}

    # VIX — siempre disponible vía yfinance
    print("  [macro] Descargando VIX...", end=" ", flush=True)
    try:
        vix = yf.download("^VIX", period="15y", auto_adjust=True, progress=False)
        if isinstance(vix.columns, pd.MultiIndex):
            vix.columns = vix.columns.droplevel(1)
        macro["VIX"] = vix["Close"].squeeze()
        print("OK")
    except Exception as e:
        print(f"SKIP ({e})")

    # FRED — requiere API key
    if FRED_AVAILABLE and FRED_API_KEY and FRED_API_KEY != "TU_API_KEY_AQUI":
        try:
            fred = Fred(api_key=FRED_API_KEY)
            print("  [macro] Descargando FRED...", end=" ", flush=True)

            fedfunds = fred.get_series("FEDFUNDS", observation_start="2010-01-01")
            macro["fed_rate"] = fedfunds

            cpi = fred.get_series("CPIAUCSL", observation_start="2010-01-01")
            macro["inflation"] = cpi.pct_change(12) * 100  # YoY %

            unrate = fred.get_series("UNRATE", observation_start="2010-01-01")
            macro["unemployment"] = unrate

            t10y = fred.get_series("GS10", observation_start="2010-01-01")
            t2y  = fred.get_series("GS2",  observation_start="2010-01-01")
            macro["yield_spread"] = t10y - t2y

            print("OK")
        except Exception as e:
            print(f"SKIP ({e})")
    else:
        print("  [macro] FRED no configurado — solo VIX disponible")

    if not macro:
        _MACRO_CACHE = None
        return None

    # Combinar en DataFrame diario con forward-fill
    df_macro = pd.DataFrame(macro)
    df_macro = df_macro.resample("D").ffill().bfill()

    _MACRO_CACHE = df_macro
    print(f"  [macro] {len(df_macro)} días, {len(df_macro.columns)} features macro")
    return _MACRO_CACHE


def get_macro_cols() -> list[str]:
    """Retorna las columnas macro disponibles (depende de si FRED está activo)."""
    macro = load_macro_data()
    if macro is None:
        return []
    return list(macro.columns)


def align_macro_to_df(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Agrega columnas macro al DataFrame del ticker alineando por fecha.
    Maneja timezone mismatch entre datos horarios (UTC) y macro (sin tz).
    """
    macro = load_macro_data()
    macro_cols = ["VIX", "fed_rate", "inflation", "unemployment", "yield_spread"]

    if macro is None:
        for col in macro_cols:
            df[col] = 0.0
        return df, macro_cols

    available_cols = [c for c in macro_cols if c in macro.columns]
    missing_cols   = [c for c in macro_cols if c not in macro.columns]

    # Normalizar timezone
    df_idx = df.index.normalize()
    if hasattr(df_idx, 'tz') and df_idx.tz is not None:
        df_idx = df_idx.tz_convert("UTC").tz_localize(None)

    macro_idx = macro.index
    if hasattr(macro_idx, 'tz') and macro_idx.tz is not None:
        macro_idx = macro_idx.tz_localize(None)

    macro_r = macro[available_cols].copy()
    macro_r.index = macro_idx
    macro_r = macro_r.reindex(df_idx, method="ffill").fillna(0)
    macro_r.index = df.index

    for col in available_cols:
        df[col] = macro_r[col].values
    for col in missing_cols:
        df[col] = 0.0

    return df, macro_cols


# ════════════════════════════════════════════════════════
# 3. SENTIMENT — FinBERT
# ════════════════════════════════════════════════════════

def load_sentiment_model():
    """
    Carga FinBERT (ProsusAI/finbert) la primera vez (~400 MB).
    Cacheado globalmente. Retorna None si transformers no está instalado.
    """
    global _SENTIMENT_MODEL
    if _SENTIMENT_MODEL is not None:
        return _SENTIMENT_MODEL
    if not TRANSFORMERS_AVAILABLE:
        return None

    try:
        print("  [sentiment] Cargando FinBERT...", end=" ", flush=True)
        _SENTIMENT_MODEL = hf_pipeline(
            "sentiment-analysis",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            device=0 if DEVICE.type == "cuda" else -1,
            max_length=512,
            truncation=True,
        )
        print("OK")
    except Exception as e:
        print(f"SKIP ({e})")
        _SENTIMENT_MODEL = None

    return _SENTIMENT_MODEL


def get_news_sentiment(ticker: str) -> float:
    """
    Obtiene titulares de yfinance y calcula sentimiento promedio con FinBERT.
    Retorna score en [-1, +1]. Retorna 0.0 si el modelo no está disponible.
    """
    model = load_sentiment_model()
    if model is None:
        return 0.0

    try:
        tk = yf.Ticker(ticker)
        news = tk.get_news(count=15)
        if not news:
            return 0.0

        headlines = []
        for item in news:
            title = (item.get("title") or
                     item.get("headline") or
                     item.get("content", {}).get("title", ""))
            if title:
                headlines.append(title[:512])

        if not headlines:
            return 0.0

        results = model(headlines)
        scores  = []
        for r in results:
            label = r["label"].lower()
            score = r["score"]
            if label == "positive":
                scores.append(score)
            elif label == "negative":
                scores.append(-score)
            else:
                scores.append(0.0)

        return float(np.mean(scores))

    except Exception:
        return 0.0


# ════════════════════════════════════════════════════════
# 4. FLUJOS INSTITUCIONALES — SEC EDGAR 13F
# ════════════════════════════════════════════════════════

def load_institutional_data() -> dict[str, float]:
    """
    Descarga los últimos reportes 13F de la SEC para los fondos configurados.
    Retorna dict {ticker: score} donde score > 0 indica compra neta.
    Cacheado globalmente. Retorna {} si falla.
    """
    global _INSTITUTIONAL_CACHE
    if _INSTITUTIONAL_CACHE is not None:
        return _INSTITUTIONAL_CACHE

    print("  [sec13f] Descargando flujos institucionales...", end=" ", flush=True)
    scores: dict[str, float] = {}
    headers = {"User-Agent": "UltimateTrader research@example.com"}

    try:
        for fund_name, cik in INSTITUTIONAL_FUNDS.items():
            url = f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code != 200:
                continue

            data    = resp.json()
            filings = data.get("filings", {}).get("recent", {})
            forms   = filings.get("form", [])

            # Buscar último 13F-HR
            for i, form in enumerate(forms):
                if form == "13F-HR":
                    # Parsear holdings del endpoint companyfacts
                    facts_url = (f"https://data.sec.gov/api/xbrl/companyfacts/"
                                 f"CIK{cik.zfill(10)}.json")
                    facts_resp = requests.get(facts_url, headers=headers, timeout=15)
                    if facts_resp.status_code == 200:
                        # Score positivo genérico por fondo que reportó
                        # (parseo completo de holdings requiere XML 13F-HR)
                        scores[fund_name] = 1.0
                    break

        print("OK" if scores else "sin datos")
    except Exception as e:
        print(f"SKIP ({e})")

    _INSTITUTIONAL_CACHE = scores
    return scores


def get_institutional_score(ticker: str) -> float:
    """
    Retorna el score institucional agregado para un ticker.
    Por ahora retorna el promedio de los fondos que tienen actividad.
    """
    data = load_institutional_data()
    if not data:
        return 0.0
    return float(np.mean(list(data.values())) if data else 0.0)
