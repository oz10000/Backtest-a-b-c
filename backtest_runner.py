#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtest_runner.py — A / B / C / D (Short Hunter) sobre TODOS los activos.

Estrategias embebidas:
  A = PIDeltaSignal       (DAPS Ω)
  B = KrishnaOmegaSignal  (Krishna Omega V9.1.1) — vectorizada
  C = BNOroPuroSignal     (BN Oro Puro, proxy OHLCV→micro)
  D = ShortHunterSignal   (Short Hunter v5 horizon)

Descarga velas 1m desde OKX (fallback Binance) si no hay caché.
Cachea en ./cache/{SYM}_{YYYY-MM-DD}.csv (mismo formato que download_week.py).

Salidas:
  Backtest_Estrategia_A.md ... D.md
  Comparativa_Final.md     (cross-asset, cross-strategy, matrices, combinaciones)
  trades_{A..D}.csv, equity_{A..D}.csv

Variables de entorno:
  BACKTEST_SYMBOLS    (default: 10 símbolos)
  BACKTEST_DAYS       (default: 7)
  BACKTEST_TIMEFRAMES (default: 1m,5m,15m)
  BACKTEST_PROFILE    (default: LIGHT)
  BACKTEST_FORCE_DL   (default: 0)
  BACKTEST_TEST       (default: 0) — modo smoke test: 1 símbolo, 1 día
"""

from __future__ import annotations

import os, glob, math, time
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

# ============================================================
# CONFIG
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

DEFAULT_SYMBOLS = ["BTC", "ETH", "SOL", "XRP", "DOGE",
                   "ADA", "AVAX", "LINK", "BNB", "LTC"]

TEST_MODE = os.environ.get("BACKTEST_TEST", "0") == "1"

if TEST_MODE:
    SYMBOLS = ["BTC"]
    DAYS_BACK = 1
    TIMEFRAMES_DEFAULT: List[Tuple[str, str]] = [("1m", "1min")]
    KRISHNA_PROFILE = "LIGHT"
    FORCE_DL = True
else:
    SYMBOLS = [s.strip().upper() for s in
               os.environ.get("BACKTEST_SYMBOLS", ",".join(DEFAULT_SYMBOLS)).split(",")
               if s.strip()]
    DAYS_BACK = int(os.environ.get("BACKTEST_DAYS", "7"))
    KRISHNA_PROFILE = os.environ.get("BACKTEST_PROFILE", "LIGHT").upper()
    FORCE_DL = os.environ.get("BACKTEST_FORCE_DL", "0") == "1"
    _TF_ENV = os.environ.get("BACKTEST_TIMEFRAMES", "1m,5m,15m")
    _TF_MAP = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h"}
    TIMEFRAMES_DEFAULT = [(t.strip(), _TF_MAP[t.strip()])
                          for t in _TF_ENV.split(",") if t.strip() in _TF_MAP]
    if not TIMEFRAMES_DEFAULT:
        TIMEFRAMES_DEFAULT = [("1m", "1min")]

CONFIG = {
    "initial_capital": 10000.0,
    "commission_bps": 4.0,
    "slippage_bps": 1.0,
    "risk_per_trade": 0.01,
    "sl_atr_mult": 1.5,
    "tp_atr_mult": 2.5,
    "max_hold_bars": 60,
    "atr_period_engine": 14,
}

OKX_BASE = "https://www.okx.com"
OKX_PATH = "/api/v5/market/history-candles"
BINANCE_BASE = "https://api.binance.com"
OKX_TIMEOUT, OKX_RETRIES, OKX_SLEEP = 20, 3, 0.12
DOWNLOAD_WORKERS = 4

STRATEGIES = ["A", "B", "C", "D"]


class SignalType(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    NONE = "NONE"

# ============================================================
# ██ DESCARGA — OKX + Binance fallback ██
# ============================================================
def _okx_batch(inst: str, after: Optional[int]) -> Optional[List[List[str]]]:
    params = {"instId": inst, "bar": "1m", "limit": "300"}
    if after is not None:
        params["after"] = str(after)
    for attempt in range(OKX_RETRIES):
        try:
            r = requests.get(OKX_BASE + OKX_PATH, params=params, timeout=OKX_TIMEOUT)
            if r.status_code == 429:
                time.sleep(1 + attempt * 2); continue
            r.raise_for_status()
            p = r.json()
            if p.get("code") != "0":
                return None
            return p.get("data", [])
        except Exception:
            if attempt < OKX_RETRIES - 1:
                time.sleep(1 + attempt)
            else:
                return None
    return None


def _download_okx(symbol: str, days: int) -> Optional[pd.DataFrame]:
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows = []
    after = None
    max_pages = (need // 300) + 10
    for _ in range(max_pages):
        batch = _okx_batch(inst, after)
        if not batch:
            break
        for c in batch:
            if len(c) < 9 or c[8] != "1":
                continue
            rows.append({
                "timestamp": int(c[0]),
                "open": float(c[1]), "high": float(c[2]),
                "low": float(c[3]), "close": float(c[4]),
                "volume": float(c[5]),
            })
        oldest = min(int(c[0]) for c in batch)
        after = oldest
        if len(rows) >= need:
            break
        time.sleep(OKX_SLEEP)
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp")
    return df.tail(need).reset_index(drop=True)


def _download_binance(symbol: str, days: int) -> Optional[pd.DataFrame]:
    pair = f"{symbol}USDT"
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - days * 86400 * 1000
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        try:
            r = requests.get(
                f"{BINANCE_BASE}/api/v3/klines",
                params={"symbol": pair, "interval": "1m",
                        "startTime": cursor, "endTime": end_ms, "limit": 1000},
                timeout=OKX_TIMEOUT)
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            for b in batch:
                rows.append({
                    "timestamp": int(b[0]),
                    "open": float(b[1]), "high": float(b[2]),
                    "low": float(b[3]), "close": float(b[4]),
                    "volume": float(b[5]),
                })
            cursor = int(batch[-1][0]) + 60000
        except Exception:
            break
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp")
    return df.reset_index(drop=True)


def _cache_path(symbol: str) -> str:
    tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return os.path.join(CACHE_DIR, f"{symbol}_{tag}.csv")


def _load_cache(symbol: str, min_rows: int) -> Optional[pd.DataFrame]:
    if FORCE_DL:
        return None
    files = sorted(glob.glob(os.path.join(CACHE_DIR, f"{symbol}_*.csv")), reverse=True)
    if not files:
        return None
    try:
        df = pd.read_csv(files[0])
        if len(df) < min_rows:
            return None
        return df
    except Exception:
        return None


def ensure_symbol_data(symbol: str) -> Optional[pd.DataFrame]:
    need = DAYS_BACK * 1440
    cached = _load_cache(symbol, max(500, need // 2))
    if cached is not None:
        print(f"  [{symbol}] caché  {len(cached)} velas")
        return cached
    print(f"  [{symbol}] descargando…", end=" ", flush=True)
    df = _download_okx(symbol, DAYS_BACK)
    src = "OKX"
    if df is None or df.empty:
        df = _download_binance(symbol, DAYS_BACK)
        src = "Binance"
    if df is None or df.empty:
        print("SIN DATOS")
        return None
    df.to_csv(_cache_path(symbol), index=False)
    print(f"{src} {len(df)} velas")
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    al = {"time": "timestamp", "date": "timestamp", "datetime": "timestamp",
          "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    df = df.rename(columns={k: v for k, v in al.items()
                            if k in df.columns and v not in df.columns})
    for c in ["open", "high", "low", "close", "volume"]:
        if c not in df.columns:
            raise ValueError(f"falta {c}")
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce")
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return (df.dropna(subset=["timestamp"])
              .drop_duplicates("timestamp")
              .sort_values("timestamp")
              .dropna(subset=["open", "high", "low", "close"])
              .reset_index(drop=True))


def load_all_data() -> Dict[str, pd.DataFrame]:
    print("Cargando / descargando velas…")
    out = {}
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        futures = {ex.submit(ensure_symbol_data, s): s for s in SYMBOLS}
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                df = fut.result()
                if df is not None and not df.empty:
                    out[sym] = normalize(df)
            except Exception as e:
                print(f"  [{sym}] error: {e}")
    return out

# ============================================================
# ██ ESTRATEGIA A — PIDeltaSignal ██
# ============================================================
_PD_ASSET = {
    "BTC/USDT": {"adx_opt": 21, "ker_opt": 14, "ema_opt": 34, "atr_opt": 16},
    "ETH/USDT": {"adx_opt": 16, "ker_opt": 12, "ema_opt": 21, "atr_opt": 14},
    "SOL/USDT": {"adx_opt": 10, "ker_opt": 8,  "ema_opt": 13, "atr_opt": 10},
    "XRP/USDT": {"adx_opt": 14, "ker_opt": 10, "ema_opt": 21, "atr_opt": 14},
    "ADA/USDT": {"adx_opt": 12, "ker_opt": 9,  "ema_opt": 17, "atr_opt": 14},
    "BNB/USDT": {"adx_opt": 14, "ker_opt": 10, "ema_opt": 21, "atr_opt": 14},
    "LINK/USDT":{"adx_opt": 14, "ker_opt": 10, "ema_opt": 21, "atr_opt": 14},
    "AVAX/USDT":{"adx_opt": 12, "ker_opt": 9,  "ema_opt": 17, "atr_opt": 12},
    "LTC/USDT": {"adx_opt": 14, "ker_opt": 10, "ema_opt": 21, "atr_opt": 14},
    "DOGE/USDT":{"adx_opt": 8,  "ker_opt": 6,  "ema_opt": 10, "atr_opt": 8},
}
_PD_DEFAULT = {
    "min_score": 0.35, "min_score_a": 0.45, "min_score_s": 0.60,
    "adx_threshold": 22, "adx_threshold_a": 30, "adx_threshold_s": 38,
    "ker_threshold": 0.42, "ker_threshold_a": 0.55, "ker_threshold_s": 0.65,
}


def _pd_tr(df):
    h, l, c = df["high"], df["low"], df["close"].shift(1)
    return pd.concat([h - l, (h - c).abs(), (l - c).abs()], axis=1).max(axis=1)


def _pd_atr(df, period=14):
    if df.empty or len(df) < period:
        return pd.Series(0.0, index=df.index)
    return _pd_tr(df).ewm(alpha=1/period, adjust=False).mean().fillna(0).replace([np.inf,-np.inf], 0)


def _pd_adx(df, period=14):
    if df.empty or len(df) < period:
        return pd.Series(0.0, index=df.index)
    h, l = df["high"], df["low"]
    pdm = h.diff(); mdm = -l.diff()
    pdm = pdm.where((pdm > mdm) & (pdm > 0), 0.0)
    mdm = mdm.where((mdm > pdm) & (mdm > 0), 0.0)
    a = 1/period
    atr = _pd_tr(df).ewm(alpha=a, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * pdm.ewm(alpha=a, adjust=False).mean() / atr
    mdi = 100 * mdm.ewm(alpha=a, adjust=False).mean() / atr
    dx = (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan) * 100
    dx = dx.fillna(0).replace([np.inf,-np.inf], 0)
    return dx.ewm(alpha=a, adjust=False).mean().fillna(0).replace([np.inf,-np.inf], 0)


def _pd_ker(df, period=10):
    if df.empty or len(df) < period:
        return pd.Series(0.0, index=df.index)
    c = df["close"]
    return (c.diff(period).abs() / (c.diff().abs().rolling(period).sum() + 1e-9))\
        .fillna(0).replace([np.inf,-np.inf], 0)


def _pd_ema(df, period=20):
    if df.empty:
        return pd.Series(0.0, index=df.index)
    return df["close"].ewm(span=period, adjust=False).mean()


def _pd_score(df, ema_p=22, atr_p=14, adx_p=14, ker_p=10):
    n = len(df)
    if n < 30:
        return pd.Series(0.0, index=df.index)
    close = df["close"]
    ema = close.ewm(span=ema_p, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    adx_s = _pd_adx(df, adx_p)
    ker_s = _pd_ker(df, ker_p)
    atr_s = _pd_atr(df, atr_p)
    atr_ma = atr_s.rolling(20).mean()
    e4 = ema.shift(4); c4 = close.shift(4)
    trend = (ema - e4) / (e4 + 1e-12)
    mom = (close - c4) / (c4 + 1e-12)
    edir = np.sign(close - ema50)
    atr_mf = atr_ma.fillna(atr_s)
    atr_rel = (atr_s / atr_mf.where(atr_mf > 0, np.nan)).fillna(1.0)
    q = (0.25*np.minimum(trend.abs()*10, 1.0) + 0.20*np.minimum(adx_s/40.0, 1.0)
         + 0.15*np.minimum(ker_s.clip(lower=0), 1.0)
         + 0.10*atr_rel.clip(lower=0.5, upper=2.0)/2.0
         + 0.10*np.minimum(mom.abs()*20, 1.0) + 0.20)
    dr = trend*0.25 + mom*0.10 + edir*0.20
    d = np.sign(dr).where(dr.abs() > 1e-9, 0)
    s = (d * q).clip(-1.0, 1.0).fillna(0.0)
    s.iloc[:30] = 0.0
    return s


def _pd_regime(adx, ker, atr_pct, n):
    if n < 30: return "Chop"
    if adx > 40 and atr_pct > 0.02: return "Expansión"
    if adx > 30: return "Tendencia Fuerte"
    if adx > 20: return "Tendencia Débil"
    return "Chop"


def _pd_level(score, adx, ker, p):
    a = abs(score)
    if a >= p["min_score_s"] and adx >= p["adx_threshold_s"] and ker >= p["ker_threshold_s"]:
        return "S-TIER"
    if a >= p["min_score_a"] and adx >= p["adx_threshold_a"] and ker >= p["ker_threshold_a"]:
        return "A-TIER"
    if a >= p["min_score"] and adx >= p["adx_threshold"] and ker >= p["ker_threshold"]:
        return "B-TIER"
    return "NO-TIER"


class PIDeltaSignal:
    def __init__(self, symbol: Optional[str] = None, **params):
        self.symbol = symbol
        self.params = {**_PD_DEFAULT, **params}

    def _periods(self):
        if self.symbol and self.symbol in _PD_ASSET:
            ap = _PD_ASSET[self.symbol]
            return ap["adx_opt"], ap["ker_opt"], ap["atr_opt"], ap["ema_opt"]
        return 14, 10, 14, 22

    def generate_series(self, df):
        n = len(df)
        signals = np.full(n, "NONE", dtype=object)
        confs = np.zeros(n)
        if n < 32:
            return pd.DataFrame({"signal": signals, "confidence": confs}, index=df.index)
        adx_p, ker_p, atr_p, ema_p = self._periods()
        close = df["close"].values; vol = df["volume"].values
        adx_a = _pd_adx(df, adx_p).values
        ker_a = _pd_ker(df, ker_p).values
        atr_a = _pd_atr(df, atr_p).values
        ema15 = _pd_ema(df, 15).values
        score_a = _pd_score(df, ema_p, atr_p, adx_p, ker_p).values
        vol_ma = df["volume"].rolling(20).mean().values
        vr = np.zeros(n)
        v = np.isfinite(vol_ma) & (vol_ma > 0)
        vr[v] = vol[v] / vol_ma[v]
        for t in range(30, n - 1):
            c = float(close[t]); adx_v = float(adx_a[t]); ker_v = float(ker_a[t])
            atr_v = float(atr_a[t]); atr_pct = atr_v / c if c > 0 else 0.0
            s = float(score_a[t])
            regime = _pd_regime(adx_v, ker_v, atr_pct, t + 1)
            d = "LONG" if s > 0 else "SHORT"
            level = _pd_level(s, adx_v, ker_v, self.params)
            ok = True
            if level == "NO-TIER" or regime == "Chop":
                ok = False
            elif d == "LONG" and c < ema15[t]:
                ok = False
            elif d == "SHORT" and c > ema15[t]:
                ok = False
            conf = 30 + 20*(adx_v/40) + 20*(ker_v/0.6) + 15*(abs(s)/0.6) + 15*min(vr[t]/1.5, 1)
            conf = min(max(conf, 0), 100)
            if regime == "Chop": conf *= 0.70
            if ok: signals[t + 1] = d
            confs[t + 1] = conf / 100.0
        return pd.DataFrame({"signal": signals, "confidence": confs}, index=df.index)

# ============================================================
# ██ ESTRATEGIA B — KrishnaOmegaSignal (VECTORIZADA) ██
# ============================================================
def _kk_atr(df, p=12):
    if len(df) < p + 1:
        return pd.Series([0.0]*len(df), index=df.index)
    tr = pd.concat([df["high"]-df["low"],
                    (df["high"]-df["close"].shift()).abs(),
                    (df["low"]-df["close"].shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(p).mean()


def _kk_adx(df, p=24):
    if len(df) < p + 1:
        return pd.Series([0.0]*len(df), index=df.index)
    up = df["high"].diff(); dn = df["low"].diff()
    pdm = pd.Series(0.0, index=df.index); mdm = pd.Series(0.0, index=df.index)
    pdm[(up > dn) & (up > 0)] = up; mdm[(dn > up) & (dn > 0)] = dn
    atr = _kk_atr(df, p)
    pdi = 100 * pdm.rolling(p).mean() / atr
    mdi = 100 * mdm.rolling(p).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi + 1e-9)
    return dx.rolling(p).mean()


def _kk_ker(c, p=10):
    if len(c) < p + 1:
        return pd.Series([0.0]*len(c), index=c.index)
    return (c.diff(p).abs() / (c.diff().abs().rolling(p).sum() + 1e-9)).fillna(0)


def _kk_ema(s, p): return s.ewm(span=p, adjust=False).mean()


def _kk_vwap_z(df, p=20):
    if len(df) < p:
        return pd.Series([0.0]*len(df), index=df.index)
    vwap = (df["close"]*df["volume"]).rolling(p).sum() / (df["volume"].rolling(p).sum() + 1e-9)
    std = df["close"].rolling(p).std()
    return (df["close"] - vwap) / (std + 1e-9)


_KK_PROFILES = {
    "DEBUG": {"MIN_SCORE": 0.10, "ADX_THRESHOLD": 8,  "KER_THRESHOLD": 0.20, "MIN_VOLUME_RATIO": 0.1},
    "LIGHT": {"MIN_SCORE": 0.35, "ADX_THRESHOLD": 20, "KER_THRESHOLD": 0.45, "MIN_VOLUME_RATIO": 0.8},
    "ULTRA": {"MIN_SCORE": 0.55, "ADX_THRESHOLD": 28, "KER_THRESHOLD": 0.58, "MIN_VOLUME_RATIO": 1.2},
}
_KK_REGIME_MIN_SCORE = {
    "Tendencia Fuerte": 0.35, "Tendencia Débil": 0.40, "Normal": 0.45,
    "Compresión": 0.50, "Expansión": 0.35, "Alta Volatilidad": 0.50,
    "Chop (Lateral)": 0.60, "Indefinido": 0.50,
}
_KK_REGIME_CONF = {
    "Alta Volatilidad": 0.85, "Tendencia Fuerte": 0.90, "Tendencia Débil": 0.75,
    "Chop (Lateral)": 0.80, "Compresión": 0.70, "Expansión": 0.75,
    "Normal": 0.60, "Indefinido": 0.0,
}


class KrishnaOmegaSignal:
    def __init__(self, profile="LIGHT", **params):
        if profile not in _KK_PROFILES:
            raise ValueError(f"Perfil inválido: {profile}")
        self.profile = profile
        self.params = {**_KK_PROFILES[profile], **params}

    def generate_series(self, df):
        n = len(df)
        signals = np.full(n, "NONE", dtype=object)
        confs = np.zeros(n)
        if n < 61:
            return pd.DataFrame({"signal": signals, "confidence": confs}, index=df.index)

        close = df["close"]
        atr_s = _kk_atr(df, 12)
        ema22 = _kk_ema(close, 22)
        adx_s = _kk_adx(df, 24)
        ker_s = _kk_ker(close, 10)
        vwap_z = _kk_vwap_z(df, 20)

        trend = np.tanh((close - ema22) / (atr_s + 1e-9))
        strength = (adx_s / 40.0).clip(upper=1.0)
        macro = (atr_s - atr_s.rolling(18).min()) / (
            atr_s.rolling(18).max() - atr_s.rolling(18).min() + 1e-9)
        atr_rel = ((atr_s / close * 100) / 3.5).clip(upper=1.0)
        mom = close.pct_change(5) * 100
        mom_n = (mom.abs() / 5.0).clip(upper=1.0)

        raw = (0.25*trend + 0.20*strength + 0.15*ker_s + 0.10*macro
               + 0.10*atr_rel + 0.10*vwap_z + 0.10*mom_n)
        score = np.tanh(raw).fillna(0.0)

        atr_pct = (atr_s / close * 100).fillna(0.0)
        vol_ret = close.pct_change().expanding().std().fillna(0.0) * 100

        regime = np.select(
            [(atr_pct > 3.5) | (vol_ret > 3.0),
             (adx_s > 28) & (ker_s > 0.6),
             (adx_s > 22) & (ker_s > 0.5),
             (ker_s < 0.4) | (adx_s < 20),
             (atr_pct < 1.0) & (adx_s < 25) & (ker_s < 0.5),
             (atr_pct > 2.0) & (adx_s > 25)],
            ["Alta Volatilidad", "Tendencia Fuerte", "Tendencia Débil",
             "Chop (Lateral)", "Compresión", "Expansión"],
            default="Normal")

        vol_ma = df["volume"].rolling(20).mean()
        vr = (df["volume"] / vol_ma).fillna(0.0)

        min_score_arr = np.array([_KK_REGIME_MIN_SCORE.get(r, 0.45) for r in regime])
        regime_conf_arr = np.array([_KK_REGIME_CONF.get(r, 0.60) for r in regime])
        no_trade = (regime == "Chop (Lateral)")

        s_abs = np.abs(score.values)
        valid = (~no_trade
                 & (s_abs >= np.maximum(self.params["MIN_SCORE"], min_score_arr))
                 & (adx_s.values >= self.params["ADX_THRESHOLD"])
                 & (ker_s.values >= self.params["KER_THRESHOLD"])
                 & (vr.values >= self.params["MIN_VOLUME_RATIO"]))

        for t in range(60, n - 1):
            if valid[t]:
                signals[t + 1] = "LONG" if score.iloc[t] > 0 else "SHORT"
                confs[t + 1] = min(1.0, abs(score.iloc[t]) * regime_conf_arr[t])
            else:
                confs[t + 1] = min(1.0, abs(score.iloc[t]))

        return pd.DataFrame({"signal": signals, "confidence": confs}, index=df.index)

# ============================================================
# ██ ESTRATEGIA C — BNOroPuroSignal ██
# ============================================================
def _bn_ema(c, p): return c.ewm(span=p, adjust=False).mean()


def _bn_edge(obi, tfi, spread, mom, aligned):
    s = 0.0
    s += min(abs(obi)*3.0, 1.0) * 0.30
    s += min(abs(tfi)*3.0, 1.0) * 0.20
    s += max(0.0, 1.0 - spread/30.0) * 0.20
    s += min(abs(mom)*50.0, 1.0) * 0.20
    if aligned: s += 0.10
    return min(s, 1.0)


class BNOroPuroSignal:
    def __init__(self, **p):
        self.max_spread = float(p.get("MAX_SPREAD_BPS", 15.0))
        self.min_obi = float(p.get("MIN_OBI_THRESHOLD", 0.12))
        self.min_eps = float(p.get("MIN_EPS_THRESHOLD", 0.18))
        self.mom_p = int(p.get("MOMENTUM_PERIOD", 20))

    def _passes(self, obi, tfi, spread):
        if spread > self.max_spread: return False
        if abs(obi) < self.min_obi: return False
        if abs(obi)*0.4 + abs(tfi)*0.4 < self.min_eps: return False
        return True

    def generate_series(self, df, df_features=None, df_htf=None):
        n = len(df)
        signals = np.full(n, "NONE", dtype=object)
        confs = np.zeros(n)
        warmup = max(self.mom_p, 14) + 1
        if n < warmup + 1:
            return pd.DataFrame({"signal": signals, "confidence": confs}, index=df.index)

        mom = df["close"].pct_change(self.mom_p)
        if df_htf is not None and not df_htf.empty:
            t5 = _bn_ema(df["close"], 5) > _bn_ema(df["close"], 20)
            th = _bn_ema(df_htf["close"], 5) > _bn_ema(df_htf["close"], 20)
            th_a = th.reindex(df.index, method="ffill").fillna(False).astype(bool)
            aligned_s = t5 == th_a
        else:
            aligned_s = pd.Series(False, index=df.index)

        if df_features is not None and not df_features.empty:
            obi_s = df_features["obi"].reindex(df.index).fillna(0.0).astype(float)
            tfi_s = df_features["tfi"].reindex(df.index).fillna(0.0).astype(float)
            spr_s = df_features["spread_bps"].reindex(df.index)\
                .fillna(self.max_spread + 1.0).astype(float)
        else:
            obi_s = pd.Series(0.0, index=df.index)
            tfi_s = pd.Series(0.0, index=df.index)
            spr_s = pd.Series(self.max_spread + 1.0, index=df.index)

        for t in range(warmup, n - 1):
            obi = float(obi_s.iloc[t]); tfi = float(tfi_s.iloc[t])
            spr = float(spr_s.iloc[t])
            m = mom.iloc[t]; m = float(m) if pd.notna(m) else 0.0
            al = bool(aligned_s.iloc[t])
            confs[t + 1] = _bn_edge(obi, tfi, spr, m, al)
            if not self._passes(obi, tfi, spr):
                continue
            signals[t + 1] = "LONG" if m > 0 else "SHORT"

        return pd.DataFrame({"signal": signals, "confidence": confs}, index=df.index)

# ============================================================
# ██ ESTRATEGIA D — ShortHunterSignal ██
# ============================================================
def _sh_rma(s, length):
    a = s.astype(float).values
    out = np.full(len(a), np.nan)
    if len(a) < length:
        return pd.Series(out, index=s.index)
    out[length - 1] = np.nanmean(a[:length])
    alpha = 1.0 / length
    for i in range(length, len(a)):
        out[i] = alpha * a[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=s.index)


def _sh_rsi(close, length=14):
    d = close.astype(float).diff()
    gain = d.clip(lower=0); loss = -d.clip(upper=0)
    ag = _sh_rma(gain, length); al = _sh_rma(loss, length)
    rs = ag / al.replace(0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).where(al != 0, 100.0)


def _sh_momentum_vec(df):
    close = df["close"].astype(float)
    ema_f = close.ewm(span=12, adjust=False).mean()
    ema_s = close.ewm(span=26, adjust=False).mean()
    line = ema_f - ema_s
    sig = line.ewm(span=9, adjust=False).mean()
    hist = line - sig
    rsi = _sh_rsi(close, 14)
    roc = close.pct_change(5) * 100
    vel = close.pct_change().rolling(3).mean()

    c1 = ((line < sig) & (line.shift(1) >= sig.shift(1))).astype(float)
    c2 = ((hist < 0) & (hist < hist.shift(1))).astype(float)
    c3 = ((rsi < 50) & (rsi < rsi.shift(1))).astype(float)
    c4 = ((roc < 0) & (roc < roc.shift(1))).astype(float)
    c5 = ((vel < 0) & (vel.abs() > vel.abs().rolling(20).mean())).astype(float)
    return ((c1 + c2 + c3 + c4 + c5) / 5.0).fillna(0.0)


def _sh_structure_vec(df, window=20):
    h = df["high"].astype(float); l = df["low"].astype(float)
    c = df["close"].astype(float); o = df["open"].astype(float)
    lh = h.rolling(window).max()
    c1 = (c < lh * 0.999).astype(float)
    rng = (h - l).replace(0, np.nan)
    up_w = h - pd.concat([o, c], axis=1).max(axis=1)
    wr = (up_w / rng).fillna(0.0)
    c2 = (wr.rolling(window, min_periods=1).max() > 0.6).astype(float)
    ss = l.rolling(5).min()
    c3 = (c < ss).astype(float)
    c4 = ((h < h.shift(4)) & (h.shift(1) < h.shift(2))).astype(float)
    return ((c1 + c2 + c3 + c4) / 4.0).fillna(0.0)


def _sh_orderflow_vec(df):
    h = df["high"].astype(float); l = df["low"].astype(float)
    c = df["close"].astype(float); v = df["volume"].astype(float)
    rng = (h - l).replace(0, np.nan)
    clv = ((2*c - h - l) / rng).fillna(0.0).clip(-1, 1)
    delta = v * clv
    d60 = delta.rolling(60, min_periods=1).sum()
    d180 = delta.rolling(180, min_periods=1).sum()
    c1 = (d180 < 0).astype(float)
    c2 = ((d60 < 0) & (d180 < 0)).astype(float)
    return ((c1 + c2) / 2.0).fillna(0.0)


class ShortHunterSignal:
    def __init__(self, threshold=60, weights=(0.65, 0.05, 0.30, 0.00), warmup=200):
        self.threshold = threshold
        self.weights = weights
        self.warmup = warmup

    def generate_series(self, df):
        n = len(df)
        signals = np.full(n, "NONE", dtype=object)
        confs = np.zeros(n)
        if n < self.warmup + 2:
            return pd.DataFrame({"signal": signals, "confidence": confs}, index=df.index)

        M = _sh_momentum_vec(df).values
        E = _sh_structure_vec(df).values
        F = _sh_orderflow_vec(df).values
        R = np.zeros_like(M)
        w = self.weights
        score = 100.0 * (w[0]*M + w[1]*E + w[2]*F + w[3]*R)

        for t in range(self.warmup, n - 1):
            if score[t] >= self.threshold:
                signals[t + 1] = "SHORT"  # SHORT-only
            confs[t + 1] = min(1.0, score[t] / 100.0)

        return pd.DataFrame({"signal": signals, "confidence": confs}, index=df.index)

# ============================================================
# ██ ADAPTADOR ██
# ============================================================
def resample_ohlcv(df, rule):
    agg = {"open": "first", "high": "max", "low": "min",
           "close": "last", "volume": "sum"}
    return df.resample(rule, label="left", closed="left").agg(agg).dropna()


def to_indexed(df):
    d = df.set_index("timestamp").sort_index()
    return d[["open", "high", "low", "close", "volume"]].astype(float)


def make_micro_proxy(df):
    h, l, c, o, v = df["high"], df["low"], df["close"], df["open"], df["volume"]
    rng = (h - l).replace(0, np.nan)
    obi = np.tanh(((c - l) / rng - 0.5) * 3.0).fillna(0.0)
    vol_ma = v.rolling(20).mean()
    tfi = np.tanh(np.sign(c - o) * v / (vol_ma + 1e-9)).fillna(0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    spread = ((atr / c.replace(0, np.nan)).fillna(0.0) * 3000).clip(0.5, 25.0)
    return pd.DataFrame({"obi": obi, "tfi": tfi, "spread_bps": spread}, index=df.index)


def get_signals(strategy, df, symbol):
    if strategy == "A":
        return PIDeltaSignal(symbol=f"{symbol}/USDT").generate_series(df)
    if strategy == "B":
        return KrishnaOmegaSignal(profile=KRISHNA_PROFILE).generate_series(df)
    if strategy == "C":
        return BNOroPuroSignal().generate_series(
            df, df_features=make_micro_proxy(df), df_htf=resample_ohlcv(df, "1h"))
    if strategy == "D":
        return ShortHunterSignal().generate_series(df)
    raise ValueError(strategy)

# ============================================================
# ██ MOTOR ██
# ============================================================
def _engine_atr(df, p):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(p).mean()


def run_engine(df, sig, symbol, tf):
    n = len(df)
    if n == 0:
        return pd.DataFrame()
    atr_prev = _engine_atr(df, CONFIG["atr_period_engine"]).shift(1).values
    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    idx = df.index
    signals = sig["signal"].reindex(df.index).fillna("NONE").values
    confs = sig["confidence"].reindex(df.index).fillna(0.0).values
    capital = CONFIG["initial_capital"]
    trades = []
    pos = None
    cb = CONFIG["commission_bps"] / 10000.0
    sb = CONFIG["slippage_bps"] / 10000.0

    for i in range(n):
        if pos is not None:
            ep = er = None
            if pos["dir"] == "LONG":
                if l[i] <= pos["sl"]: ep, er = pos["sl"], "SL"
                elif h[i] >= pos["tp"]: ep, er = pos["tp"], "TP"
            else:
                if h[i] >= pos["sl"]: ep, er = pos["sl"], "SL"
                elif l[i] <= pos["tp"]: ep, er = pos["tp"], "TP"
            if ep is None and (i - pos["entry_i"]) >= CONFIG["max_hold_bars"]:
                ep, er = c[i], "TIME"
            if ep is None and signals[i] != "NONE" and signals[i] != pos["dir"]:
                ep, er = c[i], "FLIP"
            if ep is not None:
                slip = ep * sb
                fill = ep - slip if pos["dir"] == "LONG" else ep + slip
                qty = pos["qty"]
                gross = ((fill - pos["entry_fill"]) if pos["dir"] == "LONG"
                         else (pos["entry_fill"] - fill)) * qty
                comm = (pos["entry_fill"] + fill) * qty * cb
                pnl = gross - comm
                capital += pnl
                trades.append({
                    "symbol": symbol, "timeframe": tf,
                    "direction": pos["dir"],
                    "entry_dt": idx[pos["entry_i"]], "exit_dt": idx[i],
                    "entry_price": pos["entry_fill"], "exit_price": fill,
                    "qty": qty, "gross": gross, "commission": comm,
                    "slippage": 2 * slip * qty, "pnl": pnl,
                    "duration_bars": i - pos["entry_i"],
                    "exit_reason": er, "confidence": pos["confidence"],
                })
                pos = None
        if pos is None and signals[i] != "NONE":
            atr_i = atr_prev[i]
            if not np.isfinite(atr_i) or atr_i <= 0: continue
            entry = o[i]
            if entry <= 0: continue
            sl_d = CONFIG["sl_atr_mult"] * atr_i
            tp_d = CONFIG["tp_atr_mult"] * atr_i
            qty = (capital * CONFIG["risk_per_trade"]) / sl_d
            qty = min(qty, capital / entry)
            if qty <= 0: continue
            slip = entry * sb
            fill = entry + slip if signals[i] == "LONG" else entry - slip
            sl = fill - sl_d if signals[i] == "LONG" else fill + sl_d
            tp = fill + tp_d if signals[i] == "LONG" else fill - tp_d
            pos = {"dir": signals[i], "entry_i": i, "entry_fill": fill,
                   "qty": qty, "sl": sl, "tp": tp,
                   "confidence": float(confs[i])}

    if pos is not None:
        i = n - 1
        slip = c[i] * sb
        fill = c[i] - slip if pos["dir"] == "LONG" else c[i] + slip
        qty = pos["qty"]
        gross = ((fill - pos["entry_fill"]) if pos["dir"] == "LONG"
                 else (pos["entry_fill"] - fill)) * qty
        comm = (pos["entry_fill"] + fill) * qty * cb
        pnl = gross - comm
        trades.append({
            "symbol": symbol, "timeframe": tf, "direction": pos["dir"],
            "entry_dt": idx[pos["entry_i"]], "exit_dt": idx[i],
            "entry_price": pos["entry_fill"], "exit_price": fill,
            "qty": qty, "gross": gross, "commission": comm,
            "slippage": 2 * slip * qty, "pnl": pnl,
            "duration_bars": i - pos["entry_i"], "exit_reason": "EOD",
            "confidence": pos["confidence"],
        })
    return pd.DataFrame(trades)

# ============================================================
# ██ MÉTRICAS ██
# ============================================================
def _mdd(arr):
    a = np.asarray(arr, dtype=float)
    if len(a) == 0: return 0.0, 0.0
    peak = np.maximum.accumulate(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, (a - peak) / peak, 0.0)
    neg = dd[dd < 0]
    return float(dd.min()), (float(neg.mean()) if len(neg) else 0.0)


def _sharpe_sortino(eq):
    if len(eq) < 2: return 0.0, 0.0
    try:
        daily = eq.resample("1D").last().dropna()
    except Exception:
        return 0.0, 0.0
    r = daily.pct_change().dropna()
    if len(r) < 2 or r.std() == 0: return 0.0, 0.0
    sh = float(r.mean() / r.std() * math.sqrt(365))
    neg = r[r < 0]
    so = float(r.mean() / neg.std() * math.sqrt(365)) if len(neg) >= 2 and neg.std() > 0 else 0.0
    return sh, so


def equity_from_trades(trades):
    if trades is None or len(trades) == 0:
        return pd.Series(dtype=float)
    t = trades.sort_values("exit_dt").reset_index(drop=True)
    eq = CONFIG["initial_capital"] + t["pnl"].cumsum().values
    return pd.Series(eq, index=pd.to_datetime(t["exit_dt"]))


def metrics(trades, equity):
    e = {"trades": 0, "longs": 0, "shorts": 0, "win_rate": 0.0,
         "profit_factor": 0.0, "expectancy": 0.0, "sharpe": 0.0,
         "sortino": 0.0, "max_dd": 0.0, "avg_dd": 0.0,
         "net_profit": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
         "avg_trade": 0.0, "best_trade": 0.0, "worst_trade": 0.0,
         "avg_duration": 0.0, "commission": 0.0, "slippage": 0.0}
    if trades is None or len(trades) == 0: return e
    p = trades["pnl"].values
    w = p[p > 0]; lo = p[p < 0]
    gp = float(w.sum()) if len(w) else 0.0
    gl = float(lo.sum()) if len(lo) else 0.0
    pf = gp / abs(gl) if gl != 0 else (float("inf") if gp > 0 else 0.0)
    n = len(trades)
    if isinstance(equity, pd.Series):
        sh, so = _sharpe_sortino(equity); mdd, add = _mdd(equity.values)
    else:
        sh = so = 0.0; mdd, add = _mdd(equity)
    return {"trades": n,
            "longs": int((trades["direction"] == "LONG").sum()),
            "shorts": int((trades["direction"] == "SHORT").sum()),
            "win_rate": len(w) / n, "profit_factor": pf,
            "expectancy": float(p.mean()), "sharpe": sh, "sortino": so,
            "max_dd": mdd, "avg_dd": add, "net_profit": float(p.sum()),
            "gross_profit": gp, "gross_loss": gl, "avg_trade": float(p.mean()),
            "best_trade": float(p.max()) if n else 0.0,
            "worst_trade": float(p.min()) if n else 0.0,
            "avg_duration": float(trades["duration_bars"].mean()) if n else 0.0,
            "commission": float(trades["commission"].sum()),
            "slippage": float(trades["slippage"].sum())}

# ============================================================
# ██ PIPELINE ██
# ============================================================
def run_strategy(strategy, data_1m, tfs):
    """Corre una estrategia sobre todos los símbolos y timeframes."""
    by_tf = {}
    all_trades = []
    per_symbol = {}
    for tf_name, rule in tfs:
        print(f"    {strategy} TF={tf_name}…", end=" ", flush=True)
        tf_trades = []
        for sym, raw in data_1m.items():
            df = to_indexed(raw)
            if tf_name != "1m":
                df = resample_ohlcv(df, rule)
            if len(df) < 100:
                continue
            try:
                sig = get_signals(strategy, df, sym)
            except Exception as e:
                print(f"[{sym}:{e}]", end=" ", flush=True)
                continue
            tr = run_engine(df, sig, sym, tf_name)
            if len(tr):
                tf_trades.append(tr)
                per_symbol.setdefault(sym, []).append(tr)
        tdf = pd.concat(tf_trades, ignore_index=True) if tf_trades else pd.DataFrame()
        if not tdf.empty:
            tdf = tdf.sort_values("exit_dt").reset_index(drop=True)
            eq = equity_from_trades(tdf); all_trades.append(tdf)
        else:
            eq = pd.Series(dtype=float)
        by_tf[tf_name] = {"trades": tdf, "equity": eq, "metrics": metrics(tdf, eq)}
        print(f"{len(tdf)}t", flush=True)

    if all_trades:
        gt = pd.concat(all_trades, ignore_index=True)\
            .sort_values("exit_dt").reset_index(drop=True)
        geq = equity_from_trades(gt)
    else:
        gt = pd.DataFrame(); geq = pd.Series(dtype=float)

    per_symbol_trades = {s: pd.concat(lst, ignore_index=True)
                        .sort_values("exit_dt").reset_index(drop=True)
                        for s, lst in per_symbol.items()}

    return {"trades": gt, "equity": geq, "metrics": metrics(gt, geq),
            "by_timeframe": by_tf, "per_symbol": per_symbol_trades}

# ============================================================
# ██ FORMATO ██
# ============================================================
def f_pct(x):
    if isinstance(x, float):
        if math.isinf(x): return "∞"
        if math.isnan(x): return "—"
        return f"{x*100:.2f}%"
    return str(x)


def f_val(x, d=2):
    if isinstance(x, float):
        if math.isinf(x): return "∞"
        if math.isnan(x): return "—"
        return f"{x:.{d}f}"
    return str(x)

# ============================================================
# ██ REPORTE POR ESTRATEGIA ██
# ============================================================
def write_strategy_report(strategy, res, tfs):
    m = res["metrics"]; t = res["trades"]
    path = os.path.join(BASE_DIR, f"Backtest_Estrategia_{strategy}.md")
    L = [f"# Backtest Estrategia {strategy}",
         f"_Generado {datetime.now(timezone.utc).isoformat()}_", "",
         "## Configuración", "",
         f"- Símbolos: {', '.join(SYMBOLS)}",
         f"- Días: {DAYS_BACK}",
         f"- Timeframes: {', '.join(tf for tf,_ in tfs)}",
         f"- Capital: {CONFIG['initial_capital']:.2f} USDT",
         f"- Comisión: {CONFIG['commission_bps']} bps/lado",
         f"- Slippage: {CONFIG['slippage_bps']} bps/lado",
         f"- Riesgo: {CONFIG['risk_per_trade']*100:.2f}%",
         f"- SL: {CONFIG['sl_atr_mult']}·ATR · TP: {CONFIG['tp_atr_mult']}·ATR",
         f"- Max hold: {CONFIG['max_hold_bars']} velas", "",
         "## Métricas globales", "", "| Métrica | Valor |", "|---|---|"]
    for k, lbl, p in [("trades","Trades",0),("longs","Longs",0),("shorts","Shorts",0),
        ("win_rate","Win Rate",1),("profit_factor","Profit Factor",0),
        ("expectancy","Expectancy (USDT)",0),("sharpe","Sharpe",0),("sortino","Sortino",0),
        ("max_dd","Max Drawdown",1),("avg_dd","Drawdown promedio",1),
        ("net_profit","Profit Neto",0),("gross_profit","Profit Bruto",0),
        ("gross_loss","Loss Bruta",0),("avg_trade","Promedio/trade",0),
        ("best_trade","Mejor trade",0),("worst_trade","Peor trade",0),
        ("avg_duration","Duración promedio (velas)",0),
        ("commission","Comisión total",0),("slippage","Slippage total",0)]:
        v = m.get(k, 0)
        L.append(f"| {lbl} | {f_pct(v) if p else f_val(v)} |")
    if m.get("trades", 0):
        pl = m["longs"]/m["trades"]*100
        L.append(f"| % Long | {pl:.1f}% |"); L.append(f"| % Short | {100-pl:.1f}% |")

    # Timeframes
    L += ["", "## Por timeframe", "",
          "| TF | Trades | WR | PF | Expectancy | Max DD | Net |",
          "|---|---|---|---|---|---|---|"]
    for tf, _ in tfs:
        mt = res["by_timeframe"][tf]["metrics"]
        L.append(f"| {tf} | {mt['trades']} | {f_pct(mt['win_rate'])} | "
                 f"{f_val(mt['profit_factor'])} | {f_val(mt['expectancy'])} | "
                 f"{f_pct(mt['max_dd'])} | {f_val(mt['net_profit'])} |")

    # Per symbol (ALL symbols)
    L += ["", "## Por activo (todos)", "",
          "| Activo | Trades | WR | PF | Expectancy | Net | Max DD |",
          "|---|---|---|---|---|---|---|"]
    for sym in SYMBOLS:
        g = res["per_symbol"].get(sym)
        if g is None or len(g) == 0:
            L.append(f"| {sym} | 0 | — | — | — | 0.00 | — |")
            continue
        eq_s = CONFIG["initial_capital"] + g["pnl"].cumsum()
        mdd, _ = _mdd(eq_s.values)
        w = (g["pnl"] > 0).sum()
        gp = g.loc[g["pnl"] > 0, "pnl"].sum()
        gl = g.loc[g["pnl"] < 0, "pnl"].sum()
        pf = gp/abs(gl) if gl != 0 else (float("inf") if gp > 0 else 0.0)
        L.append(f"| {sym} | {len(g)} | {f_pct(w/len(g))} | {f_val(pf)} | "
                 f"{f_val(g['pnl'].mean())} | {f_val(g['pnl'].sum())} | {f_pct(mdd)} |")

    if not t.empty:
        pnl = t["pnl"].values
        L += ["", "## Distribución de PnL", "",
              f"- Media: {pnl.mean():.4f}", f"- Std: {pnl.std():.4f}",
              f"- P5: {np.percentile(pnl, 5):.4f}",
              f"- P25: {np.percentile(pnl, 25):.4f}",
              f"- P50: {np.percentile(pnl, 50):.4f}",
              f"- P75: {np.percentile(pnl, 75):.4f}",
              f"- P95: {np.percentile(pnl, 95):.4f}",
              f"- Mejor: {pnl.max():.4f}", f"- Peor: {pnl.min():.4f}"]

    if strategy == "C":
        L += ["", "## Nota Estrategia C", "",
              "Usa proxy OHLCV→microestructura (`make_micro_proxy`). No es el "
              "flujo real de order book. Resultados de C: aproximación."]
    if strategy == "D":
        L += ["", "## Nota Estrategia D (Short Hunter)", "",
              "Short-only. Score = 100·(0.65·M + 0.05·E + 0.30·F). "
              "Umbral de entrada: 60. Warmup: 200 velas."]

    with open(path, "w", encoding="utf-8") as f: f.write("\n".join(L))
    print(f"  → {path}")

# ============================================================
# ██ REPORTE COMPARATIVO ██
# ============================================================
def write_comparative_report(results, tfs, combos):
    path = os.path.join(BASE_DIR, "Comparativa_Final.md")
    available = list(results.keys())
    L = [f"# Comparativa Final — {' / '.join(available)}",
         f"_Generado {datetime.now(timezone.utc).isoformat()}_", "",
         f"Activos: {', '.join(SYMBOLS)} · Días: {DAYS_BACK} · "
         f"TFs: {', '.join(tf for tf,_ in tfs)}", ""]

    # 1. Global
    L += ["## 1. Métricas globales", "",
          "| Métrica | " + " | ".join(available) + " |",
          "|---|" + "---|" * len(available)]
    for k, lbl, p in [("trades","Trades",0),("win_rate","Win Rate",1),
        ("profit_factor","Profit Factor",0),("expectancy","Expectancy",0),
        ("sharpe","Sharpe",0),("sortino","Sortino",0),
        ("max_dd","Max DD",1),("net_profit","Net",0),
        ("avg_trade","Avg/Trade",0),("best_trade","Best",0),
        ("worst_trade","Worst",0),("avg_duration","Avg bars",0),
        ("commission","Comisión",0),("slippage","Slippage",0)]:
        vals = [f_pct(results[n]["metrics"].get(k,0)) if p
                else f_val(results[n]["metrics"].get(k,0)) for n in available]
        L.append(f"| {lbl} | " + " | ".join(vals) + " |")

    # 2. Per timeframe
    L += ["", "## 2. Por timeframe", ""]
    for tf, _ in tfs:
        L += [f"### {tf}", "",
              "| Estrategia | Trades | WR | PF | Max DD | Net |",
              "|---|---|---|---|---|---|"]
        for n in available:
            mt = results[n]["by_timeframe"][tf]["metrics"]
            L.append(f"| {n} | {mt['trades']} | {f_pct(mt['win_rate'])} | "
                     f"{f_val(mt['profit_factor'])} | {f_pct(mt['max_dd'])} | "
                     f"{f_val(mt['net_profit'])} |")
        L.append("")

    # 3. Matrix Activo × Estrategia — Profit Neto
    L += ["## 3. Matriz Activo × Estrategia (Profit Neto)", "",
          "| Activo | " + " | ".join(available) + " |",
          "|---|" + "---|" * len(available)]
    for sym in SYMBOLS:
        row = [f"| {sym}"]
        for n in available:
            g = results[n]["per_symbol"].get(sym)
            net = g["pnl"].sum() if g is not None and len(g) > 0 else 0.0
            row.append(f_val(net))
        L.append(" | ".join(row) + " |")

    # 4. Matrix Activo × Estrategia — Profit Factor
    L += ["", "## 4. Matriz Activo × Estrategia (Profit Factor)", "",
          "| Activo | " + " | ".join(available) + " |",
          "|---|" + "---|" * len(available)]
    for sym in SYMBOLS:
        row = [f"| {sym}"]
        for n in available:
            g = results[n]["per_symbol"].get(sym)
            if g is None or len(g) == 0:
                row.append("—")
            else:
                gp = g.loc[g["pnl"] > 0, "pnl"].sum()
                gl = g.loc[g["pnl"] < 0, "pnl"].sum()
                pf = gp/abs(gl) if gl != 0 else (float("inf") if gp > 0 else 0.0)
                row.append(f_val(pf))
        L.append(" | ".join(row) + " |")

    # 5. Matrix Activo × Estrategia — Win Rate
    L += ["", "## 5. Matriz Activo × Estrategia (Win Rate)", "",
          "| Activo | " + " | ".join(available) + " |",
          "|---|" + "---|" * len(available)]
    for sym in SYMBOLS:
        row = [f"| {sym}"]
        for n in available:
            g = results[n]["per_symbol"].get(sym)
            if g is None or len(g) == 0:
                row.append("—")
            else:
                row.append(f_pct((g["pnl"] > 0).sum() / len(g)))
        L.append(" | ".join(row) + " |")

    # 6. Matrix Activo × Estrategia — Max DD
    L += ["", "## 6. Matriz Activo × Estrategia (Max DD)", "",
          "| Activo | " + " | ".join(available) + " |",
          "|---|" + "---|" * len(available)]
    for sym in SYMBOLS:
        row = [f"| {sym}"]
        for n in available:
            g = results[n]["per_symbol"].get(sym)
            if g is None or len(g) == 0:
                row.append("—")
            else:
                eq = CONFIG["initial_capital"] + g["pnl"].cumsum()
                mdd, _ = _mdd(eq.values)
                row.append(f_pct(mdd))
        L.append(" | ".join(row) + " |")

    # 7. Ranking de activos por estrategia
    L += ["", "## 7. Ranking de activos por estrategia (por Net Profit)", ""]
    for n in available:
        L.append(f"### Estrategia {n}")
        L.append("")
        ranked = []
        for sym in SYMBOLS:
            g = results[n]["per_symbol"].get(sym)
            net = g["pnl"].sum() if g is not None and len(g) > 0 else 0.0
            ranked.append((sym, net))
        ranked.sort(key=lambda x: x[1], reverse=True)
        L.append("| # | Activo | Net Profit |")
        L.append("|---|---|---|")
        for i, (sym, net) in enumerate(ranked, 1):
            L.append(f"| {i} | {sym} | {f_val(net)} |")
        L.append("")

    # 8. Correlación de PnL diario entre activos (por estrategia)
    L += ["## 8. Correlación de PnL diario entre activos", ""]
    for n in available:
        daily = {}
        for sym in SYMBOLS:
            g = results[n]["per_symbol"].get(sym)
            if g is None or len(g) == 0:
                daily[sym] = pd.Series(dtype=float)
                continue
            s = g.copy()
            s["day"] = pd.to_datetime(s["exit_dt"]).dt.date
            daily[sym] = s.groupby("day")["pnl"].sum()
        ddf = pd.DataFrame(daily).fillna(0.0)
        if len(ddf) >= 2 and len(ddf.columns) >= 2:
            L.append(f"### Estrategia {n}")
            L.append("")
            L.append("```")
            L.append(ddf.corr().round(2).to_string())
            L.append("```")
            L.append("")

    # 9. Correlación entre estrategias (agregado)
    L += ["## 9. Correlación entre estrategias", ""]
    daily = {}
    for n in available:
        t = results[n]["trades"]
        if t.empty: daily[n] = pd.Series(dtype=float); continue
        s = t.copy(); s["day"] = pd.to_datetime(s["exit_dt"]).dt.date
        daily[n] = s.groupby("day")["pnl"].sum()
    ddf = pd.DataFrame(daily).fillna(0.0)
    if len(ddf) >= 2 and len(ddf.columns) >= 2:
        corr = ddf.corr()
        L.append("```"); L.append(corr.round(3).to_string()); L.append("```")
        L.append("")
        L.append("_Interpretación:_")
        for i, a in enumerate(available):
            for b in available[i+1:]:
                c = float(corr.loc[a, b])
                if c > 0.7: tag = "alta redundancia"
                elif c > 0.3: tag = "complementariedad moderada"
                else: tag = "baja correlación (diversificación)"
                L.append(f"- {a}↔{b} = {c:.2f} → {tag}")

    # 10. Combinaciones
    L += ["", "## 10. Combinaciones (portafolio naïve)", "",
          "Suma de PnLs de estrategias independientes, cada una con capital completo.", "",
          "| Combo | Trades | WR | PF | Expectancy | Max DD | Net |",
          "|---|---|---|---|---|---|---|"]
    for combo_name, combo_res in combos.items():
        m = combo_res["metrics"]
        L.append(f"| {combo_name} | {m['trades']} | {f_pct(m['win_rate'])} | "
                 f"{f_val(m['profit_factor'])} | {f_val(m['expectancy'])} | "
                 f"{f_pct(m['max_dd'])} | {f_val(m['net_profit'])} |")

    # 11. Ranking final de estrategias
    def rk(m):
        pf = m["profit_factor"] if not math.isinf(m["profit_factor"]) else 1e9
        return (pf, m["expectancy"], -m["max_dd"], m["sharpe"], m["net_profit"])
    ranking = sorted(available, key=lambda n: rk(results[n]["metrics"]), reverse=True)
    L += ["", "## 11. Ranking final de estrategias", "",
          "Criterio: (PF, Expectancy, -Max DD, Sharpe, Net).", ""]
    for i, n in enumerate(ranking, 1):
        m = results[n]["metrics"]
        L.append(f"{i}. **{n}** — PF={f_val(m['profit_factor'])}, "
                 f"Exp={f_val(m['expectancy'])}, DD={f_pct(m['max_dd'])}, "
                 f"Sharpe={f_val(m['sharpe'])}, Net={f_val(m['net_profit'])}")
    L.append("")

    # 12. Conclusión
    best = ranking[0]
    best_m = results[best]["metrics"]
    L += ["## 12. Conclusión cuantitativa", "",
          f"- **Mejor estrategia individual**: {best} "
          f"(PF={f_val(best_m['profit_factor'])}, Net={f_val(best_m['net_profit'])}).",
          f"- **Mejor combo**: {max(combos, key=lambda c: combos[c]['metrics']['net_profit'])} "
          f"por Net Profit."]

    with open(path, "w", encoding="utf-8") as f: f.write("\n".join(L))
    print(f"  → {path}")

# ============================================================
# ██ MAIN ██
# ============================================================
def build_combinations(results):
    """Combina estrategias como portafolio (suma de PnLs)."""
    combos = {}
    names = list(results.keys())
    combos_to_build = []
    for i in range(2, len(names) + 1):
        for combo in _combinations(names, i):
            if len(combo) >= 2:
                combos_to_build.append(combo)
    for combo in combos_to_build:
        all_trades = []
        for n in combo:
            if not results[n]["trades"].empty:
                all_trades.append(results[n]["trades"])
        if not all_trades:
            combos["+".join(combo)] = {"trades": pd.DataFrame(),
                                       "metrics": metrics(pd.DataFrame(), pd.Series(dtype=float))}
            continue
        combined = pd.concat(all_trades, ignore_index=True)\
            .sort_values("exit_dt").reset_index(drop=True)
        eq = equity_from_trades(combined)
        combos["+".join(combo)] = {"trades": combined, "metrics": metrics(combined, eq)}
    return combos


def _combinations(lst, r):
    """Genera combinaciones r-a-r."""
    from itertools import combinations as _c
    return _c(lst, r)


def main():
    t0 = time.time()
    print("=" * 78)
    print(" BACKTEST RUNNER — A / B / C / D (Short Hunter)")
    print("=" * 78)
    print(f"Cache:       {CACHE_DIR}")
    print(f"Símbolos:    {SYMBOLS}")
    print(f"Días:        {DAYS_BACK}")
    print(f"Timeframes:  {[t[0] for t in TIMEFRAMES_DEFAULT]}")
    print(f"Perfil B:    {KRISHNA_PROFILE}")
    print(f"Test mode:   {TEST_MODE}")
    print()

    data = load_all_data()
    if not data:
        raise SystemExit("No se pudo cargar ningún símbolo.")
    total = sum(len(d) for d in data.values())
    print(f"\n  {len(data)} activos · {total:,} velas 1m\n")

    results: Dict[str, Dict[str, Any]] = {}
    for strat in STRATEGIES:
        print(f"Ejecutando Estrategia {strat}…")
        try:
            res = run_strategy(strat, data, TIMEFRAMES_DEFAULT)
            results[strat] = res
            m = res["metrics"]
            print(f"  ✔ {m['trades']} trades · WR={f_pct(m['win_rate'])} · "
                  f"PF={f_val(m['profit_factor'])} · Net={f_val(m['net_profit'])}")
        except Exception as e:
            print(f"  ✘ {e}")
            import traceback; traceback.print_exc()
        print()

    combos = build_combinations(results)

    print("Escribiendo informes…")
    for strat in STRATEGIES:
        if strat in results:
            write_strategy_report(strat, results[strat], TIMEFRAMES_DEFAULT)
            results[strat]["trades"].to_csv(
                os.path.join(BASE_DIR, f"trades_{strat}.csv"), index=False)
            results[strat]["equity"].to_csv(
                os.path.join(BASE_DIR, f"equity_{strat}.csv"),
                index=True, header=["equity"])

    write_comparative_report(results, TIMEFRAMES_DEFAULT, combos)

    print(f"\nTiempo total: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
