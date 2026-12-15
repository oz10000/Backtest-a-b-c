#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtester_v10.py — D.A.P.S. Omega · Multi-Exchange Fallback · Per-Asset Native
================================================================================
Rewrites completos respecto a v9:
  * Cadena de 8 fallbacks: Binance → Bybit → KuCoin → Gate.io → OKX →
    Coinbase → Bitfinex → Kraken
  * Validación de cobertura (>= 50% de days*1440) por activo
  * sys.exit(1) en cualquier fallo crítico (exit code real para CI)
  * ZIP export `daps_v10_report.zip` con todos los artefactos
  * Per-asset optimization obligatoria (threshold/sl/tp/be/trail/dir/entry)
  * Funnel audit completo (signal → trade con outcomes detallados)
  * Tabla de métricas con TODOS los activos (N=0 visible)
  * Diagnóstico automático de "por qué no hay trades"
  * Default 7 días (configurable via --days / AQRE_DAYS)

Uso:
    python backtester_v10.py --days 7
    python backtester_v10.py --days 30
    python backtester_v10.py --days 90
    AQRE_DAYS=7 python backtester_v10.py
"""

import os, sys, json, math, time, warnings, hashlib, zipfile, io, argparse
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

try:
    import requests as _rq
    _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False
    import urllib.request, urllib.parse

# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
BASE_DIR  = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
OUT_DIR   = BASE_DIR
os.makedirs(CACHE_DIR, exist_ok=True)

SEED   = 42
QUICK  = os.environ.get("AQRE_QUICK", "0") == "1"
SYMBOLS = [s.strip().upper() for s in os.environ.get(
    "AQRE_SYMBOLS", "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC"
).split(",") if s.strip()]

WARMUP_BARS = 200
MAX_WAIT    = 20
REGIMES     = ("trend", "range", "vol_high", "vol_low", "expansion", "compression")

SIM_CONFIG = {
    "initial_capital": 10000.0, "leverage": 1.0,
    "commission_bps": 10.0, "slippage_bps": 5.0, "spread_bps": 5.0,
    "risk_per_trade": 0.01, "max_concurrent_positions": 1,
}

# Space per-asset (cada activo optimiza esto independientemente)
PER_ASSET_SPACE = {
    "threshold":  [45, 50, 55, 60, 65, 70, 75, 80, 85],
    "margin_min": [0, 3, 5, 8, 12],
    "horizon":    [15, 25, 35, 45, 60],
    "sl_atr":     [1.0, 1.5, 2.0, 2.5, 3.0],
    "tp_atr":     [1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
    "be_atr":     [0.0, 0.5, 1.0, 1.5, 2.0],
    "entry_type": ["immediate", "confirm", "breakout"],
    "trail":      ["none", "after_be", "immediate"],
    "direction":  ["short", "long"],
}

MIN_N_TRAIN    = 8
MIN_N_VAL      = 5
MIN_N_OOS      = 5
MIN_N_RELIABLE = 20

OBJ_W = {"expectancy": 0.40, "pf": 0.20, "stability": 0.15,
         "dd_penalty": 0.10, "overfit": 0.15}

EXCHANGE_CHAIN = ["binance", "bybit", "kucoin", "gateio",
                  "okx", "coinbase", "bitfinex", "kraken"]

# ══════════════════════════════════════════════════════════════════════════
# UTILIDADES
# ══════════════════════════════════════════════════════════════════════════
def log(m):  print(f"  {m}", flush=True)
def head(t): print("=" * 78); print(t.center(78)); print("=" * 78)

def total_cost_bps():
    return SIM_CONFIG["commission_bps"] + SIM_CONFIG["slippage_bps"] + SIM_CONFIG["spread_bps"]

def _safe_tanh(x, clip=10.0):
    is_series = isinstance(x, pd.Series)
    a = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0,
                      posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(a, -clip, clip))
    return pd.Series(out, index=x.index) if is_series else out

def _to_score(raw, w=500):
    if isinstance(raw, np.ndarray):
        raw = pd.Series(raw)
    mu = raw.rolling(w, min_periods=100).mean()
    sd = raw.rolling(w, min_periods=100).std()
    sd = sd.where(sd > 1e-6, 1e-6)
    z = (raw - mu) / sd
    return (50 + 50 * _safe_tanh(z * 0.7)).fillna(50.0)

# ══════════════════════════════════════════════════════════════════════════
# HTTP con retry
# ══════════════════════════════════════════════════════════════════════════
def _http_json(url, params=None, timeout=20, retries=3):
    for attempt in range(retries):
        try:
            if _HAVE_RQ:
                r = _rq.get(url, params=params or {}, timeout=timeout,
                            headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                return r.json()
            else:
                qs = urllib.parse.urlencode(params or {})
                req = urllib.request.Request(
                    f"{url}?{qs}" if qs else url,
                    headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return None

def _normalize(df):
    if df is None or df.empty:
        return None
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "timestamp" not in df.columns:
        return None
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce")
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for c in ["open", "high", "low", "close", "volume"]:
        if c not in df.columns:
            return None
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp")
              .sort_values("timestamp")
              .reset_index(drop=True))

def _rows_to_df(rows):
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp")
    return _normalize(df)

# ══════════════════════════════════════════════════════════════════════════
# FETCHERS POR EXCHANGE
# ══════════════════════════════════════════════════════════════════════════
def _fetch_binance(symbol, days):
    end = int(time.time() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.binance.com/api/v3/klines",
                       {"symbol": f"{symbol}USDT", "interval": "1m",
                        "startTime": cur, "endTime": end, "limit": 1000})
        if not j or not isinstance(j, list) or len(j) == 0:
            break
        for k in j:
            if len(k) < 6:
                continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(j[-1][0]) + 60000
        time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_bybit(symbol, days):
    end = int(time.time() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.bybit.com/v5/market/kline",
                       {"category": "spot", "symbol": f"{symbol}USDT",
                        "interval": "1", "start": cur, "end": end, "limit": 1000})
        batch = (j or {}).get("result", {}).get("list", [])
        if not batch:
            break
        for k in batch:
            if len(k) < 6:
                continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(batch[-1][0]) + 60000
        time.sleep(0.15)
    return _rows_to_df(rows)

def _fetch_kucoin(symbol, days):
    end = int(time.time() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], end
    while cur > start:
        j = _http_json("https://api.kucoin.com/api/v1/market/candles",
                       {"symbol": f"{symbol}-USDT", "type": "1min",
                        "startAt": (cur - 1500 * 60000) // 1000,
                        "endAt": cur // 1000})
        batch = (j or {}).get("data", [])
        if not batch:
            break
        for k in batch:
            if len(k) < 6:
                continue
            # KuCoin formato: [time, open, close, high, low, volume]
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[1]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[5])})
        oldest = min(int(k[0]) * 1000 for k in batch)
        if oldest >= cur:
            break
        cur = oldest - 60000
        time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_gateio(symbol, days):
    end = int(time.time())
    start = end - days * 86400
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.gateio.ws/api/v4/spot/candlesticks",
                       {"currency_pair": f"{symbol}_USDT", "interval": "1m",
                        "from": cur, "to": min(cur + 1000 * 60, end)})
        if not j or not isinstance(j, list) or len(j) == 0:
            break
        for k in j:
            if len(k) < 7:
                continue
            # Gate formato: [time, quote_vol, close, high, low, open, base_vol, ...]
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[5]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[6])})
        cur = int(j[-1][0]) + 60
        time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    max_loops = (need // 100) + 20
    for _ in range(max_loops):
        params = {"instId": inst, "bar": "1m", "limit": "100"}
        if after:
            params["after"] = str(after)
        j = _http_json("https://www.okx.com/api/v5/market/history-candles", params)
        if not j or j.get("code") != "0":
            break
        batch = j.get("data", [])
        if not batch:
            break
        for c in batch:
            if len(c) < 9 or c[8] != "1":
                continue
            rows.append({"timestamp": int(c[0]), "open": float(c[1]),
                         "high": float(c[2]), "low": float(c[3]),
                         "close": float(c[4]), "volume": float(c[5])})
        after = min(int(c[0]) for c in batch)
        if len(rows) >= need:
            break
        time.sleep(0.12)
    return _rows_to_df(rows)

def _fetch_coinbase(symbol, days):
    end = int(time.time())
    start = end - days * 86400
    rows, cur = [], end
    while cur > start:
        j = _http_json(
            f"https://api.exchange.coinbase.com/products/{symbol}-USD/candles",
            {"granularity": 60, "start": cur - 300 * 60, "end": cur})
        if not j or not isinstance(j, list) or len(j) == 0:
            break
        for k in j:
            if len(k) < 6:
                continue
            # Coinbase: [time, low, high, open, close, volume]
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[3]),
                         "high": float(k[2]), "low": float(k[1]),
                         "close": float(k[4]), "volume": float(k[5])})
        oldest = min(int(k[0]) for k in j) * 1000
        if oldest >= cur:
            break
        cur = oldest - 60000
        time.sleep(0.12)
    return _rows_to_df(rows)

def _fetch_bitfinex(symbol, days):
    end = int(time.time()) * 1000
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        j = _http_json(
            f"https://api-pub.bitfinex.com/v2/candles/trade:1m:t{symbol}USD/hist",
            {"sort": 1, "limit": 1000, "start": cur, "end": end})
        if not j or not isinstance(j, list) or len(j) == 0:
            break
        for k in j:
            if len(k) < 6:
                continue
            # Bitfinex: [mts, open, close, high, low, volume]
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[5])})
        cur = int(j[-1][0]) + 60000
        time.sleep(2.1)
    return _rows_to_df(rows)

def _fetch_kraken(symbol, days):
    """Kraken: máximo 720 velas (12h) — último recurso."""
    pair_map = {"BTC": "XBTUSD", "ETH": "ETHUSD", "XRP": "XRPUSD",
                "LTC": "LTCUSD", "DOGE": "XDGUSD"}
    pair = pair_map.get(symbol, f"{symbol}USD")
    j = _http_json("https://api.kraken.com/0/public/OHLC",
                   {"pair": pair, "interval": 1})
    if not j or j.get("error"):
        return None
    result = j.get("result", {})
    rows = []
    for key, val in result.items():
        if key == "last" or not isinstance(val, list):
            continue
        for c in val:
            if len(c) < 7:
                continue
            rows.append({"timestamp": int(c[0]) * 1000, "open": float(c[1]),
                         "high": float(c[2]), "low": float(c[3]),
                         "close": float(c[4]), "volume": float(c[6])})
    return _rows_to_df(rows)

# ══════════════════════════════════════════════════════════════════════════
# FALLBACK ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════
FETCHERS = {
    "binance":  _fetch_binance,
    "bybit":    _fetch_bybit,
    "kucoin":   _fetch_kucoin,
    "gateio":   _fetch_gateio,
    "okx":      _fetch_okx,
    "coinbase": _fetch_coinbase,
    "bitfinex": _fetch_bitfinex,
    "kraken":   _fetch_kraken,
}

def fetch_with_fallbacks(symbol, days):
    expected = days * 1440
    min_accept = int(expected * 0.5)
    for name in EXCHANGE_CHAIN:
        try:
            df = FETCHERS[name](symbol, days)
            if df is not None and len(df) >= min_accept:
                print(f"    [{symbol}] ✅ {name}: {len(df)} velas "
                      f"({len(df)/expected:.1%})", flush=True)
                return df, name
            elif df is not None:
                print(f"    [{symbol}] ⚠️  {name}: {len(df)} velas "
                      f"({len(df)/expected:.1%}) — insuficiente", flush=True)
            else:
                print(f"    [{symbol}] ❌ {name}: sin datos", flush=True)
        except Exception as e:
            print(f"    [{symbol}] ❌ {name}: {type(e).__name__}: {e}", flush=True)
    print(f"    [{symbol}] 🔴 TODOS los fallbacks fallaron", flush=True)
    return None, None

def load_candles(symbol, days, force=False):
    cache_f = os.path.join(
        CACHE_DIR,
        f"{symbol}_{days}d_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.csv")
    min_rows = max(500, days * 1440 // 2)
    if not force and os.path.exists(cache_f):
        try:
            df = pd.read_csv(cache_f)
            if len(df) >= min_rows:
                print(f"    [{symbol}] 📦 cache: {len(df)} velas", flush=True)
                return _normalize(df)
        except Exception:
            pass
    df, _ = fetch_with_fallbacks(symbol, days)
    if df is None:
        return None
    try:
        df.to_csv(cache_f, index=False)
    except Exception:
        pass
    return df

def load_panel(symbols, days, force=False, workers=3):
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(load_candles, s, days, force): s for s in symbols}
        for f in as_completed(futs):
            s = futs[f]
            try:
                df = f.result()
                if df is not None and not df.empty:
                    out[s] = df
            except Exception as e:
                print(f"    [{s}] error: {e}", flush=True)

    expected = days * 1440
    missing = [s for s in symbols if s not in out]
    if missing:
        print(f"  ⚠️  No descargados: {missing}", flush=True)

    if len(out) < 3:
        print(f"  ❌ Solo {len(out)} activos — mínimo 3 requerido", flush=True)
        return None

    syms = sorted(out.keys())
    common = None
    for s in syms:
        t = set(out[s]["timestamp"].astype("int64").tolist())
        common = t if common is None else (common & t)
    common = sorted(common)
    if len(common) < WARMUP_BARS + 100:
        print(f"  ❌ Intersección: {len(common)} velas — insuficiente", flush=True)
        return None

    c_arr = np.asarray(common, dtype=np.int64)
    for s in syms:
        mask = np.isin(out[s]["timestamp"].astype("int64").values, c_arr)
        out[s] = out[s][mask].reset_index(drop=True)

    print(f"  ✅ Panel: {len(syms)} activos × {len(common)} velas "
          f"(intersección)", flush=True)
    return out

# ══════════════════════════════════════════════════════════════════════════
# INDICADORES
# ══════════════════════════════════════════════════════════════════════════
def rma(s, p):
    a = np.asarray(s, dtype=float)
    o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0:
        return pd.Series(o)
    o[p - 1] = np.nanmean(a[:p])
    al = 1.0 / p
    for i in range(p, len(a)):
        o[i] = al * a[i] + (1 - al) * o[i - 1]
    return pd.Series(o)

def atr(df, p=14):
    n = len(df)
    if n < 2:
        return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values
    l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    return rma(tr, p).values.astype(np.float32)

def rsi(close, p=14):
    n = len(close)
    if n < 2:
        return pd.Series(np.full(n, 50.0))
    d = close.astype(float).diff().values
    g = np.where(d > 0, d, 0.0)
    ls = np.where(d < 0, -d, 0.0)
    ag = rma(g, p).values
    al = rma(ls, p).values
    rs = ag / np.where(al > 0, al, np.nan)
    out = 100 - 100 / (1 + rs)
    out[~np.isfinite(out)] = 100.0
    return pd.Series(out)

def macd_hist(close, f=12, sl=26, sig=9):
    s = close.astype(float)
    m = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def adx(df, p=14):
    n = len(df)
    if n < 2:
        return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values
    l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    a = rma(tr, p).values
    pdi = 100 * rma(pdm, p).values / np.where(a > 0, a, np.nan)
    mdi = 100 * rma(mdm, p).values / np.where(a > 0, a, np.nan)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) > 0, pdi + mdi, np.nan)
    return rma(dx, p).values.astype(np.float32)

def resample_ohlc(df_1m, minutes):
    if minutes <= 1:
        return df_1m.copy()
    d = df_1m.set_index("timestamp").copy()
    return d.resample(f"{minutes}min", closed="left", label="left").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna().reset_index()

def compute_mtf_trend(df_1m, tf_minutes, span=20, slope_lookback=3):
    n = len(df_1m)
    try:
        df_tf = resample_ohlc(df_1m, tf_minutes)
        if len(df_tf) < span + slope_lookback + 2:
            return np.zeros(n, dtype=np.int8)
        e = df_tf["close"].ewm(span=span, adjust=False).mean()
        slope = e.diff(slope_lookback) / df_tf["close"].replace(0, np.nan)
        ts_1m = df_1m["timestamp"].values
        ts_tf = df_tf["timestamp"].values
        sig_tf = np.where(slope.values > 0.0001, 1,
                          np.where(slope.values < -0.0001, -1, 0)).astype(np.int8)
        idx = np.clip(np.searchsorted(ts_tf, ts_1m, side="right") - 1,
                      0, len(sig_tf) - 1)
        return sig_tf[idx]
    except Exception:
        return np.zeros(n, dtype=np.int8)

# ══════════════════════════════════════════════════════════════════════════
# FEATURES
# ══════════════════════════════════════════════════════════════════════════
def compute_features(df):
    n = len(df)
    if n < 60:
        z = np.full(n, 50.0, dtype=np.float32)
        return ({k: z.copy() for k in
                 ["momentum", "trend", "volume", "weakness", "structure"]},
                {"volatility": z.copy(), "liquidity": z.copy()},
                {"atr": np.zeros(n, dtype=np.float32)})

    d = df.copy().reset_index(drop=True)
    a = pd.Series(atr(d, 14))
    e9 = d["close"].ewm(span=9, adjust=False).mean()
    e21 = d["close"].ewm(span=21, adjust=False).mean()
    e50 = d["close"].ewm(span=50, adjust=False).mean()
    r = rsi(d["close"], 14)
    mh = macd_hist(d["close"])
    roc5 = d["close"].pct_change(5)
    roc15 = d["close"].pct_change(15)
    roc30 = d["close"].pct_change(30)
    rh = d["high"].rolling(50).max()
    rl = d["low"].rolling(50).min()
    dh = (d["close"] - rh) / rh.replace(0, np.nan)
    lh = ((d["high"] < d["high"].shift(5)) &
          (d["high"].shift(5) < d["high"].shift(10))).astype(float)
    ll = ((d["low"] < d["low"].shift(5)) &
          (d["low"].shift(5) < d["low"].shift(10))).astype(float)
    vm = d["volume"].rolling(20).mean()
    rv = d["volume"] / vm.replace(0, np.nan)
    db = (d["close"] < d["open"]).astype(float)
    ub = (d["close"] > d["open"]).astype(float)
    ns = ((rv * db) - (rv * ub)).rolling(20).mean()
    ac = (d["close"] - d["close"].shift(20)).abs()
    sa = d["close"].diff().abs().rolling(20).sum()
    ker = (ac / sa.replace(0, np.nan)) * np.sign(-(d["close"] - d["close"].shift(20)))
    typ = (d["high"] + d["low"] + d["close"]) / 3
    vwap = ((typ * d["volume"]).rolling(20).sum() /
            d["volume"].rolling(20).sum().replace(0, np.nan))
    sb = (d["close"] < rl.shift(1)).astype(float)
    bv = (d["close"] < vwap).astype(float)
    bem = (d["close"] < e21).astype(float)
    sr = (sb + bv + bem) / 3.0
    ap = a.rolling(500, min_periods=100).rank(pct=True)
    vr = (ap - 0.5) * 2.0
    dv = (d["close"] * d["volume"]).rolling(20).mean()
    dvn = dv / dv.rolling(500, min_periods=100).median().replace(0, np.nan)
    ill = (1 - dvn.clip(0, 2) / 2).fillna(0.5)

    a_safe = a.replace(0, np.nan)
    mom = (-roc5 * 30 - roc15 * 15 - roc30 * 5
           - (mh / a_safe) * 20 + (50 - r) / 50 * 0.5)
    tr_ = (-(e9 - e21) / a_safe
           - (d["close"] - e50) / a_safe * 0.5 + ker * 2)
    wk = dh * 20 + lh + ll

    sc = {"momentum": _to_score(mom).values.astype(np.float32),
          "trend":    _to_score(tr_).values.astype(np.float32),
          "volume":   _to_score(ns.fillna(0)).values.astype(np.float32),
          "weakness": _to_score(wk).values.astype(np.float32),
          "structure": _to_score(sr).values.astype(np.float32)}
    gt = {"volatility": (50 + 50 * _safe_tanh(vr * 2)).fillna(50.0).values.astype(np.float32),
          "liquidity":  (50 + 50 * _safe_tanh((ill - 0.5) * 4)).fillna(50.0).values.astype(np.float32)}
    return sc, gt, {"atr": a.values.astype(np.float32)}

def compute_regimes(df):
    n = len(df)
    z = np.zeros(n, dtype=np.int8)
    if n < 2:
        return {rk: z.copy() for rk in REGIMES}
    d = df.copy()
    a = atr(d, 14)
    ax = adx(d, 14)
    apct = pd.Series(a).rolling(500, min_periods=100).rank(pct=True)
    avel = pd.Series(a) / pd.Series(a).rolling(50, min_periods=20).mean() - 1
    return {
        "trend":       (ax > 25).astype(np.int8),
        "range":       (ax < 20).astype(np.int8),
        "vol_high":    (apct > 0.67).fillna(False).astype(np.int8).values,
        "vol_low":     (apct < 0.33).fillna(False).astype(np.int8).values,
        "expansion":   (avel > 0.15).fillna(False).astype(np.int8).values,
        "compression": (avel < -0.15).fillna(False).astype(np.int8).values,
    }

# ══════════════════════════════════════════════════════════════════════════
# STORE + PREPARE
# ══════════════════════════════════════════════════════════════════════════
def build_store(data):
    store = {}
    for s in data:
        sc, gt, raw = compute_features(data[s])
        reg = compute_regimes(data[s])
        store[s] = {
            "sc": sc, "gt": gt, "raw": raw, "reg": reg,
            "close": data[s]["close"].values.astype(np.float32),
            "high":  data[s]["high"].values.astype(np.float32),
            "low":   data[s]["low"].values.astype(np.float32),
            "open":  data[s]["open"].values.astype(np.float32),
            "ts":    (data[s]["timestamp"].astype("int64") // 1_000_000).values,
            "adx":   np.asarray(adx(data[s], 14), dtype=np.float32),
            "mtf_5":  compute_mtf_trend(data[s], 5),
            "mtf_15": compute_mtf_trend(data[s], 15),
            "mtf_60": compute_mtf_trend(data[s], 60),
        }
    return store

def prepare_from_store(store, syms):
    syms = sorted(syms)
    arr = {
        "syms": syms,
        "sc_comps": {s: store[s]["sc"] for s in syms},
        "gt_comps": {s: store[s]["gt"] for s in syms},
        "close": np.stack([store[s]["close"] for s in syms]),
        "high":  np.stack([store[s]["high"] for s in syms]),
        "low":   np.stack([store[s]["low"] for s in syms]),
        "open":  np.stack([store[s]["open"] for s in syms]),
        "atr":   np.stack([store[s]["raw"]["atr"] for s in syms]).astype(np.float32),
        "ts":    store[syms[0]]["ts"],
        "n_bars": store[syms[0]]["close"].shape[0],
        "warmup": WARMUP_BARS,
        "gates": {k: np.stack([store[s]["gt"][k] for s in syms])
                  for k in ["volatility", "liquidity"]},
        "regimes": {rk: np.stack([store[s]["reg"][rk] for s in syms])
                    for rk in REGIMES},
        "adx": np.stack([store[s]["adx"] for s in syms]),
        "mtf_5":  np.stack([store[s]["mtf_5"]  for s in syms]),
        "mtf_15": np.stack([store[s]["mtf_15"] for s in syms]),
        "mtf_60": np.stack([store[s]["mtf_60"] for s in syms]),
        "cost_bps": total_cost_bps(),
        "intra_bar": "conservative",
    }
    return arr

def auto_split(n_bars):
    usable = n_bars - WARMUP_BARS - 60
    if usable < 500:
        return None
    return {"warmup": WARMUP_BARS,
            "train_end": WARMUP_BARS + int(usable * 0.60),
            "val_end":   WARMUP_BARS + int(usable * 0.80),
            "test_end":  n_bars - 60}

# ══════════════════════════════════════════════════════════════════════════
# SCORE GLOBAL (cross-asset)
# ══════════════════════════════════════════════════════════════════════════
def build_own(sc_comps, weights):
    syms = sorted(sc_comps.keys())
    bars = len(sc_comps[syms[0]]["momentum"])
    own = np.zeros((len(syms), bars), dtype=np.float32)
    for k, w in weights.items():
        if k not in sc_comps[syms[0]]:
            continue
        own += w * np.stack([sc_comps[s][k] for s in syms])
    return syms, own

def compute_pairwise(close, own, w60=60, w15=15):
    n, bars = close.shape
    r60 = np.zeros_like(close, dtype=np.float32)
    r15 = np.zeros_like(close, dtype=np.float32)
    if bars > w60:
        r60[:, w60:] = close[:, w60:] / np.where(close[:, :-w60] > 0,
                                                  close[:, :-w60], 1.0) - 1
    if bars > w15:
        r15[:, w15:] = close[:, w15:] / np.where(close[:, :-w15] > 0,
                                                  close[:, :-w15], 1.0) - 1
    s1 = -(r60[:, None, :] - r60[None, :, :])
    s2 = -(r15[:, None, :] - r15[None, :, :])
    s3 = (own[:, None, :] - own[None, :, :]) / 100.0
    pw = (100 * _safe_tanh((0.4 * s1 + 0.3 * s2 + 0.3 * s3) * 5)).astype(np.float32)
    idx = np.arange(n)
    pw[idx, idx, :] = 0.0
    mask = ~np.eye(n, dtype=bool)
    cross = np.zeros((n, bars), dtype=np.float32)
    for a in range(n):
        cross[a] = pw[a, mask[a]].mean(axis=0)
    return pw, ((cross + 100) / 2).astype(np.float32)

def compute_global(own, cross, wo, wc, k):
    n, bars = own.shape
    base = wo * own + wc * cross
    sb = np.sort(base, axis=0)
    t1 = sb[-1]
    t2 = sb[-2] if n >= 2 else t1
    ti = np.argmax(base, axis=0)
    mo = np.tile(t1[None, :], (n, 1))
    mo[ti, np.arange(bars)] = t2
    sep = 50 + 50 * _safe_tanh((base - mo) * k)
    return (0.4 * own + 0.4 * cross + 0.2 * sep).astype(np.float32)

def _glob_for(arr, cfg):
    _, own = build_own(arr["sc_comps"], cfg["score_weights"])
    _, cross = compute_pairwise(arr["close"], own)
    gw = cfg["global_weights"]
    return compute_global(own, cross, gw["own"], gw["cross"], cfg["k_sep"])

# ══════════════════════════════════════════════════════════════════════════
# SIMULATE SINGLE-ASSET
# ══════════════════════════════════════════════════════════════════════════
def simulate_asset(glob_row, arr_asset, cfg, bar_start, bar_end):
    th = cfg["threshold"]
    mm = cfg["margin_min"]
    et = cfg["entry_type"]
    dir_ = cfg.get("direction", "short")
    sl_m = cfg["sl_atr"]
    tp_m = cfg["tp_atr"]
    be_m = cfg["be_atr"]
    trail = cfg.get("trail", "none")
    hz = cfg["horizon"]
    cost = cfg["cost_bps"] / 10000.0
    gate_vol_min = cfg["gate_vol_min"]
    gate_liq_min = cfg["gate_liq_min"]

    close = arr_asset["close"]
    high = arr_asset["high"]
    low = arr_asset["low"]
    atr_ = arr_asset["atr"]
    ts = arr_asset["ts"]
    sym = arr_asset["sym"]
    gv = arr_asset["gates"]["volatility"]
    gl = arr_asset["gates"]["liquidity"]
    reg = arr_asset["regimes"]

    G = (100.0 - glob_row) if dir_ == "long" else glob_row
    trades, signals_log = [], []
    pos, sid = None, 0

    for i in range(bar_start, bar_end):
        if pos is not None and i < pos["T2"]:
            continue

        # ── Gestión de posición abierta ──
        if pos is not None:
            e = pos["entry"]
            ea = pos["atr"]
            hi = high[i]
            lo = low[i]
            fav = (e - lo) / e if dir_ == "short" else (hi - e) / e
            adv = (hi - e) / e if dir_ == "short" else (e - lo) / e
            pos["mfe"] = max(pos["mfe"], fav)
            pos["mae"] = max(pos["mae"], adv)
            if be_m > 0 and pos["be"] is None:
                if dir_ == "short" and (e - lo) >= be_m * ea:
                    pos["be"] = e
                    pos["be_bar"] = i
                elif dir_ == "long" and (hi - e) >= be_m * ea:
                    pos["be"] = e
                    pos["be_bar"] = i
            cs = pos["sl"]
            if pos["be"] is not None:
                cs = min(cs, pos["be"]) if dir_ == "short" else max(cs, pos["be"])
            if trail != "none" and (trail == "immediate" or pos["be"] is not None):
                if dir_ == "short":
                    nt = lo + sl_m * ea
                    pos["trail"] = nt if pos["trail"] is None else min(pos["trail"], nt)
                else:
                    nt = hi - sl_m * ea
                    pos["trail"] = nt if pos["trail"] is None else max(pos["trail"], nt)
                if pos["trail_bar"] is None:
                    pos["trail_bar"] = i
            if pos["trail"] is not None:
                cs = min(cs, pos["trail"]) if dir_ == "short" else max(cs, pos["trail"])

            ep, rn = None, None
            if dir_ == "short":
                if hi >= cs:
                    ep = cs
                    rn = ("TRAIL" if pos["trail"] is not None
                          else ("BE" if pos["be"] and abs(cs - e) < 1e-12 else "SL"))
                elif lo <= pos["tp"]:
                    ep = pos["tp"]
                    rn = "TP"
            else:
                if lo <= cs:
                    ep = cs
                    rn = ("TRAIL" if pos["trail"] is not None
                          else ("BE" if pos["be"] and abs(cs - e) < 1e-12 else "SL"))
                elif hi >= pos["tp"]:
                    ep = pos["tp"]
                    rn = "TP"
            if ep is None and (i - pos["T2"]) >= hz:
                ep = close[i]
                rn = "TIME"

            if ep is not None:
                gr = (e - ep) / e if dir_ == "short" else (ep - e) / e
                net = gr - cost
                cls = "WIN" if net > cost * 0.5 else ("BE" if abs(gr) <= cost else "LOSS")
                trades.append({
                    "sym": sym, "dir": dir_,
                    "T0": int(ts[pos["T0"]]), "T2": int(ts[pos["T2"]]),
                    "exit": int(ts[i]),
                    "T0_bar": pos["T0"], "T2_bar": pos["T2"], "exit_bar": i,
                    "bars": i - pos["T2"],
                    "entry": float(e), "exit_px": float(ep),
                    "sl": float(pos["sl"]), "tp": float(pos["tp"]),
                    "gross": float(gr), "net": float(net),
                    "cls": cls, "reason": rn,
                    "score": pos["score"], "margin": pos["margin"],
                    "regime": pos["regime"],
                    "mfe": pos["mfe"], "mae": pos["mae"],
                    "be_bar": pos["be_bar"], "trail_bar": pos["trail_bar"],
                    "capture_pct": (max(0.0, gr) / pos["mfe"] * 100.0)
                                   if pos["mfe"] > 0 else 0.0,
                    "efficiency_pct": (gr / pos["mfe"] * 100.0)
                                      if pos["mfe"] > 0 else 0.0,
                    "signal_id": pos["signal_id"],
                })
                pos = None
            continue

        # ── Nueva entrada ──
        sc_val = float(G[i])
        if not np.isfinite(sc_val) or sc_val < th:
            continue
        if gv[i] < gate_vol_min:
            signals_log.append({"id": sid, "T0_bar": i, "outcome": "gate_vol",
                                "score": sc_val})
            sid += 1
            continue
        if gl[i] < gate_liq_min:
            signals_log.append({"id": sid, "T0_bar": i, "outcome": "gate_liq",
                                "score": sc_val})
            sid += 1
            continue

        ea = atr_[i]
        if not (np.isfinite(ea) and ea > 0 and np.isfinite(close[i])):
            signals_log.append({"id": sid, "T0_bar": i, "outcome": "invalid_atr"})
            sid += 1
            continue

        if et == "immediate":
            e = float(close[i])
            T2 = i
        elif et == "confirm":
            if i + 1 >= bar_end:
                continue
            if float(G[i + 1]) < th:
                signals_log.append({"id": sid, "T0_bar": i,
                                    "outcome": "lost_confirm"})
                sid += 1
                continue
            e = float(close[i + 1])
            T2 = i + 1
        else:  # breakout
            if dir_ == "short":
                if close[i] >= low[max(0, i - 5):i + 1].min():
                    continue
            else:
                if close[i] <= high[max(0, i - 5):i + 1].max():
                    continue
            e = float(close[i])
            T2 = i

        if dir_ == "short":
            sl_p = e + sl_m * ea
            tp_p = e - tp_m * ea
        else:
            sl_p = e - sl_m * ea
            tp_p = e + tp_m * ea

        rmask = {rk: int(reg[rk][T2]) for rk in REGIMES}
        pos = {"T0": i, "T2": T2, "entry": float(e), "atr": float(ea),
               "sl": sl_p, "tp": tp_p, "be": None, "trail": None,
               "mfe": 0.0, "mae": 0.0, "be_bar": None, "trail_bar": None,
               "score": sc_val, "margin": 0.0, "regime": rmask, "signal_id": sid}
        signals_log.append({"id": sid, "T0_bar": i, "T2_bar": T2,
                            "outcome": "entered", "score": sc_val})
        sid += 1

    return trades, signals_log

def _extract_asset(arr, i):
    return {
        "sym": arr["syms"][i],
        "close": arr["close"][i], "high": arr["high"][i],
        "low":   arr["low"][i],   "open": arr["open"][i],
        "atr":   arr["atr"][i],   "ts": arr["ts"],
        "gates": {k: v[i] for k, v in arr["gates"].items()},
        "regimes": {k: v[i] for k, v in arr["regimes"].items()},
        "adx": arr["adx"][i] if "adx" in arr else np.full_like(arr["close"][i], np.nan),
    }

# ══════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════
def metrics(trades):
    empty = {"N": 0, "WR_all": 0.0, "PF": 0.0, "Exp_bps": 0.0, "DD": 0.0,
             "Stab": 0.0, "Bars": 0.0, "MFE_bps": 0.0, "MAE_bps": 0.0,
             "Capture_pct": 0.0, "Efficiency_pct": 0.0,
             "Sharpe": 0.0, "Sortino": 0.0, "Calmar": 0.0}
    if not trades:
        return empty
    pnl = np.array([t["net"] for t in trades])
    cls = np.array([t["cls"] for t in trades])
    wins = cls == "WIN"
    n = len(pnl)
    gp = float(pnl[pnl > 0].sum())
    gl = float(-pnl[pnl < 0].sum())
    pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
    eq = (1 + pnl).cumprod()
    peak = np.maximum.accumulate(eq)
    dd = float((eq / peak - 1).min()) * 100 if len(eq) else 0.0
    rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])
    sharpe = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365))
    downside = rets[rets < 0]
    sortino = (float(np.mean(rets) / (np.std(downside) + 1e-9) * np.sqrt(365))
               if len(downside) > 1 else 0.0)
    calmar = float((eq[-1] - 1) / abs(dd / 100) + 1e-9) if dd != 0 else 0.0
    df = pd.DataFrame(trades)
    df["day"] = pd.to_datetime(df["T2"], unit="ms").dt.floor("D")
    de = df.groupby("day")["net"].mean()
    stab = float((de > 0).mean()) if len(de) else 0.0
    return {
        "N": n,
        "WR_all": round(100.0 * wins.sum() / n, 1),
        "PF": round(pf, 4) if np.isfinite(pf) else "inf",
        "Exp_bps": round(float(100 * pnl.mean()), 3),
        "DD": round(dd, 2),
        "Stab": round(stab, 3),
        "Bars": round(float(np.mean([t["bars"] for t in trades])), 1),
        "MFE_bps": round(float(np.mean([t["mfe"] for t in trades]) * 10000), 1),
        "MAE_bps": round(float(np.mean([t["mae"] for t in trades]) * 10000), 1),
        "Capture_pct": round(float(np.mean([t["capture_pct"] for t in trades])), 1),
        "Efficiency_pct": round(float(np.mean([t["efficiency_pct"] for t in trades])), 1),
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
        "Calmar": round(calmar, 2),
    }

# ══════════════════════════════════════════════════════════════════════════
# PER-ASSET OPTIMIZATION
# ══════════════════════════════════════════════════════════════════════════
def _sample_pa_cfg(rng, base):
    c = dict(base)
    for k, vals in PER_ASSET_SPACE.items():
        c[k] = vals[rng.integers(0, len(vals))]
    return c

def _eval_pa(glob_row, arr_asset, cfg, splits):
    try:
        tr, _ = simulate_asset(glob_row, arr_asset, cfg,
                                splits["warmup"], splits["train_end"])
        va, _ = simulate_asset(glob_row, arr_asset, cfg,
                                splits["train_end"], splits["val_end"])
        m_tr, m_va = metrics(tr), metrics(va)
        if m_tr["N"] < MIN_N_TRAIN or m_va["N"] < MIN_N_VAL:
            return {"score": -1e9, "m_train": m_tr, "m_valid": m_va}
        exp_t = float(np.tanh(m_va["Exp_bps"] / 5.0))
        pf_v = 5.0 if m_va["PF"] == "inf" else m_va["PF"]
        pf_t = float(np.clip((pf_v - 1.0) * 2, -1, 1))
        dd_t = -min(1.0, abs(m_va["DD"]) / 50.0)
        overfit = max(0.0, (m_tr["Exp_bps"] - m_va["Exp_bps"]) /
                      max(abs(m_tr["Exp_bps"]), 0.1))
        score = (OBJ_W["expectancy"] * exp_t + OBJ_W["pf"] * pf_t
                 + OBJ_W["stability"] * m_va["Stab"]
                 + OBJ_W["dd_penalty"] * dd_t
                 - OBJ_W["overfit"] * min(1.0, overfit))
        return {"score": float(score), "m_train": m_tr, "m_valid": m_va}
    except Exception:
        return {"score": -1e9, "m_train": metrics([]), "m_valid": metrics([])}

def optimize_per_asset(glob_2d, arr, splits, base_cfg, rng):
    syms = arr["syms"]
    results = {}
    n_warmup = 15 if QUICK else 25
    n_local = 8 if QUICK else 12

    for i, sym in enumerate(syms):
        log(f"[PA {i + 1}/{len(syms)}] {sym}...")
        arr_a = _extract_asset(arr, i)
        glob_row = glob_2d[i]

        best_cfg = dict(base_cfg)
        best = _eval_pa(glob_row, arr_a, best_cfg, splits)
        best_score = best["score"]

        for _ in range(n_warmup):
            c = _sample_pa_cfg(rng, base_cfg)
            r = _eval_pa(glob_row, arr_a, c, splits)
            if r["score"] > best_score:
                best, best_cfg, best_score = r, c, r["score"]

        for param, values in PER_ASSET_SPACE.items():
            if param not in best_cfg:
                continue
            for v in values:
                if v == best_cfg[param]:
                    continue
                c = dict(best_cfg)
                c[param] = v
                r = _eval_pa(glob_row, arr_a, c, splits)
                if r["score"] > best_score:
                    best, best_cfg, best_score = r, c, r["score"]

        for _ in range(n_local):
            c = dict(best_cfg)
            k = rng.choice(list(PER_ASSET_SPACE.keys()))
            vals = PER_ASSET_SPACE[k]
            idx = vals.index(best_cfg[k]) if best_cfg[k] in vals else 0
            idx = int(np.clip(idx + rng.integers(-1, 2), 0, len(vals) - 1))
            c[k] = vals[idx]
            r = _eval_pa(glob_row, arr_a, c, splits)
            if r["score"] > best_score:
                best, best_cfg, best_score = r, c, r["score"]

        oos_trades, oos_log = simulate_asset(
            glob_row, arr_a, best_cfg, splits["val_end"], splits["test_end"])
        m_oos = metrics(oos_trades)

        results[sym] = {
            "cfg": best_cfg, "m_train": best["m_train"],
            "m_valid": best["m_valid"], "m_oos": m_oos,
            "oos_trades": oos_trades, "oos_signals_log": oos_log,
            "score": round(best_score, 4),
        }
        log(f"  → score={best_score:.4f} thr={best_cfg['threshold']} "
            f"sl={best_cfg['sl_atr']} tp={best_cfg['tp_atr']} "
            f"dir={best_cfg['direction']} N_oos={m_oos['N']} "
            f"Exp={m_oos['Exp_bps']:+.2f}bps")
    return results

# ══════════════════════════════════════════════════════════════════════════
# TABLA MÉTRICAS (todos los activos)
# ══════════════════════════════════════════════════════════════════════════
def build_metrics_table(per_asset_results, all_syms):
    rows = []
    for sym in all_syms:
        r = per_asset_results.get(sym, {})
        m = r.get("m_oos", {})
        cfg = r.get("cfg", {})
        rows.append({
            "asset": sym,
            "N": m.get("N", 0),
            "WR_pct": m.get("WR_all", 0.0),
            "PF": m.get("PF", 0.0),
            "Exp_bps": m.get("Exp_bps", 0.0),
            "DD_pct": m.get("DD", 0.0),
            "Sharpe": m.get("Sharpe", 0.0),
            "Sortino": m.get("Sortino", 0.0),
            "MFE_bps": m.get("MFE_bps", 0.0),
            "MAE_bps": m.get("MAE_bps", 0.0),
            "Capture_pct": m.get("Capture_pct", 0.0),
            "Stability": m.get("Stab", 0.0),
            "thr": cfg.get("threshold"),
            "sl_atr": cfg.get("sl_atr"),
            "tp_atr": cfg.get("tp_atr"),
            "be_atr": cfg.get("be_atr"),
            "trail": cfg.get("trail"),
            "dir": cfg.get("direction"),
            "entry": cfg.get("entry_type"),
            "score_opt": r.get("score"),
        })
    rows.sort(key=lambda x: x["Exp_bps"], reverse=True)
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return rows

# ══════════════════════════════════════════════════════════════════════════
# FUNNEL AUDIT
# ══════════════════════════════════════════════════════════════════════════
def funnel_audit(signals_log):
    if not signals_log:
        return {"total": 0, "outcomes": {}, "conv_rate": 0.0}
    outcomes = {}
    for s in signals_log:
        o = s.get("outcome", "unknown")
        outcomes[o] = outcomes.get(o, 0) + 1
    entered = outcomes.get("entered", 0)
    total = len(signals_log)
    return {"total": total, "outcomes": outcomes,
            "conv_rate": round(entered / total, 3) if total else 0.0}

def funnel_audit_per_asset(per_asset_results, all_syms):
    out = []
    for sym in all_syms:
        r = per_asset_results.get(sym, {})
        fa = funnel_audit(r.get("oos_signals_log", []))
        out.append({
            "asset": sym,
            "total_signals": fa["total"],
            "entered": fa["outcomes"].get("entered", 0),
            "conversion_rate": fa["conv_rate"],
            "gate_vol": fa["outcomes"].get("gate_vol", 0),
            "gate_liq": fa["outcomes"].get("gate_liq", 0),
            "lost_confirm": fa["outcomes"].get("lost_confirm", 0),
            "invalid_atr": fa["outcomes"].get("invalid_atr", 0),
        })
    return out

# ══════════════════════════════════════════════════════════════════════════
# DIAGNÓSTICO N=0
# ══════════════════════════════════════════════════════════════════════════
def diagnose_no_trades(per_asset_results, arr, all_syms, base_cfg):
    out = []
    glob = _glob_for(arr, base_cfg)
    for i, sym in enumerate(all_syms):
        r = per_asset_results.get(sym, {})
        n_trades = r.get("m_oos", {}).get("N", 0)
        if n_trades > 0:
            out.append({"asset": sym, "status": "ok", "N": n_trades})
            continue
        cfg = r.get("cfg", {})
        th = cfg.get("threshold", 60)
        scores_slice = glob[i][arr["warmup"]:arr["n_bars"] - 60]
        frac_above = float(np.mean(scores_slice >= th)) if len(scores_slice) else 0.0
        max_score = float(np.max(scores_slice)) if len(scores_slice) else 0.0
        gv = arr["gates"]["volatility"][i][arr["warmup"]:arr["n_bars"] - 60]
        gl = arr["gates"]["liquidity"][i][arr["warmup"]:arr["n_bars"] - 60]
        pct_gv = float(np.mean(gv >= cfg.get("gate_vol_min", 0.5)))
        pct_gl = float(np.mean(gl >= cfg.get("gate_liq_min", 0.3)))
        out.append({
            "asset": sym, "status": "no_trades", "N": 0,
            "threshold": th,
            "max_score": round(max_score, 2),
            "frac_above_threshold": round(frac_above, 4),
            "pct_gate_vol_pass": round(pct_gv, 3),
            "pct_gate_liq_pass": round(pct_gl, 3),
            "reason": (
                "threshold_too_high" if frac_above < 0.001
                else "gate_vol_blocks" if pct_gv < 0.3
                else "gate_liq_blocks" if pct_gl < 0.3
                else "signal_edge_case"
            ),
        })
    return out

# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int,
                    default=int(os.environ.get("AQRE_DAYS", "7")))
    ap.add_argument("--symbols", type=str, default=None)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()

def main():
    args = _parse_args()
    days = args.days
    symbols = ([s.strip().upper() for s in args.symbols.split(",") if s.strip()]
               if args.symbols else SYMBOLS)

    head(f"BACKTESTER v10 — Multi-Exchange Fallback · {days} días")
    print(f"  days={days}  symbols={len(symbols)}  quick={QUICK}\n")

    # ── [1/7] Descarga ──
    log(f"[1/7] Descargando {len(symbols)} símbolos × {days} días...")
    data = load_panel(symbols, days, force=args.force)
    if data is None:
        print("  ❌ FALLO: datos insuficientes")
        sys.exit(1)

    n_bars = next(iter(data.values())).shape[0]
    expected = days * 1440
    coverage = n_bars / expected
    print(f"  → {len(data)} activos × {n_bars} velas "
          f"({coverage:.1%} de {expected} esperadas)\n")

    if coverage < 0.5:
        print(f"  ❌ Cobertura {coverage:.1%} < 50% — abortando")
        sys.exit(1)

    # ── [2/7] Features ──
    log("[2/7] Features + regímenes + MTF...")
    store = build_store(data)

    # ── [3/7] Split ──
    log("[3/7] Split 60/20/20...")
    splits = auto_split(n_bars)
    if splits is None:
        print(f"  ❌ Datos insuficientes para split: {n_bars} velas")
        sys.exit(1)
    print(f"  IS=[{splits['warmup']},{splits['train_end']}) "
          f"VAL=[{splits['train_end']},{splits['val_end']}) "
          f"OOS=[{splits['val_end']},{splits['test_end']})")
    print(f"  → Test OOS: {splits['test_end'] - splits['val_end']} barras\n")

    # ── [4/7] Config global base ──
    log("[4/7] Config global base (score_weights, k_sep, gates)...")
    rng = np.random.default_rng(SEED)
    base_cfg = {
        "threshold": 60.0, "margin_min": 5.0, "horizon": 30,
        "k_sep": 0.09, "gate_vol_min": 0.5, "gate_liq_min": 0.3,
        "entry_type": "immediate", "direction": "short",
        "sl_atr": 1.5, "tp_atr": 2.5, "be_atr": 1.0, "trail": "none",
        "score_weights": {"momentum": 0.2, "trend": 0.2, "volume": 0.2,
                          "weakness": 0.2, "structure": 0.2},
        "global_weights": {"own": 0.4, "cross": 0.4, "sep": 0.2},
        "cost_bps": total_cost_bps(),
    }
    arr = prepare_from_store(store, list(data.keys()))
    glob = _glob_for(arr, base_cfg)
    print(f"  → glob shape: {glob.shape}\n")

    # ── [5/7] Per-asset optimization ──
    log("[5/7] PER-ASSET OPTIMIZATION...")
    per_asset_results = optimize_per_asset(glob, arr, splits, base_cfg, rng)

    # ── [6/7] Métricas + funnel + diagnóstico ──
    log("[6/7] Métricas + funnel + diagnóstico...")
    table = build_metrics_table(per_asset_results, arr["syms"])
    funnel = funnel_audit_per_asset(per_asset_results, arr["syms"])
    diag = diagnose_no_trades(per_asset_results, arr, arr["syms"], base_cfg)

    # ── Print tabla completa ──
    print("\n" + "=" * 130)
    print("TABLA DE MÉTRICAS COMPLETAS — TODOS LOS ACTIVOS (OOS)")
    print("=" * 130)
    print(f"  {'#':>2}  {'ASSET':7s} {'N':>4} {'WR%':>6} {'PF':>8} "
          f"{'Exp_bps':>9} {'DD%':>7} {'Sharpe':>7} {'MFE':>7} {'MAE':>7} "
          f"{'Capt%':>7} {'Stab':>6} {'Thr':>4} {'SL':>4} {'TP':>4} "
          f"{'BE':>4} {'Trail':>10s} {'Dir':>6s} {'Entry':>10s}")
    print("  " + "-" * 128)
    for r in table:
        pf_s = "inf" if r["PF"] == "inf" else f"{r['PF']:.2f}"
        print(f"  {r['rank']:>2}  {r['asset']:7s} {r['N']:>4} "
              f"{r['WR_pct']:>6.1f} {pf_s:>8} {r['Exp_bps']:>+9.2f} "
              f"{r['DD_pct']:>7.2f} {r['Sharpe']:>7.2f} {r['MFE_bps']:>7.1f} "
              f"{r['MAE_bps']:>7.1f} {r['Capture_pct']:>7.1f} "
              f"{r['Stability']:>6.3f} {str(r['thr']):>4} "
              f"{str(r['sl_atr']):>4} {str(r['tp_atr']):>4} "
              f"{str(r['be_atr']):>4} {str(r['trail']):>10s} "
              f"{str(r['dir']):>6s} {str(r['entry']):>10s}")

    # ── Funnel audit ──
    print("\n" + "=" * 100)
    print("FUNNEL AUDIT — signal → trade por activo")
    print("=" * 100)
    print(f"  {'ASSET':7s} {'SIGNALS':>8} {'ENTERED':>8} {'CONV%':>7} "
          f"{'G_VOL':>6} {'G_LIQ':>6} {'LOST_CONF':>10} {'INV_ATR':>8}")
    print("  " + "-" * 78)
    for f in funnel:
        print(f"  {f['asset']:7s} {f['total_signals']:>8} {f['entered']:>8} "
              f"{f['conversion_rate']*100:>6.1f}% {f['gate_vol']:>6} "
              f"{f['gate_liq']:>6} {f['lost_confirm']:>10} "
              f"{f['invalid_atr']:>8}")

    # ── Diagnóstico ──
    print("\n" + "=" * 100)
    print("DIAGNÓSTICO — por qué no hay trades")
    print("=" * 100)
    for d in diag:
        if d["status"] == "ok":
            print(f"  ✅ {d['asset']:7s}  N={d['N']}")
        else:
            print(f"  ⚠️  {d['asset']:7s}  N=0  reason={d['reason']} "
                  f"(thr={d['threshold']} max={d['max_score']} "
                  f"frac_above={d['frac_above_threshold']:.3%} "
                  f"gate_vol_pass={d['pct_gate_vol_pass']:.1%})")

    # ── [7/7] Export ──
    log("[7/7] Export + audit...")
    config_out = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "days": days,
        "base_cfg": base_cfg,
        "per_asset": {sym: {
            "threshold": r["cfg"]["threshold"],
            "margin_min": r["cfg"]["margin_min"],
            "horizon": r["cfg"]["horizon"],
            "sl_atr": r["cfg"]["sl_atr"],
            "tp_atr": r["cfg"]["tp_atr"],
            "be_atr": r["cfg"]["be_atr"],
            "entry_type": r["cfg"]["entry_type"],
            "direction": r["cfg"]["direction"],
            "trail": r["cfg"]["trail"],
            "gate_vol_min": r["cfg"]["gate_vol_min"],
            "gate_liq_min": r["cfg"]["gate_liq_min"],
            "risk_per_trade_pct": 1.0,
        } for sym, r in per_asset_results.items()},
    }

    # CSV individuales (para debug/lectura)
    with open(os.path.join(OUT_DIR, "per_asset_config.json"), "w") as f:
        json.dump(config_out, f, indent=2, default=str)
    pd.DataFrame(table).to_csv(os.path.join(OUT_DIR, "metrics_table.csv"),
                                index=False)
    pd.DataFrame(funnel).to_csv(os.path.join(OUT_DIR, "funnel_audit.csv"),
                                 index=False)
    pd.DataFrame(diag).to_csv(os.path.join(OUT_DIR, "no_trades_diagnosis.csv"),
                               index=False)

    # ZIP con todo (lo que la Action espera)
    zip_path = os.path.join(OUT_DIR, "daps_v10_report.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("per_asset_config.json",
                    json.dumps(config_out, indent=2, default=str))
        zf.writestr("metrics_table.csv",
                    pd.DataFrame(table).to_csv(index=False))
        zf.writestr("funnel_audit.csv",
                    pd.DataFrame(funnel).to_csv(index=False))
        zf.writestr("no_trades_diagnosis.csv",
                    pd.DataFrame(diag).to_csv(index=False))
        zf.writestr("meta.json", json.dumps({
            "generated": datetime.now(timezone.utc).isoformat(),
            "days": days,
            "n_bars": n_bars,
            "n_assets": len(arr["syms"]),
            "coverage_pct": round(coverage * 100, 1),
        }, indent=2))

    size_kb = os.path.getsize(zip_path) // 1024
    print(f"\n✅ Exportado: {zip_path} ({size_kb} KB)")
    print(f"   - per_asset_config.json  ({len(config_out['per_asset'])} activos)")
    print(f"   - metrics_table.csv      ({len(table)} filas)")
    print(f"   - funnel_audit.csv       ({len(funnel)} filas)")
    print(f"   - no_trades_diagnosis.csv ({len(diag)} filas)")

    n_total_trades = sum(r.get("m_oos", {}).get("N", 0)
                         for r in per_asset_results.values())
    n_assets_with_trades = sum(
        1 for r in per_asset_results.values() if r.get("m_oos", {}).get("N", 0) > 0)
    print(f"\n📊 Resumen: {n_total_trades} trades OOS en "
          f"{n_assets_with_trades}/{len(arr['syms'])} activos")
    print(f"   Ejecución completada en {days} días de datos")

    # Exit 0 solo si hubo al menos 1 trade en algún activo
    if n_total_trades == 0:
        print("  ⚠️  Cero trades en TODOS los activos — revisar diagnóstico")
        sys.exit(0)  # datos OK, pero señal inactiva

if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
