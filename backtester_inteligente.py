#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtester Inteligente Omega — D.A.P.S. (single-file, Pydroid)
=============================================================
Reutiliza la matematica de aqre_core.py + backtester_v5.py del repo
oz10000/Backtest-a-b-c. NO importa modulos externos del proyecto.

EXTENSION v6 — Protocolo Ω:
  + Capital Preservation metrics (Neutral WR, RNR, CPR, Survival, PLS)
  + TP sweep (superficie completa)
  + BE en % (grid 0.0..1.0)
  + High leverage survival (5x..50x)
  + Asset selection (rank 1 vs 2 vs 3)
  + ADX surface (bins densos)
  + Per-minute stats
  + Per-score-bucket stats
  + Single-file JSON output (report_full.json)
  + Dense THRESHOLDS_PCT (0.10..1.00 step 0.05)
  + ADX tracking en cada trade (adx_entry)
  + CLI flags: --force-direction, --zero-cost, --full

Usa:
    python backtester_inteligente.py --test
    python backtester_inteligente.py                              # single JSON
    python backtester_inteligente.py --force-direction short      # diagnóstico H1
    python backtester_inteligente.py --zero-cost                  # diagnóstico H3
    python backtester_inteligente.py --force-direction short --zero-cost
    AQRE_FULL=1 python backtester_inteligente.py                  # también legacy CSV
    AQRE_DAYS=30 python backtester_inteligente.py
"""

import os, sys, glob, json, math, time, warnings, traceback, hashlib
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
# CONFIGURACION
# ══════════════════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
OUT_DIR = BASE_DIR
os.makedirs(CACHE_DIR, exist_ok=True)

SEED = 42
QUICK = os.environ.get("AQRE_QUICK", "0") == "1"
FULL = os.environ.get("AQRE_FULL", "0") == "1"
FORCE_DL = os.environ.get("AQRE_FORCE_DL", "0") == "1"
SYMBOLS = [s.strip().upper() for s in os.environ.get(
    "AQRE_SYMBOLS", "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC").split(",") if s.strip()]
DAYS = int(os.environ.get("AQRE_DAYS", "7"))

SIM_CONFIG = {
    "initial_capital": 10000.0,
    "leverage": 1.0,
    "commission_bps": 10.0,
    "slippage_bps": 5.0,
    "spread_bps": 5.0,
    "risk_per_trade": 0.01,
    "max_concurrent_positions": 1,
}

BASE_MANAGEMENT = {"sl_atr": 1.5, "tp_atr": 2.5, "be_atr": 1.0, "trail": "none"}
OPTIMIZE_MANAGEMENT = False

REGIMES = ("trend", "range", "vol_high", "vol_low", "expansion", "compression")
WARMUP_BARS = 200
MAX_WAIT_BARS = 20
DEFAULT_COST_BPS = 20.0

PARAM_RANGES = {
    "threshold": (55.0, 90.0),
    "margin_min": (0.0, 20.0),
    "horizon": (15, 60),
    "k_sep": (0.05, 0.15),
    "gate_vol_min": (0.3, 0.7),
    "gate_liq_min": (0.2, 0.6),
}
if OPTIMIZE_MANAGEMENT:
    PARAM_RANGES.update({
        "sl_atr": (1.0, 3.0), "tp_atr": (1.5, 4.5), "be_atr": (0.0, 2.0),
    })

CATEG = {"entry_type": ["immediate", "confirm", "breakout"],
         "direction": ["short", "long"]}
if OPTIMIZE_MANAGEMENT:
    CATEG["trail"] = ["none", "after_be", "immediate"]

N_RANDOM = 30 if QUICK else 60
N_LOCAL = 8 if QUICK else 15
N_PERM = 50 if QUICK else 100
N_BOOT = 100 if QUICK else 200
N_FOLDS = 3
N_WFO_SAMPLES = 15 if QUICK else 25

OBJ_W = {"expectancy": 0.35, "pf_bonus": 0.15, "stability": 0.15,
         "dd_penalty": 0.10, "overfit": 0.15, "fewtrades": 0.10}

# Dense grid (protocolo: MFE/MAE completos)
THRESHOLDS_PCT = [round(x * 0.05, 2) for x in range(2, 21)]  # 0.10..1.00 step 0.05
MIN_SUBGROUP_N = 5

MIN_N_VAL = 3
MIN_N_TRAIN = 5

# ══════════════════════════════════════════════════════════════════════════
# UTILIDADES
# ══════════════════════════════════════════════════════════════════════════
def hr(c="=", w=78): print(c * w)
def head(t): hr(); print(t.center(78)); hr()
def log(m): print(f"  {m}", flush=True)

def total_cost_bps():
    return (SIM_CONFIG["commission_bps"] + SIM_CONFIG["slippage_bps"]
            + SIM_CONFIG["spread_bps"])

def _safe_tanh(x, clip=10.0):
    """tanh con clip previo. Preserva Series si el input es Series."""
    is_series = isinstance(x, pd.Series)
    a = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0,
                      posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(a, -clip, clip))
    if is_series:
        return pd.Series(out, index=x.index)
    return out

def _to_score(raw, w=500):
    if isinstance(raw, np.ndarray):
        raw = pd.Series(raw)
    mu = raw.rolling(w, min_periods=100).mean()
    sd = raw.rolling(w, min_periods=100).std()
    z = (raw - mu) / (sd + 1e-9)
    return (50 + 50 * _safe_tanh(z * 0.7)).fillna(50.0)

def fallback_cfg():
    return {
        "threshold": 60.0, "margin_min": 5.0, "horizon": 30,
        "k_sep": 0.09, "gate_vol_min": 0.5, "gate_liq_min": 0.3,
        "entry_type": "immediate", "direction": "short",
        "sl_atr": 1.5, "tp_atr": 2.5, "be_atr": 1.0, "trail": "none",
        "cooldown": 0,
        "score_weights": {"momentum": 0.2, "trend": 0.2, "volume": 0.2,
                          "weakness": 0.2, "structure": 0.2},
        "global_weights": {"own": 0.4, "cross": 0.4, "sep": 0.2},
        "cost_bps": total_cost_bps(),
        "intra_bar": "conservative",
        "max_wait": MAX_WAIT_BARS,
    }

# ══════════════════════════════════════════════════════════════════════════
# DESCARGA
# ══════════════════════════════════════════════════════════════════════════
OKX_BASE = "https://www.okx.com"
OKX_PATH = "/api/v5/market/history-candles"
BINANCE_BASE = "https://api.binance.com"
TIMEOUT = 20
RETRIES = 3

def _http(url, params, timeout=TIMEOUT):
    if _HAVE_RQ:
        r = _rq.get(url, params=params, timeout=timeout)
        if r.status_code == 429:
            raise RuntimeError("429")
        r.raise_for_status()
        return r.json()
    qs = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{qs}",
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def _okx_batch(inst, after):
    params = {"instId": inst, "bar": "1m", "limit": "300"}
    if after is not None:
        params["after"] = str(after)
    for k in range(RETRIES):
        try:
            j = _http(OKX_BASE + OKX_PATH, params)
            if j.get("code") != "0":
                return None
            return j.get("data", [])
        except Exception:
            if k < RETRIES - 1:
                time.sleep(1 + k)
    return None

def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        batch = _okx_batch(inst, after)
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
    if not rows:
        return None
    return (pd.DataFrame(rows).drop_duplicates("timestamp")
              .sort_values("timestamp").tail(need).reset_index(drop=True))

def _fetch_binance(symbol, days):
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        try:
            batch = _http(f"{BINANCE_BASE}/api/v3/klines",
                          {"symbol": f"{symbol}USDT", "interval": "1m",
                           "startTime": cur, "endTime": end, "limit": 1000})
            if not batch:
                break
            for k in batch:
                rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                             "high": float(k[2]), "low": float(k[3]),
                             "close": float(k[4]), "volume": float(k[5])})
            cur = int(batch[-1][0]) + 60000
        except Exception:
            break
    if not rows:
        return None
    return (pd.DataFrame(rows).drop_duplicates("timestamp")
              .sort_values("timestamp").reset_index(drop=True))

def _normalize(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce")
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp").sort_values("timestamp")
              .reset_index(drop=True))

def load_candles(symbol, days, force=False):
    cache_f = os.path.join(
        CACHE_DIR,
        f"{symbol}_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.csv")
    min_rows = max(500, days * 1440 // 2)
    if not force and os.path.exists(cache_f):
        try:
            df = pd.read_csv(cache_f)
            if len(df) >= min_rows:
                return _normalize(df)
        except Exception:
            pass
    df = _fetch_okx(symbol, days)
    if df is None or df.empty:
        df = _fetch_binance(symbol, days)
    if df is None or df.empty:
        return None
    df = _normalize(df)
    try:
        df.to_csv(cache_f, index=False)
    except Exception:
        pass
    return df

def load_panel(symbols, days, force=False, workers=4):
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(load_candles, s, days, force): s for s in symbols}
        for f in as_completed(futs):
            s = futs[f]
            try:
                df = f.result()
                if df is not None and not df.empty:
                    out[s] = df
            except Exception:
                pass
    if len(out) < 3:
        return None
    syms = sorted(out.keys())
    common = None
    for s in syms:
        t = set(out[s]["timestamp"].astype("int64").tolist())
        common = t if common is None else (common & t)
    common = sorted(common)
    if len(common) < 1000:
        return None
    c_arr = np.asarray(common, dtype=np.int64)
    for s in syms:
        mask = np.isin(out[s]["timestamp"].astype("int64").values, c_arr)
        out[s] = out[s][mask].reset_index(drop=True)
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
    pc = np.roll(c, 1); pc[0] = c[0]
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
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    a = rma(tr, p).values
    pdi = 100 * rma(pdm, p).values / np.where(a > 0, a, np.nan)
    mdi = 100 * rma(mdm, p).values / np.where(a > 0, a, np.nan)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) > 0, pdi + mdi, np.nan)
    return rma(dx, p).values.astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════
# FEATURES / REGIMENES
# ══════════════════════════════════════════════════════════════════════════
def compute_features(df):
    n = len(df)
    if n < 60:
        z = np.full(n, 50.0, dtype=np.float32)
        return ({k: z.copy() for k in ["momentum", "trend", "volume",
                                        "weakness", "structure"]},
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
    dh = (d["close"] - rh) / rh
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
    be_mask = (d["close"] < e21).astype(float)
    sr = (sb + bv + be_mask) / 3.0
    ap = a.rolling(500, min_periods=100).rank(pct=True)
    vr = (ap - 0.5) * 2.0
    dv = (d["close"] * d["volume"]).rolling(20).mean()
    dvn = dv / dv.rolling(500, min_periods=100).median().replace(0, np.nan)
    ill = (1 - dvn.clip(0, 2) / 2).fillna(0.5)
    mom = (-roc5 * 30 - roc15 * 15 - roc30 * 5
           - (mh / a.replace(0, np.nan)) * 20 + (50 - r) / 50 * 0.5)
    tr = (-(e9 - e21) / a.replace(0, np.nan)
          - (d["close"] - e50) / a.replace(0, np.nan) * 0.5 + ker * 2)
    wk = dh * 20 + lh + ll
    sc = {"momentum": _to_score(mom).values.astype(np.float32),
          "trend": _to_score(tr).values.astype(np.float32),
          "volume": _to_score(ns.fillna(0)).values.astype(np.float32),
          "weakness": _to_score(wk).values.astype(np.float32),
          "structure": _to_score(sr).values.astype(np.float32)}
    gt = {"volatility": (50 + 50 * _safe_tanh(vr * 2)).fillna(50.0).values.astype(np.float32),
          "liquidity": (50 + 50 * _safe_tanh((ill - 0.5) * 4)).fillna(50.0).values.astype(np.float32)}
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
        "trend": (ax > 25).astype(np.int8),
        "range": (ax < 20).astype(np.int8),
        "vol_high": (apct > 0.67).fillna(False).astype(np.int8).values,
        "vol_low": (apct < 0.33).fillna(False).astype(np.int8).values,
        "expansion": (avel > 0.15).fillna(False).astype(np.int8).values,
        "compression": (avel < -0.15).fillna(False).astype(np.int8).values,
    }

# ══════════════════════════════════════════════════════════════════════════
# MATRICES
# ══════════════════════════════════════════════════════════════════════════
def build_own(sc_comps, weights):
    syms = sorted(sc_comps.keys())
    bars = len(sc_comps[syms[0]]["momentum"])
    own = np.zeros((len(syms), bars), dtype=np.float32)
    for k, w in weights.items():
        own += w * np.stack([sc_comps[s][k] for s in syms])
    return syms, own

def build_gates(gt_comps):
    syms = sorted(gt_comps.keys())
    return {"volatility": np.stack([gt_comps[s]["volatility"] for s in syms]),
            "liquidity": np.stack([gt_comps[s]["liquidity"] for s in syms])}

def compute_pairwise(close, own, w60=60, w15=15):
    n, bars = close.shape
    r60 = np.zeros_like(close, dtype=np.float32)
    r15 = np.zeros_like(close, dtype=np.float32)
    if bars > w60:
        r60[:, w60:] = close[:, w60:] / np.where(close[:, :-w60] > 0, close[:, :-w60], 1.0) - 1
    if bars > w15:
        r15[:, w15:] = close[:, w15:] / np.where(close[:, :-w15] > 0, close[:, :-w15], 1.0) - 1
    s1 = -(r60[:, None, :] - r60[None, :, :])
    s2 = -(r15[:, None, :] - r15[None, :, :])
    s3 = (own[:, None, :] - own[None, :, :]) / 100.0
    pw = (100 * _safe_tanh((0.4 * s1 + 0.3 * s2 + 0.3 * s3) * 5)).astype(np.float32)
    idx = np.arange(n); pw[idx, idx, :] = 0.0
    mask = ~np.eye(n, dtype=bool)
    cross = np.zeros((n, bars), dtype=np.float32)
    for a in range(n):
        cross[a] = pw[a, mask[a]].mean(axis=0)
    return pw, ((cross + 100) / 2).astype(np.float32)

def compute_global(own, cross, wo=0.4, wc=0.4, k=0.09):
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
# PREPARACION
# ══════════════════════════════════════════════════════════════════════════
def build_store(data):
    """Extrae arrays por simbolo. ts en MILISEGUNDOS. adx incluido."""
    store = {}
    for s in data:
        sc, gt, raw = compute_features(data[s])
        reg = compute_regimes(data[s])
        adx_s = adx(data[s], 14)
        store[s] = {
            "sc": sc, "gt": gt, "raw": raw, "reg": reg,
            "close": data[s]["close"].values.astype(np.float32),
            "high": data[s]["high"].values.astype(np.float32),
            "low": data[s]["low"].values.astype(np.float32),
            "open": data[s]["open"].values.astype(np.float32),
            "ts": (data[s]["timestamp"].astype("int64") // 1_000_000).values,
            "adx": np.asarray(adx_s, dtype=np.float32),
        }
    return store

def prepare_from_store(store, syms):
    syms = sorted(syms)
    sc = {s: store[s]["sc"] for s in syms}
    gt = {s: store[s]["gt"] for s in syms}
    close = np.stack([store[s]["close"] for s in syms])
    high = np.stack([store[s]["high"] for s in syms])
    low = np.stack([store[s]["low"] for s in syms])
    open_ = np.stack([store[s]["open"] for s in syms])
    atr_ = np.stack([store[s]["raw"]["atr"] for s in syms]).astype(np.float32)
    ts = store[syms[0]]["ts"]
    arr = {
        "syms": syms, "sc_comps": sc, "gt_comps": gt,
        "close": close, "high": high, "low": low, "open": open_,
        "atr": atr_, "ts": ts, "n_bars": close.shape[1],
        "warmup": WARMUP_BARS, "gates": build_gates(gt),
        "regimes": {rk: np.stack([store[s]["reg"][rk] for s in syms]) for rk in REGIMES},
        "cost_bps": total_cost_bps(), "intra_bar": "conservative",
    }
    if all("adx" in store[s] for s in syms):
        arr["adx"] = np.stack([store[s]["adx"] for s in syms]).astype(np.float32)
    return arr

def prepare(data):
    return prepare_from_store(build_store(data), data.keys())

def auto_split(n_bars):
    warmup = WARMUP_BARS
    usable = n_bars - warmup - 60
    if usable < 1500:
        return None
    return {"warmup": warmup,
            "train_end": warmup + int(usable * 0.60),
            "val_end": warmup + int(usable * 0.80),
            "test_end": n_bars - 60}

# ══════════════════════════════════════════════════════════════════════════
# SIMULACION
# ══════════════════════════════════════════════════════════════════════════
def simulate(glob, arr, cfg, gates_cfg, bar_start, bar_end, entry_execution="close"):
    n_a, n_b = glob.shape
    th = cfg["threshold"]; mm = cfg["margin_min"]; et = cfg["entry_type"]
    dir_ = cfg.get("direction", "short")
    sl_m = cfg["sl_atr"]; tp_m = cfg["tp_atr"]
    be_m = cfg["be_atr"]; trail = cfg.get("trail", "none")
    hz = cfg["horizon"]
    cost = cfg["cost_bps"] / 10000.0
    ib = cfg.get("intra_bar", "conservative")
    mw = cfg.get("max_wait", MAX_WAIT_BARS)

    close = arr["close"]; high = arr["high"]; low = arr["low"]; open_ = arr["open"]
    atr_ = arr["atr"]; ts = arr["ts"]; syms = arr["syms"]
    gates = arr.get("gates"); regimes = arr.get("regimes")
    adx_arr = arr.get("adx")
    G = 100.0 - glob if dir_ == "long" else glob

    trades, signals_log = [], []
    pend = None; pos = None; signal_id = 0

    for i in range(bar_start, bar_end):
        if pos is not None and i < pos["T2"]:
            continue

        if pos is not None:
            si = pos["si"]; e = pos["entry"]; ea = pos["atr"]
            hi = high[si, i]; lo = low[si, i]
            fav = (e - lo) / e if dir_ == "short" else (hi - e) / e
            adv = (hi - e) / e if dir_ == "short" else (e - lo) / e
            if fav > pos["mfe"]:
                pos["mfe"] = fav; pos["mfe_bar"] = i
            if adv > pos["mae"]:
                pos["mae"] = adv; pos["mae_bar"] = i
            for th_pct in THRESHOLDS_PCT:
                if th_pct not in pos["threshold_hits"] and fav * 100 >= th_pct:
                    pos["threshold_hits"][th_pct] = i

            be = pos["be"]
            if be_m > 0 and be is None:
                if dir_ == "short" and (e - lo) >= be_m * ea:
                    be = e; pos["be_bar"] = i
                elif dir_ == "long" and (hi - e) >= be_m * ea:
                    be = e; pos["be_bar"] = i
            cs = pos["sl"]
            if be is not None:
                cs = min(cs, be) if dir_ == "short" else max(cs, be)
            tl = pos["trail"]
            if trail != "none" and (trail == "immediate" or be is not None):
                if dir_ == "short":
                    nt = lo + sl_m * ea
                    tl = nt if tl is None else min(tl, nt)
                else:
                    nt = hi - sl_m * ea
                    tl = nt if tl is None else max(tl, nt)
                if pos["trail_bar"] is None:
                    pos["trail_bar"] = i
            if tl is not None:
                cs = min(cs, tl) if dir_ == "short" else max(cs, tl)
            pos["be"] = be; pos["trail"] = tl

            ep, rn = None, None
            if ib == "conservative":
                if dir_ == "short":
                    if hi >= cs:
                        ep = cs
                        rn = "TRAIL" if (tl is not None and cs < pos["sl"]) else (
                            "BE" if (be is not None and abs(cs - e) < 1e-12) else "SL")
                    elif lo <= pos["tp"]:
                        ep = pos["tp"]; rn = "TP"
                else:
                    if lo <= cs:
                        ep = cs
                        rn = "TRAIL" if (tl is not None and cs > pos["sl"]) else (
                            "BE" if (be is not None and abs(cs - e) < 1e-12) else "SL")
                    elif hi >= pos["tp"]:
                        ep = pos["tp"]; rn = "TP"
            else:
                if dir_ == "short":
                    if lo <= pos["tp"]: ep = pos["tp"]; rn = "TP"
                    elif hi >= cs: ep = cs; rn = "SL"
                else:
                    if hi >= pos["tp"]: ep = pos["tp"]; rn = "TP"
                    elif lo <= cs: ep = cs; rn = "SL"

            if ep is None and (i - pos["T2"]) >= hz:
                ep = close[si, i]; rn = "TIME"

            if ep is not None:
                gr = (e - ep) / e if dir_ == "short" else (ep - e) / e
                net = gr - cost
                cls = "WIN" if net > cost * 0.5 else ("BE" if abs(gr) <= cost else "LOSS")
                mfe = pos["mfe"]
                capture_pct = (max(0.0, gr) / mfe * 100.0) if mfe > 0 else 0.0
                efficiency_pct = (gr / mfe * 100.0) if mfe > 0 else 0.0
                left_escape = mfe - max(0.0, gr)
                trades.append({
                    "sym": syms[si], "si": si, "dir": dir_,
                    "T0": int(ts[pos["T0"]]),
                    "T1": int(ts[pos["T1"]]) if pos["T1"] is not None else int(ts[pos["T2"]]),
                    "T2": int(ts[pos["T2"]]), "exit": int(ts[i]),
                    "T0_bar": pos["T0"], "T1_bar": pos["T1"],
                    "T2_bar": pos["T2"], "exit_bar": i,
                    "bars": i - pos["T2"],
                    "bars_signal_to_entry": pos["T2"] - pos["T0"],
                    "bars_signal_to_confirm": (pos["T1"] - pos["T0"]) if pos["T1"] is not None else None,
                    "bars_confirm_to_entry": (pos["T2"] - pos["T1"]) if pos["T1"] is not None else None,
                    "entry": float(e), "exit_px": float(ep),
                    "sl": float(pos["sl"]), "tp": float(pos["tp"]),
                    "gross": float(gr), "net": float(net),
                    "cls": cls, "reason": rn,
                    "score": pos["score"], "margin": pos["margin"],
                    "regime": pos["regime"],
                    "mfe": float(pos["mfe"]), "mae": float(pos["mae"]),
                    "mfe_pct": float(pos["mfe"] * 100), "mae_pct": float(pos["mae"] * 100),
                    "mfe_bar": pos["mfe_bar"], "mae_bar": pos["mae_bar"],
                    "mfe_before_mae": (pos["mfe_bar"] is not None and pos["mae_bar"] is not None
                                       and pos["mfe_bar"] < pos["mae_bar"]),
                    "time_to_mfe": (pos["mfe_bar"] - pos["T2"]) if pos["mfe_bar"] is not None else None,
                    "time_to_mae": (pos["mae_bar"] - pos["T2"]) if pos["mae_bar"] is not None else None,
                    "be_bar": pos["be_bar"], "trail_bar": pos["trail_bar"],
                    "bars_to_be": (pos["be_bar"] - pos["T2"]) if pos["be_bar"] is not None else None,
                    "bars_to_trail": (pos["trail_bar"] - pos["T2"]) if pos["trail_bar"] is not None else None,
                    "capture_pct": float(capture_pct),
                    "efficiency_pct": float(efficiency_pct),
                    "left_escape": float(left_escape),
                    "threshold_hits": pos["threshold_hits"],
                    "signal_id": pos["signal_id"],
                    "adx_entry": float(adx_arr[si, pos["T2"]])
                                 if adx_arr is not None and np.isfinite(adx_arr[si, pos["T2"]])
                                 else float("nan"),
                })
                pos = None
            continue

        if pend is not None:
            si = pend["si"]; T0 = pend["T0"]
            sc = G[:, i]
            if not np.any(np.isfinite(sc)):
                signals_log.append({"id": pend["id"], "T0": int(ts[T0]),
                                    "T0_bar": T0, "resolution_bar": i,
                                    "bars_valid": i - T0, "outcome": "no_finite",
                                    "sym": syms[si]})
                pend = None
                continue
            srt = np.argsort(-sc); ti = int(srt[0]); ts_ = float(sc[ti])
            if i - T0 > mw:
                signals_log.append({"id": pend["id"], "T0": int(ts[T0]),
                                    "T0_bar": T0, "resolution_bar": i,
                                    "bars_valid": i - T0, "outcome": "timeout",
                                    "sym": syms[si]})
                pend = None
                continue
            if pend["T1"] is None:
                si2 = int(srt[1]) if n_a >= 2 else -1
                mg_ = ts_ - float(sc[si2]) if si2 >= 0 else 999.0
                if ti == si and mg_ >= mm:
                    pend["T1"] = i; pend["margin"] = mg_
            ent = False
            if et == "immediate":
                ent = pend["T1"] is not None
            elif et == "confirm":
                if pend["T1"] is not None and i > pend["T1"]:
                    if ti == si and ts_ >= th:
                        ent = True
                    else:
                        signals_log.append({"id": pend["id"], "T0": int(ts[T0]),
                                            "T0_bar": T0, "resolution_bar": i,
                                            "bars_valid": i - T0,
                                            "outcome": "lost_confirm", "sym": syms[si]})
                        pend = None
                        continue
            elif et == "breakout":
                if pend["T1"] is not None and i > pend["T1"]:
                    if ti == si and ts_ >= th - 5:
                        if dir_ == "short":
                            ent = close[si, i] < low[si, T0:i].min()
                        else:
                            ent = close[si, i] > high[si, T0:i].max()
            if ent:
                if gates is not None:
                    gv = gates["volatility"][si, i]
                    gl = gates["liquidity"][si, i]
                    if gv < gates_cfg["vol_min"] or gl < gates_cfg["liq_min"]:
                        signals_log.append({"id": pend["id"], "T0": int(ts[T0]),
                                            "T0_bar": T0, "resolution_bar": i,
                                            "bars_valid": i - T0,
                                            "outcome": "gate_blocked", "sym": syms[si]})
                        pend = None
                        continue
                if entry_execution == "next_open":
                    entry_bar = i + 1
                    if entry_bar >= n_b:
                        signals_log.append({"id": pend["id"], "T0": int(ts[T0]),
                                            "T0_bar": T0, "resolution_bar": i,
                                            "bars_valid": i - T0,
                                            "outcome": "no_next_bar", "sym": syms[si]})
                        pend = None
                        continue
                    e = float(open_[si, entry_bar]); T2 = entry_bar
                else:
                    e = float(close[si, i]); T2 = i
                ea = atr_[si, i]
                if np.isfinite(ea) and ea > 0 and np.isfinite(e):
                    if dir_ == "short":
                        sl_p = float(e + sl_m * ea)
                        tp_p = float(e - tp_m * ea)
                    else:
                        sl_p = float(e - sl_m * ea)
                        tp_p = float(e + tp_m * ea)
                    rmask = {}
                    if regimes is not None:
                        for rk in REGIMES:
                            rmask[rk] = int(regimes[rk][si, T2])
                    pos = {
                        "si": si, "T0": T0, "T1": pend["T1"], "T2": T2,
                        "entry": float(e), "atr": float(ea),
                        "sl": sl_p, "tp": tp_p, "be": None, "trail": None,
                        "mfe": 0.0, "mae": 0.0, "mfe_bar": None, "mae_bar": None,
                        "be_bar": None, "trail_bar": None, "threshold_hits": {},
                        "score": float(sc[si]), "margin": float(pend["margin"]),
                        "regime": rmask, "signal_id": pend["id"],
                    }
                    signals_log.append({"id": pend["id"], "T0": int(ts[T0]),
                                        "T0_bar": T0, "resolution_bar": T2,
                                        "bars_valid": T2 - T0,
                                        "outcome": "entered", "sym": syms[si]})
                    pend = None
            continue

        sc = G[:, i]
        if not np.any(np.isfinite(sc)):
            continue
        srt = np.argsort(-sc); ti = int(srt[0]); ts_ = float(sc[ti])
        if ts_ < th:
            continue
        si2 = int(srt[1]) if n_a >= 2 else -1
        mg_now = (ts_ - float(sc[si2])) if si2 >= 0 else 999.0
        if mg_now >= mm:
            pend = {"T0": i, "T1": i, "si": ti, "margin": mg_now,
                    "id": signal_id, "T0_ts": int(ts[i])}
        else:
            pend = {"T0": i, "T1": None, "si": ti, "margin": None,
                    "id": signal_id, "T0_ts": int(ts[i])}
        signal_id += 1

    if pend is not None:
        signals_log.append({"id": pend["id"], "T0": int(ts[pend["T0"]]),
                            "T0_bar": pend["T0"], "resolution_bar": bar_end,
                            "bars_valid": bar_end - pend["T0"],
                            "outcome": "open_at_end", "sym": syms[pend["si"]]})
    return trades, signals_log

# ══════════════════════════════════════════════════════════════════════════
# METRICAS
# ══════════════════════════════════════════════════════════════════════════
def metrics(trades):
    empty = {"N": 0, "WR_all": 0.0, "WR_ex_BE": 0.0, "PF": 0.0, "PF_inf": False,
             "Exp_bps": 0.0, "DD": 0.0, "Stab": 0.0, "Bars": 0.0, "GP": 0.0,
             "GL": 0.0, "BE_rate": 0.0, "BE_protect": 0, "BE_winner": 0,
             "BE_loss": 0, "Sharpe": 0.0, "Sortino": 0.0, "Calmar": 0.0,
             "Recovery": 0.0, "avg_win_bps": 0.0, "avg_loss_bps": 0.0,
             "max_win_bps": 0.0, "max_loss_bps": 0.0}
    if not trades:
        return empty
    pnl = np.array([t["net"] for t in trades])
    cls = np.array([t["cls"] for t in trades])
    wins = (cls == "WIN") | (cls == "TRAIL_PROFIT")
    losses = cls == "LOSS"
    be = cls == "BE"
    n = len(pnl)
    gp = float(pnl[pnl > 0].sum())
    gl = float(-pnl[pnl < 0].sum())
    pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
    wr_all = 100.0 * wins.sum() / n
    wr_ex = 100.0 * wins.sum() / max(1, wins.sum() + losses.sum())
    eq = (1 + pnl).cumprod()
    peak = np.maximum.accumulate(eq)
    dd = float((eq / peak - 1).min()) * 100 if len(eq) else 0.0
    rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])
    sharpe = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365))
    downside = rets[rets < 0]
    sortino = (float(np.mean(rets) / (np.std(downside) + 1e-9) * np.sqrt(365))
               if len(downside) > 1 else 0.0)
    calmar = float((eq[-1] - 1) / abs(dd / 100) + 1e-9) if dd != 0 else 0.0
    recovery = calmar
    df = pd.DataFrame(trades)
    df["day"] = pd.to_datetime(df["T2"], unit="ms").dt.floor("D")
    de = df.groupby("day")["net"].mean()
    stab = float((de > 0).mean()) if len(de) else 0.0
    be_protect = int(sum(1 for t in trades if t["cls"] == "BE" and t["gross"] > 0))
    be_winner = int(sum(1 for t in trades if t["cls"] == "BE" and
                        -0.0001 < t["gross"] <= 0))
    be_loss = int(sum(1 for t in trades if t["cls"] == "BE" and t["gross"] <= -0.0001))
    wins_pnl = pnl[pnl > 0]; losses_pnl = pnl[pnl < 0]
    return {
        "N": n, "WR_all": round(float(wr_all), 1),
        "WR_ex_BE": round(float(wr_ex), 1),
        "PF": round(float(pf), 4) if np.isfinite(pf) else "inf",
        "PF_inf": (not np.isfinite(pf)) and gp > 0,
        "Exp_bps": round(float(100 * pnl.mean()), 3),
        "DD": round(dd, 2), "Stab": round(stab, 3),
        "Bars": round(float(np.mean([t["bars"] for t in trades])), 1),
        "GP": round(gp, 6), "GL": round(gl, 6),
        "BE_rate": round(float(100 * be.mean()), 1),
        "BE_protect": be_protect, "BE_winner": be_winner, "BE_loss": be_loss,
        "Sharpe": round(sharpe, 2), "Sortino": round(sortino, 2),
        "Calmar": round(calmar, 2), "Recovery": round(recovery, 2),
        "avg_win_bps": round(float(wins_pnl.mean()) * 10000, 2) if len(wins_pnl) else 0.0,
        "avg_loss_bps": round(float(losses_pnl.mean()) * 10000, 2) if len(losses_pnl) else 0.0,
        "max_win_bps": round(float(pnl.max()) * 10000, 2),
        "max_loss_bps": round(float(pnl.min()) * 10000, 2),
    }

def capital_preservation_metrics(trades, near_be_bps=5.0):
    """Métricas complementarias de preservación de capital (protocolo Ω)."""
    if not trades:
        return {"Capital_Protected": 0, "Neutralized_Ops": 0,
                "Neutral_Win_Rate": 0, "Risk_Neutral_Rate": 0,
                "Capital_Preservation_Ratio": 0, "Survival_Rate": 0,
                "Protected_Leverage_Score": 0}
    net_bps = np.array([t["net"] for t in trades]) * 10000
    near_be = np.abs(net_bps) <= near_be_bps
    neutral_or_win = net_bps >= 0
    losses = net_bps < 0
    rnr = neutral_or_win.sum() / max(1, losses.sum())
    eq = np.cumsum(net_bps) / 10000.0
    eq_max = float(np.max(eq)) if len(eq) else 0.0
    eq_min = float(np.min(eq)) if len(eq) else 0.0
    cpr = (eq_max - eq_min) if (eq_max - eq_min) > 0 else 0.0
    sl_bps = np.array([abs(t["entry"] - t["sl"]) / t["entry"] * 10000
                       for t in trades if t["entry"] > 0])
    survival = np.mean([n_bps > -0.5 * s_bps
                        for n_bps, s_bps in zip(net_bps[:len(sl_bps)], sl_bps)]) * 100 \
               if len(sl_bps) > 0 else 0.0
    winners = net_bps[net_bps >= 0]
    pls = float(np.mean([1 - abs(x) / 100 for x in winners])) if len(winners) else 0.0
    return {
        "Capital_Protected": round(float(near_be.mean() * 100), 1),
        "Neutralized_Ops": int(near_be.sum()),
        "Neutral_Win_Rate": round(float(neutral_or_win.mean() * 100), 1),
        "Risk_Neutral_Rate": round(float(rnr), 3),
        "Capital_Preservation_Ratio": round(cpr, 4),
        "Survival_Rate": round(float(survival), 1),
        "Protected_Leverage_Score": round(pls, 3),
    }

def dollar_equity(trades, config):
    capital = config["initial_capital"]
    eq = [capital]
    per_asset = {}
    for t in sorted(trades, key=lambda x: x["exit"]):
        risk_frac = abs(t["entry"] - t["sl"]) / t["entry"] if t["entry"] > 0 else 0
        if risk_frac <= 0:
            continue
        size = (capital * config["risk_per_trade"]) / risk_frac
        size = min(size, capital * config["leverage"])
        pnl = size * t["net"]
        capital += pnl
        eq.append(capital)
        per_asset[t["sym"]] = per_asset.get(t["sym"], 0) + pnl
    eq = np.array(eq)
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1).min() * 100 if len(eq) else 0.0
    return {"final_capital": capital,
            "net_profit": capital - config["initial_capital"],
            "return_pct": (capital / config["initial_capital"] - 1) * 100,
            "max_dd_pct": dd, "per_asset": per_asset}

def stability_index(trades):
    if not trades:
        return 0.0
    m = metrics(trades)
    pf = 5.0 if m["PF"] == "inf" else float(m["PF"])
    pf_score = float(np.clip((pf - 1) / 2, 0, 1))
    wr_score = m["WR_all"] / 100.0
    exp_score = float(np.clip(m["Exp_bps"] / 10.0, 0, 1)) if m["Exp_bps"] > 0 else 0.0
    dd_score = float(np.clip(1 - abs(m["DD"]) / 50.0, 0, 1))
    df = pd.DataFrame(trades)
    df["day"] = pd.to_datetime(df["T2"], unit="ms").dt.floor("D")
    daily = df.groupby("day")["net"].sum()
    daily_cons = float((daily > 0).mean()) if len(daily) else 0.0
    df["week"] = pd.to_datetime(df["T2"], unit="ms").dt.to_period("W")
    weekly = df.groupby("week")["net"].sum()
    weekly_cons = float((weekly > 0).mean()) if len(weekly) else 0.0
    n_score = float(np.clip(m["N"] / 50.0, 0, 1))
    return float(0.20 * pf_score + 0.15 * wr_score + 0.20 * exp_score +
                 0.15 * dd_score + 0.10 * daily_cons + 0.10 * weekly_cons +
                 0.10 * n_score)

def extended_metrics(trades, config):
    m = metrics(trades)
    if not trades:
        m.update({"SQN": 0, "Kelly": 0, "Profit_bps": 0, "Loss_bps": 0,
                  "CAGR_pct": 0, "std_duration": 0, "Capture_pct": 0,
                  "Efficiency_pct": 0, "Left_escape_bps": 0,
                  "MFE_bps": 0, "MAE_bps": 0,
                  "Dollar_final": config["initial_capital"],
                  "Dollar_profit": 0, "Dollar_return_pct": 0,
                  "Dollar_max_dd_pct": 0, "stability_index": 0})
        return m
    pnl = np.array([t["net"] for t in trades])
    n = len(pnl); mean = pnl.mean()
    std = pnl.std(ddof=1) if n > 1 else 0.0
    sqn = float(np.sqrt(n) * mean / (std + 1e-9)) if std > 0 else 0.0
    wr = m["WR_ex_BE"] / 100.0
    wins = pnl[pnl > 0]; losses = pnl[pnl < 0]
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = -losses.mean() if len(losses) else 0.0
    rr = avg_win / avg_loss if avg_loss > 0 else 0.0
    kelly = wr - (1 - wr) / rr if rr > 0 else 0.0
    profit_bps = float(pnl[pnl > 0].sum() * 10000)
    loss_bps = float(pnl[pnl < 0].sum() * 10000)
    dur = [t["bars"] for t in trades]
    std_dur = float(np.std(dur, ddof=1)) if len(dur) > 1 else 0.0
    t0 = min(t["T2"] for t in trades); t1 = max(t["exit"] for t in trades)
    minutes = max(1.0, (t1 - t0) / 60000.0)
    eq = (1 + pnl).cumprod()
    total_ret = eq[-1] - 1
    cagr = ((1 + total_ret) ** (525600.0 / minutes) - 1) * 100 if total_ret > -1 else 0.0
    cap = float(np.mean([t["capture_pct"] for t in trades]))
    eff = float(np.mean([t["efficiency_pct"] for t in trades]))
    left = float(np.mean([t["left_escape"] for t in trades]) * 10000)
    de = dollar_equity(trades, config)
    m.update({
        "SQN": round(sqn, 2), "Kelly": round(kelly, 3),
        "Profit_bps": round(profit_bps, 1), "Loss_bps": round(loss_bps, 1),
        "CAGR_pct": round(cagr, 2), "std_duration": round(std_dur, 2),
        "Capture_pct": round(cap, 1), "Efficiency_pct": round(eff, 1),
        "Left_escape_bps": round(left, 1),
        "MFE_bps": round(float(np.mean([t["mfe"] for t in trades]) * 10000), 1),
        "MAE_bps": round(float(np.mean([t["mae"] for t in trades]) * 10000), 1),
        "Dollar_final": round(de["final_capital"], 2),
        "Dollar_profit": round(de["net_profit"], 2),
        "Dollar_return_pct": round(de["return_pct"], 2),
        "Dollar_max_dd_pct": round(de["max_dd_pct"], 2),
        "stability_index": round(stability_index(trades), 3),
    })
    return m

# ══════════════════════════════════════════════════════════════════════════
# OPTIMIZACION
# ══════════════════════════════════════════════════════════════════════════
def sample_cfg(rng):
    cfg = {}
    for k, (lo, hi) in PARAM_RANGES.items():
        if k == "horizon":
            cfg[k] = int(rng.integers(int(lo), int(hi) + 1))
        else:
            cfg[k] = float(rng.uniform(lo, hi))
    for k, opts in CATEG.items():
        cfg[k] = str(rng.choice(opts))
    if OPTIMIZE_MANAGEMENT:
        cfg["sl_atr"] = float(rng.uniform(*PARAM_RANGES["sl_atr"]))
        cfg["tp_atr"] = float(rng.uniform(*PARAM_RANGES["tp_atr"]))
        cfg["be_atr"] = float(rng.uniform(*PARAM_RANGES["be_atr"]))
        cfg["trail"] = str(rng.choice(CATEG["trail"]))
    else:
        cfg.update(BASE_MANAGEMENT)
    cfg["cooldown"] = 0
    sw = rng.dirichlet(np.ones(5))
    cfg["score_weights"] = dict(zip(
        ["momentum", "trend", "volume", "weakness", "structure"], sw.tolist()))
    gw = rng.dirichlet(np.ones(3))
    cfg["global_weights"] = {"own": float(gw[0]), "cross": float(gw[1]),
                             "sep": float(gw[2])}
    cfg["cost_bps"] = total_cost_bps()
    cfg["intra_bar"] = "conservative"
    cfg["max_wait"] = MAX_WAIT_BARS
    return cfg

def evaluate_train_val(arr, cfg, splits):
    try:
        glob = _glob_for(arr, cfg)
        gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
        tr = simulate(glob, arr, cfg, gates_cfg,
                      splits["warmup"], splits["train_end"])[0]
        va = simulate(glob, arr, cfg, gates_cfg,
                      splits["train_end"], splits["val_end"])[0]
        m_tr = metrics(tr); m_va = metrics(va)
        if m_va["N"] < MIN_N_VAL or m_tr["N"] < MIN_N_TRAIN:
            return {"score": -1e9, "m_train": m_tr, "m_valid": m_va,
                    "reason": f"insufficient_N(tr={m_tr['N']},va={m_va['N']})"}
        exp_t = float(np.tanh(m_va["Exp_bps"] / 5.0))
        pf_v = 5.0 if m_va["PF"] == "inf" else m_va["PF"]
        pf_t = float(np.clip((pf_v - 1.0) * 2, -1, 1))
        dd_t = -min(1.0, abs(m_va["DD"]) / 50.0)
        overfit = max(0.0, (m_tr["Exp_bps"] - m_va["Exp_bps"]) /
                      max(abs(m_tr["Exp_bps"]), 0.1))
        overfit_t = -min(1.0, overfit)
        few_t = -max(0.0, 1 - m_va["N"] / 30.0)
        score = (OBJ_W["expectancy"] * exp_t + OBJ_W["pf_bonus"] * pf_t +
                 OBJ_W["stability"] * m_va["Stab"] +
                 OBJ_W["dd_penalty"] * dd_t +
                 OBJ_W["overfit"] * overfit_t +
                 OBJ_W["fewtrades"] * few_t)
        return {"score": float(score), "m_train": m_tr, "m_valid": m_va}
    except Exception as e:
        return {"score": -1e9, "m_train": metrics([]), "m_valid": metrics([]),
                "reason": f"exception:{e}"}

def optimize(arr, splits, rng):
    cands = []
    for _ in range(N_RANDOM):
        c = sample_cfg(rng)
        res = evaluate_train_val(arr, c, splits)
        cands.append((res["score"], c))
    cands.sort(key=lambda x: x[0], reverse=True)
    if not cands or cands[0][0] < -1e8:
        return None, cands[:10]
    best = dict(cands[0][1]); best_s = cands[0][0]
    for _ in range(N_LOCAL):
        c = dict(best)
        k = rng.choice(list(PARAM_RANGES.keys()))
        lo, hi = PARAM_RANGES[k]
        st = (hi - lo) * 0.08 * rng.normal()
        if k == "horizon":
            c[k] = int(np.clip(c[k] + st, lo, hi))
        else:
            c[k] = float(np.clip(c[k] + st, lo, hi))
        s = evaluate_train_val(arr, c, splits)["score"]
        if s > best_s:
            best = c; best_s = s
    return best, cands[:10]

def wfo_anchored(arr, splits, base_cfg, rng):
    wf_start = splits["val_end"]; wf_end = splits["test_end"]
    span = wf_end - wf_start
    fold_sz = span // N_FOLDS
    out = []
    for f in range(N_FOLDS):
        fs = wf_start + f * fold_sz
        fe = fs + fold_sz if f < N_FOLDS - 1 else wf_end
        warmup = splits["warmup"]
        tr_end = fs - int((fs - warmup) * 0.20)
        sub = {"warmup": warmup, "train_end": tr_end,
               "val_end": fs, "test_end": fs}
        best_s, best_c = -1e9, base_cfg
        for _ in range(N_WFO_SAMPLES):
            c = sample_cfg(rng)
            s = evaluate_train_val(arr, c, sub)["score"]
            if s > best_s:
                best_s, best_c = s, c
        cfg_f = best_c if best_s > 0 else base_cfg
        glob = _glob_for(arr, cfg_f)
        gates_cfg = {"vol_min": cfg_f["gate_vol_min"],
                     "liq_min": cfg_f["gate_liq_min"]}
        te = simulate(glob, arr, cfg_f, gates_cfg, fs, fe)[0]
        out.append({"fold": f + 1, "test": metrics(te),
                    "score": round(float(best_s), 4)})
    return out

# ══════════════════════════════════════════════════════════════════════════
# VALIDACION
# ══════════════════════════════════════════════════════════════════════════
def bootstrap_block(trades, n_iter=N_BOOT):
    if not trades:
        return {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0, "n_iter": 0}
    pnl = np.array([t["net"] for t in trades])
    n = len(pnl)
    bs = max(2, int(np.sqrt(n)))
    pfs = []
    rng = np.random.default_rng(42)
    for _ in range(n_iter):
        nb = (n + bs - 1) // bs
        st = rng.integers(0, n - bs + 1, size=nb)
        s = np.concatenate([pnl[i:i + bs] for i in st])[:n]
        gp = s[s > 0].sum() if (s > 0).any() else 0.0
        gl = -s[s < 0].sum() if (s < 0).any() else 0.0
        pfs.append(gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0))
    pfs = np.array(pfs)
    return {"pf_p5": round(float(np.percentile(pfs, 5)), 3),
            "pf_p50": round(float(np.percentile(pfs, 50)), 3),
            "pf_p95": round(float(np.percentile(pfs, 95)), 3),
            "n_iter": n_iter}

def deflated_sharpe(returns, n_trials):
    if len(returns) < 30:
        return 0.0
    mu = returns.mean(); sd = returns.std(ddof=1)
    if sd == 0:
        return 0.0
    sr = mu / sd
    skew = float(((returns - mu) ** 3).mean() / (sd ** 3 + 1e-9))
    kurt = float(((returns - mu) ** 4).mean() / (sd ** 4 + 1e-9))
    gamma = 0.5772156649
    e_max = ((1 - gamma) * (np.log(np.log(n_trials)) if n_trials > 2 else 0)
             + gamma * np.log(np.log(max(2, n_trials))))
    e_max = max(0.0, e_max)
    denom = np.sqrt(1 - skew * sr + (kurt - 1) * sr ** 2 / 4)
    return float((sr - e_max) * np.sqrt(len(returns) - 1) / (denom + 1e-9))

def permutation_test(arr, cfg, splits, n_iter=N_PERM):
    rng = np.random.default_rng(42)
    glob = _glob_for(arr, cfg)
    gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
    real = simulate(glob, arr, cfg, gates_cfg,
                    splits["val_end"], splits["test_end"])[0]
    rpf = metrics(real)["PF"]
    rpf_num = 999.0 if rpf == "inf" else rpf
    nb = glob.shape[1]; mn = splits["warmup"]
    mx = nb - cfg["horizon"] - 1 - mn
    if mx <= mn:
        return {"real_pf": rpf_num, "p_value": 1.0, "n_iter": 0}
    spfs = []
    for _ in range(n_iter):
        sh = int(rng.integers(mn, mx))
        gs = np.roll(glob, sh, axis=1); gs[:, :sh] = glob[:, :sh]
        t = simulate(gs, arr, cfg, gates_cfg,
                     splits["val_end"], splits["test_end"])[0]
        pf = metrics(t)["PF"]
        spfs.append(999.0 if pf == "inf" else pf)
    spfs = np.array(spfs)
    return {"real_pf": round(float(rpf_num), 3),
            "p50": round(float(np.median(spfs)), 3),
            "p95": round(float(np.percentile(spfs, 95)), 3),
            "p_value": round(float((spfs >= rpf_num).mean()), 4),
            "n_iter": n_iter}

def audit_leakage(arr, splits, cfg):
    checks = {
        "split_ordered": (splits["warmup"] < splits["train_end"] <
                          splits["val_end"] < splits["test_end"]),
        "train_val_before_test": splits["val_end"] < splits["test_end"],
        "warmup_ok": splits["warmup"] >= WARMUP_BARS,
        "test_size_ok": (splits["test_end"] - splits["val_end"]) >= 500,
        "cfg_no_test_refs": "test" not in str(cfg).lower(),
        "timestamps_unique": len(set(arr["ts"])) == len(arr["ts"]),
    }
    checks["all_pass"] = all(checks.values())
    return checks

def lookahead_test(data, sym=None):
    sym = sym or sorted(data.keys())[0]
    df = data[sym]
    n = len(df)
    cut = n // 2
    full_sc, full_gt, full_raw = compute_features(df)
    trunc_sc, trunc_gt, trunc_raw = compute_features(df.iloc[:cut].reset_index(drop=True))
    checks = {}
    for k in full_sc:
        checks[f"score_{k}"] = bool(np.isclose(full_sc[k][cut - 1],
                                               trunc_sc[k][-1], atol=1e-4))
    for k in full_gt:
        checks[f"gate_{k}"] = bool(np.isclose(full_gt[k][cut - 1],
                                              trunc_gt[k][-1], atol=1e-4))
    checks["atr"] = bool(np.isclose(full_raw["atr"][cut - 1],
                                    trunc_raw["atr"][-1], atol=1e-4))
    return checks

# ══════════════════════════════════════════════════════════════════════════
# ESTUDIOS BASE
# ══════════════════════════════════════════════════════════════════════════
def per_asset_stats(trades, config):
    syms = sorted(set(t["sym"] for t in trades))
    out = []
    for s in syms:
        ts = [t for t in trades if t["sym"] == s]
        m = extended_metrics(ts, config)
        m["asset"] = s
        out.append(m)
    out.sort(key=lambda x: x.get("Exp_bps", -999), reverse=True)
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return out

def per_direction_stats(trades, config):
    out = {}
    for d in ["short", "long"]:
        sub = [t for t in trades if t["dir"] == d]
        if sub:
            out[d] = extended_metrics(sub, config)
    return out

def per_day_stats(trades):
    if not trades:
        return {}
    df = pd.DataFrame(trades)
    df["dow"] = pd.to_datetime(df["T2"], unit="ms").dt.day_name()
    out = {}
    for d in sorted(df["dow"].unique()):
        sub = df[df["dow"] == d]
        if len(sub) >= MIN_SUBGROUP_N:
            out[d] = {"N": len(sub),
                      "Exp_bps": round(float(sub["net"].mean() * 10000), 2),
                      "PF": round(float(sub[sub["net"] > 0]["net"].sum() /
                                        max(1e-9, -sub[sub["net"] < 0]["net"].sum())), 2),
                      "WR": round(float(100 * (sub["net"] > 0).mean()), 1)}
    return out

def per_hour_stats(trades):
    if not trades:
        return {}
    hours = {}
    for t in trades:
        h = datetime.fromtimestamp(t["T2"] / 1000, tz=timezone.utc).hour
        hours.setdefault(h, []).append(t["net"])
    out = {}
    for h, pnls in sorted(hours.items()):
        pnls = np.array(pnls)
        if len(pnls) >= MIN_SUBGROUP_N:
            out[f"{h:02d}h"] = {"N": len(pnls),
                                "Exp_bps": round(float(pnls.mean() * 10000), 2),
                                "WR": round(float(100 * (pnls > 0).mean()), 1)}
    return out

def per_minute_stats(trades, min_n=MIN_SUBGROUP_N):
    if not trades:
        return {}
    buckets = {}
    for t in trades:
        m = int((t["T2"] / 1000 // 60) % 60)
        buckets.setdefault(m, []).append(t["net"])
    out = {}
    for m, pnls in sorted(buckets.items()):
        if len(pnls) < min_n:
            continue
        p = np.array(pnls)
        out[f"min_{m:02d}"] = {"N": len(p),
                               "Exp_bps": round(float(p.mean() * 10000), 2),
                               "WR": round(float(100 * (p > 0).mean()), 1)}
    return out

def per_score_bucket_stats(trades, buckets=(50, 55, 60, 65, 70, 75, 80, 90, 100),
                           min_n=MIN_SUBGROUP_N):
    if not trades:
        return {}
    scores = np.array([t["score"] for t in trades])
    net = np.array([t["net"] for t in trades]) * 10000
    out = {}
    for i in range(len(buckets) - 1):
        lo, hi = buckets[i], buckets[i + 1]
        m = (scores >= lo) & (scores < hi)
        if m.sum() < min_n:
            continue
        p = net[m] / 10000.0
        gp = p[p > 0].sum() if (p > 0).any() else 0
        gl = -p[p < 0].sum() if (p < 0).any() else 0
        out[f"{lo}-{hi}"] = {
            "N": int(m.sum()),
            "Exp_bps": round(float(net[m].mean()), 2),
            "PF": round(float(gp / gl), 2) if gl > 0 else "inf",
            "WR": round(float(100 * (p > 0).mean()), 1),
        }
    return out

def combined_stats(trades, keys, min_n=MIN_SUBGROUP_N):
    if not trades:
        return []
    rows = []
    for t in trades:
        base = {
            "sym": t["sym"], "dir": t["dir"],
            "day": datetime.fromtimestamp(t["T2"] / 1000, tz=timezone.utc).strftime("%A"),
            "hour": datetime.fromtimestamp(t["T2"] / 1000, tz=timezone.utc).hour,
            "regime": [rk for rk, v in t.get("regime", {}).items() if v == 1],
            "net": t["net"], "cls": t["cls"],
        }
        if "regime" in keys:
            for rk in base["regime"]:
                row = dict(base); row["regime"] = rk
                rows.append(row)
        else:
            rows.append(base)
    if not rows:
        return []
    df = pd.DataFrame(rows)
    if df.empty or not set(keys).issubset(df.columns):
        return []
    out = []
    for g, sub in df.groupby(keys):
        if len(sub) < min_n:
            continue
        pnl = sub["net"].values
        gp = pnl[pnl > 0].sum() if (pnl > 0).any() else 0.0
        gl = -pnl[pnl < 0].sum() if (pnl < 0).any() else 0.0
        out.append({**{k: v for k, v in zip(keys, g if isinstance(g, tuple) else (g,))},
                    "N": len(sub),
                    "Exp_bps": round(float(pnl.mean() * 10000), 2),
                    "PF": round(float(gp / gl), 2) if gl > 0 else "inf",
                    "WR": round(float(100 * (pnl > 0).mean()), 1)})
    return out

def mfe_mae_study(trades):
    if not trades:
        return {}
    mfe = np.array([t["mfe_pct"] for t in trades])
    mae = np.array([t["mae_pct"] for t in trades])
    def stats(arr):
        if len(arr) == 0:
            return {}
        return {"mean": round(float(np.mean(arr)), 3),
                "median": round(float(np.median(arr)), 3),
                "std": round(float(np.std(arr, ddof=1)), 3) if len(arr) > 1 else 0,
                "p25": round(float(np.percentile(arr, 25)), 3),
                "p75": round(float(np.percentile(arr, 75)), 3),
                "p90": round(float(np.percentile(arr, 90)), 3)}
    th_table = []
    for th in THRESHOLDS_PCT:
        hit = mfe >= th
        times = [t["threshold_hits"][th] - t["T2_bar"]
                 for t in trades if th in t["threshold_hits"]]
        th_table.append({
            "threshold_pct": th,
            "n_hit": int(hit.sum()),
            "pct": round(float(100 * hit.mean()), 1),
            "mean_bars_to_hit": round(float(np.mean(times)), 1) if times else None,
        })
    per_asset = {}
    for s in sorted(set(t["sym"] for t in trades)):
        sub = [t for t in trades if t["sym"] == s]
        per_asset[s] = {"mfe": stats([t["mfe_pct"] for t in sub]),
                        "mae": stats([t["mae_pct"] for t in sub])}
    per_dir = {}
    for d in ["short", "long"]:
        sub = [t for t in trades if t["dir"] == d]
        if sub:
            per_dir[d] = {"mfe": stats([t["mfe_pct"] for t in sub]),
                          "mae": stats([t["mae_pct"] for t in sub])}
    mfe_before = sum(1 for t in trades if t["mfe_before_mae"])
    mae_before = sum(1 for t in trades if t["mae_bar"] is not None and
                     t["mfe_bar"] is not None and t["mae_bar"] < t["mfe_bar"])
    ratio = np.array([t["mae"] / t["mfe"] if t["mfe"] > 0 else np.nan
                      for t in trades])
    ratio = ratio[np.isfinite(ratio)]
    return {"global_mfe": stats(mfe), "global_mae": stats(mae),
            "thresholds": th_table, "per_asset": per_asset,
            "per_direction": per_dir,
            "mfe_before_mae": mfe_before, "mae_before_mfe": mae_before,
            "ratio_mean": round(float(np.mean(ratio)), 3) if len(ratio) else None,
            "time_to_mfe": stats([t["time_to_mfe"] for t in trades
                                  if t["time_to_mfe"] is not None]),
            "time_to_mae": stats([t["time_to_mae"] for t in trades
                                  if t["time_to_mae"] is not None])}

def tp_study(trades):
    if not trades:
        return {}
    def tp_for(sub):
        if not sub:
            return None
        mfe = np.array([t["mfe_pct"] for t in sub])
        return {"tp1_pct": round(float(np.percentile(mfe, 25)), 3),
                "tp2_pct": round(float(np.percentile(mfe, 75)), 3),
                "tp_p50_pct": round(float(np.percentile(mfe, 50)), 3),
                "tp_p90_pct": round(float(np.percentile(mfe, 90)), 3),
                "n": len(sub)}
    out = {"global": tp_for(trades)}
    for s in sorted(set(t["sym"] for t in trades)):
        out[s] = tp_for([t for t in trades if t["sym"] == s])
    for d in ["short", "long"]:
        sub = [t for t in trades if t["dir"] == d]
        if sub:
            out[d] = tp_for(sub)
    return out

def sl_study(arr, base_cfg, splits, glob, gates_cfg,
             sl_values=(0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)):
    out = []
    for sl in sl_values:
        cfg = {**base_cfg, "sl_atr": sl}
        trades = simulate(glob, arr, cfg, gates_cfg,
                          splits["val_end"], splits["test_end"])[0]
        m = metrics(trades)
        cap = capital_preservation_metrics(trades)
        out.append({"sl_atr": sl, "N": m["N"], "PF": m["PF"],
                    "WR": m["WR_all"], "Exp_bps": m["Exp_bps"],
                    "DD": m["DD"], "Stab": m["Stab"],
                    "Neutral_WR": cap["Neutral_Win_Rate"],
                    "Capital_Protected": cap["Capital_Protected"]})
    base_sl = base_cfg["sl_atr"]
    for r in out:
        if r["sl_atr"] < base_sl * 0.8:
            r["class"] = "small"
        elif r["sl_atr"] > base_sl * 1.2:
            r["class"] = "large"
        else:
            r["class"] = "correct"
    return out

def be_study(arr, base_cfg, splits, glob, gates_cfg):
    variants = {
        "BE_off_trail_off": {"be_atr": 0.0, "trail": "none"},
        "BE_1atr_trail_off": {"be_atr": 1.0, "trail": "none"},
        "BE_1atr_trail_after": {"be_atr": 1.0, "trail": "after_be"},
        "BE_2atr_trail_off": {"be_atr": 2.0, "trail": "none"},
        "BE_2atr_trail_after": {"be_atr": 2.0, "trail": "after_be"},
    }
    out = {}
    for name, v in variants.items():
        cfg = {**base_cfg, **v}
        trades = simulate(glob, arr, cfg, gates_cfg,
                          splits["val_end"], splits["test_end"])[0]
        out[name] = metrics(trades)
    base = out["BE_off_trail_off"]
    recommended = None
    for name, m in out.items():
        if name == "BE_off_trail_off":
            continue
        if (m["Exp_bps"] > base["Exp_bps"] and
                (m["PF"] == "inf" or base["PF"] == "inf" or m["PF"] > base["PF"]) and
                m["WR_all"] > base["WR_all"] and
                m["DD"] >= base["DD"] - 10 and m["N"] >= 20):
            recommended = name
    return {"variants": out, "recommended": recommended}

def duration_study(trades):
    if not trades:
        return {}
    def stats(sub):
        if not sub:
            return None
        d = [t["bars"] for t in sub]
        return {"N": len(sub), "mean": round(float(np.mean(d)), 1),
                "median": round(float(np.median(d)), 1),
                "min": int(min(d)), "max": int(max(d)),
                "std": round(float(np.std(d, ddof=1)), 1) if len(d) > 1 else 0}
    out = {"all": stats(trades),
           "winners": stats([t for t in trades if t["cls"] == "WIN"]),
           "losers": stats([t for t in trades if t["cls"] == "LOSS"]),
           "time_to_tp": stats([t for t in trades if t["reason"] == "TP"]),
           "time_to_sl": stats([t for t in trades if t["reason"] == "SL"]),
           "time_to_be": stats([t for t in trades if t["be_bar"] is not None])}
    buckets = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 999)]
    btable = []
    for lo, hi in buckets:
        sub = [t for t in trades if lo <= t["bars"] < hi]
        if sub:
            m = metrics(sub)
            btable.append({"bucket": f"{lo}-{hi}", "N": len(sub),
                           "Exp_bps": m["Exp_bps"], "PF": m["PF"],
                           "WR": m["WR_all"]})
    out["buckets"] = btable
    cand = [b for b in btable if b["N"] >= 10]
    out["ideal_bucket"] = max(cand, key=lambda x: x["Exp_bps"]) if cand else None
    return out

def signal_lifetime_study(signals_log):
    if not signals_log:
        return {}
    def stats(arr):
        if not arr:
            return None
        return {"N": len(arr), "mean": round(float(np.mean(arr)), 1),
                "median": round(float(np.median(arr)), 1),
                "p25": round(float(np.percentile(arr, 25)), 1),
                "p75": round(float(np.percentile(arr, 75)), 1),
                "p90": round(float(np.percentile(arr, 90)), 1),
                "min": int(min(arr)), "max": int(max(arr))}
    all_valid = [x["bars_valid"] for x in signals_log]
    out = {"all": stats(all_valid)}
    for outcome in ["entered", "timeout", "lost_confirm", "gate_blocked",
                    "no_finite", "open_at_end", "no_next_bar"]:
        sub = [x["bars_valid"] for x in signals_log if x["outcome"] == outcome]
        if sub:
            out[outcome] = stats(sub)
    out["outcome_counts"] = {o: sum(1 for x in signals_log if x["outcome"] == o)
                             for o in set(x["outcome"] for x in signals_log)}
    return out

def activation_study(trades, signals_log):
    if not trades:
        return {}
    t0t2 = [t["bars_signal_to_entry"] for t in trades]
    t0t1 = [t["bars_signal_to_confirm"] for t in trades
            if t["bars_signal_to_confirm"] is not None]
    t1t2 = [t["bars_confirm_to_entry"] for t in trades
            if t["bars_confirm_to_entry"] is not None]
    def stats(arr):
        if not arr:
            return None
        return {"N": len(arr), "mean": round(float(np.mean(arr)), 1),
                "median": round(float(np.median(arr)), 1),
                "p25": round(float(np.percentile(arr, 25)), 1),
                "p75": round(float(np.percentile(arr, 75)), 1),
                "p90": round(float(np.percentile(arr, 90)), 1),
                "min": int(min(arr)), "max": int(max(arr))}
    out = {"T0_to_T2": stats(t0t2), "T0_to_T1": stats(t0t1),
           "T1_to_T2": stats(t1t2)}
    per_asset = {}
    for s in sorted(set(t["sym"] for t in trades)):
        sub = [t["bars_signal_to_entry"] for t in trades if t["sym"] == s]
        per_asset[s] = stats(sub)
    out["per_asset"] = per_asset
    out["lifetime"] = signal_lifetime_study(signals_log)
    return out

def capture_study(trades):
    if not trades:
        return {}
    def stats(sub):
        if not sub:
            return None
        return {"N": len(sub),
                "capture_pct": round(float(np.mean([t["capture_pct"] for t in sub])), 1),
                "efficiency_pct": round(float(np.mean([t["efficiency_pct"] for t in sub])), 1),
                "left_escape_bps": round(float(np.mean([t["left_escape"] for t in sub]) * 10000), 1),
                "mfe_bps": round(float(np.mean([t["mfe"] for t in sub]) * 10000), 1),
                "mae_bps": round(float(np.mean([t["mae"] for t in sub]) * 10000), 1)}
    out = {"global": stats(trades)}
    for s in sorted(set(t["sym"] for t in trades)):
        out[s] = stats([t for t in trades if t["sym"] == s])
    for d in ["short", "long"]:
        sub = [t for t in trades if t["dir"] == d]
        if sub:
            out[d] = stats(sub)
    return out

def regime_study(trades):
    out = {}
    for rk in REGIMES:
        sub = [t for t in trades if t.get("regime", {}).get(rk, 0) == 1]
        if len(sub) >= 10:
            out[rk] = metrics(sub)
        else:
            out[rk] = {"N": len(sub), "note": "insufficient sample"}
    rx = {}
    for rk in REGIMES:
        for d in ["short", "long"]:
            sub = [t for t in trades if t.get("regime", {}).get(rk, 0) == 1
                   and t["dir"] == d]
            if len(sub) >= 10:
                rx[f"{rk}x{d}"] = metrics(sub)
    return {"per_regime": out, "regime_x_direction": rx}

def parameter_sensitivity(arr, best_cfg, splits):
    base = evaluate_train_val(arr, best_cfg, splits)["score"]
    out = []
    for k, (lo, hi) in PARAM_RANGES.items():
        for sign in [1, -1]:
            c = dict(best_cfg)
            delta = (hi - lo) * 0.1 * sign
            if k == "horizon":
                c[k] = int(np.clip(c[k] + delta, lo, hi))
            else:
                c[k] = float(np.clip(c[k] + delta, lo, hi))
            s = evaluate_train_val(arr, c, splits)["score"]
            out.append({"param": k, "delta_pct": 10 * sign,
                        "score": round(s, 4),
                        "score_drop": round(base - s, 4)})
    agg = {}
    for r in out:
        agg.setdefault(r["param"], []).append(r["score_drop"])
    ranking = sorted([{"param": k, "max_drop": max(v)}
                      for k, v in agg.items()],
                     key=lambda x: x["max_drop"], reverse=True)
    return {"details": out, "ranking": ranking}

def feature_importance(arr, best_cfg, splits):
    base = evaluate_train_val(arr, best_cfg, splits)["score"]
    out = []
    for comp in best_cfg["score_weights"]:
        w = dict(best_cfg["score_weights"]); w[comp] = 0.0
        s = sum(w.values())
        if s > 0:
            w = {k: v / s for k, v in w.items()}
        c = {**best_cfg, "score_weights": w}
        sc = evaluate_train_val(arr, c, splits)["score"]
        out.append({"feature": comp, "drop": round(base - sc, 4)})
    out.sort(key=lambda x: x["drop"], reverse=True)
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return out

def asset_quality(store, syms_all, best_cfg, splits, period_start, period_end):
    arr_full = prepare_from_store(store, syms_all)
    glob_full = _glob_for(arr_full, best_cfg)
    gates_cfg = {"vol_min": best_cfg["gate_vol_min"],
                 "liq_min": best_cfg["gate_liq_min"]}
    full_trades = simulate(glob_full, arr_full, best_cfg, gates_cfg,
                           period_start, period_end)[0]
    m_full = metrics(full_trades)
    total_net = sum(t["net"] for t in full_trades) or 1e-9
    contribution = {}
    for s in syms_all:
        contribution[s] = sum(t["net"] for t in full_trades if t["sym"] == s) / total_net
    rows = []
    for s in syms_all:
        subset = [x for x in syms_all if x != s]
        arr_sub = prepare_from_store(store, subset)
        glob_sub = _glob_for(arr_sub, best_cfg)
        trades_sub = simulate(glob_sub, arr_sub, best_cfg, gates_cfg,
                              period_start, period_end)[0]
        m_sub = metrics(trades_sub)
        rows.append({
            "removed": s,
            "full_Exp_bps": m_full["Exp_bps"],
            "sub_Exp_bps": m_sub["Exp_bps"],
            "delta_Exp_bps": round(m_sub["Exp_bps"] - m_full["Exp_bps"], 2),
            "full_PF": m_full["PF"], "sub_PF": m_sub["PF"],
            "full_DD": m_full["DD"], "sub_DD": m_sub["DD"],
            "contribution_pct": round(contribution[s] * 100, 1),
        })
    for r in rows:
        if r["delta_Exp_bps"] > 0.5:
            r["class"] = "weakening"
        elif r["delta_Exp_bps"] < -0.5:
            r["class"] = "strengthening"
        else:
            r["class"] = "neutral"
    return {"full": m_full, "rows": rows}

# ══════════════════════════════════════════════════════════════════════════
# ESTUDIOS PROTOCOLO Ω (NUEVOS v6)
# ══════════════════════════════════════════════════════════════════════════
def tp_sweep_study(arr, base_cfg, splits, glob, gates_cfg,
                   tp_values=(1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)):
    """Superficie completa de TP. NO optimiza — describe."""
    out = []
    for tp in tp_values:
        cfg = {**base_cfg, "tp_atr": tp}
        trades = simulate(glob, arr, cfg, gates_cfg,
                          splits["val_end"], splits["test_end"])[0]
        m = metrics(trades)
        cap = capital_preservation_metrics(trades)
        out.append({
            "tp_atr": tp, "N": m["N"], "PF": m["PF"],
            "WR": m["WR_all"], "Exp_bps": m["Exp_bps"],
            "DD": m["DD"], "Stab": m["Stab"],
            "Neutral_WR": cap["Neutral_Win_Rate"],
            "Capital_Protected": cap["Capital_Protected"],
        })
    valid = [r for r in out if r["N"] >= 10]
    if valid:
        best = max(valid, key=lambda r: r["Exp_bps"])
        for r in out:
            r["is_best_exp"] = (r is best)
    return out

def be_pct_study(arr, base_cfg, splits, glob, gates_cfg,
                 be_pcts=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)):
    """BE trigger en % de precio. Nota: usa aproximación be_atr = be_pct / 0.10.
    (ATR 1m ≈ 0.10% del precio → factor de conversión). Limitación documentada."""
    out = []
    for be_pct in be_pcts:
        be_atr_equiv = be_pct / 0.10 if be_pct > 0 else 0.0
        cfg = {**base_cfg, "be_atr": be_atr_equiv}
        trades = simulate(glob, arr, cfg, gates_cfg,
                          splits["val_end"], splits["test_end"])[0]
        m = metrics(trades)
        cap = capital_preservation_metrics(trades)
        out.append({
            "be_pct_approx": be_pct,
            "be_atr_used": be_atr_equiv,
            "N": m["N"], "PF": m["PF"], "WR_all": m["WR_all"],
            "Exp_bps": m["Exp_bps"], "DD": m["DD"],
            "BE_rate": m["BE_rate"],
            "Neutral_WR": cap["Neutral_Win_Rate"],
            "Capital_Protected": cap["Capital_Protected"],
            "Neutralized_Ops": cap["Neutralized_Ops"],
        })
    return out

def high_leverage_survival(trades, leverages=(5, 10, 20, 30, 40, 50),
                           risk_per_trade=0.01, initial_capital=10000.0,
                           maintenance_margin=0.10):
    """Supervivencia con distintos niveles de leverage.
    Ruina proxy = equity < initial * max(0.05, 1 - maintenance*2*lev/10)."""
    if not trades:
        return {"leverages": [], "note": "sin trades"}
    net = np.array([t["net"] for t in trades])
    sl_frac = np.array([abs(t["entry"] - t["sl"]) / t["entry"]
                        if t["entry"] > 0 else 0 for t in trades])
    max_consec = 0; cur = 0
    for x in net:
        if x < 0:
            cur += 1; max_consec = max(max_consec, cur)
        else:
            cur = 0
    results = []
    for lev in leverages:
        capital = initial_capital
        eq = [capital]
        ruined = False
        ruin_bar = None
        for i, (x, sf) in enumerate(zip(net, sl_frac)):
            if sf <= 0:
                continue
            size = min(capital * risk_per_trade / sf, capital * lev)
            pnl = size * x
            capital += pnl
            eq.append(capital)
            maint_threshold = initial_capital * max(0.05, 1 - maintenance_margin * 2 * lev / 10)
            if capital < maint_threshold:
                ruined = True; ruin_bar = i
                break
        peak = max(eq) if eq else initial_capital
        dd_pct = (min(eq) / peak - 1) * 100 if eq else 0.0
        results.append({
            "leverage": lev,
            "final_equity": round(capital, 2),
            "return_pct": round((capital / initial_capital - 1) * 100, 2),
            "max_dd_pct": round(dd_pct, 2),
            "ruined": ruined,
            "ruin_at_trade": ruin_bar,
            "max_consec_losses": max_consec,
            "survived": not ruined,
        })
    return {
        "leverages": results,
        "max_consec_losses_observed": max_consec,
        "note": "ruina proxy; no modela funding rates",
    }

def _simulate_with_rank(glob, arr, cfg, gates_cfg, bar_start, bar_end, entry_rank):
    """simulate() pero toma rank-N (1-based) del score en lugar del top-1."""
    n_a, n_b = glob.shape
    th = cfg["threshold"]; mm = cfg["margin_min"]; et = cfg["entry_type"]
    dir_ = cfg.get("direction", "short")
    sl_m = cfg["sl_atr"]; tp_m = cfg["tp_atr"]
    be_m = cfg["be_atr"]; trail = cfg.get("trail", "none")
    hz = cfg["horizon"]
    cost = cfg["cost_bps"] / 10000.0
    mw = cfg.get("max_wait", MAX_WAIT_BARS)
    close = arr["close"]; high = arr["high"]; low = arr["low"]
    atr_ = arr["atr"]; ts = arr["ts"]; syms = arr["syms"]
    gates = arr.get("gates"); regimes = arr.get("regimes")
    adx_arr = arr.get("adx")
    G = 100.0 - glob if dir_ == "long" else glob
    rank_idx = max(0, entry_rank - 1)
    trades = []
    pend = None; pos = None
    sid = 0
    for i in range(bar_start, bar_end):
        if pos is not None:
            si = pos["si"]; e = pos["entry"]; ea = pos["atr"]
            hi = high[si, i]; lo = low[si, i]
            fav = (e - lo) / e if dir_ == "short" else (hi - e) / e
            adv = (hi - e) / e if dir_ == "short" else (e - lo) / e
            pos["mfe"] = max(pos["mfe"], fav)
            pos["mae"] = max(pos["mae"], adv)
            be = pos["be"]
            if be_m > 0 and be is None:
                if dir_ == "short" and (e - lo) >= be_m * ea: be = e
                elif dir_ == "long" and (hi - e) >= be_m * ea: be = e
            cs = pos["sl"]
            if be is not None:
                cs = min(cs, be) if dir_ == "short" else max(cs, be)
            tl = pos["trail"]
            if trail != "none" and (trail == "immediate" or be is not None):
                if dir_ == "short":
                    nt = lo + sl_m * ea; tl = nt if tl is None else min(tl, nt)
                else:
                    nt = hi - sl_m * ea; tl = nt if tl is None else max(tl, nt)
            if tl is not None:
                cs = min(cs, tl) if dir_ == "short" else max(cs, tl)
            pos["be"] = be; pos["trail"] = tl
            ep = None; rn = None
            if dir_ == "short":
                if hi >= cs: ep = cs; rn = "SL"
                elif lo <= pos["tp"]: ep = pos["tp"]; rn = "TP"
            else:
                if lo <= cs: ep = cs; rn = "SL"
                elif hi >= pos["tp"]: ep = pos["tp"]; rn = "TP"
            if ep is None and (i - pos["T2"]) >= hz:
                ep = close[si, i]; rn = "TIME"
            if ep is not None:
                gr = (e - ep) / e if dir_ == "short" else (ep - e) / e
                net = gr - cost
                cls = "WIN" if net > cost * 0.5 else ("BE" if abs(gr) <= cost else "LOSS")
                mfe = pos["mfe"]
                cap_pct = (max(0.0, gr) / mfe * 100.0) if mfe > 0 else 0.0
                eff_pct = (gr / mfe * 100.0) if mfe > 0 else 0.0
                left_esc = mfe - max(0.0, gr)
                trades.append({
                    "sym": syms[si], "dir": dir_, "rank_used": entry_rank,
                    "T0": int(ts[pos["T0"]]), "T2": int(ts[pos["T2"]]),
                    "exit": int(ts[i]), "bars": i - pos["T2"],
                    "entry": float(e), "exit_px": float(ep),
                    "sl": float(pos["sl"]), "tp": float(pos["tp"]),
                    "gross": float(gr), "net": float(net),
                    "cls": cls, "reason": rn,
                    "score": pos["score"], "margin": pos["margin"],
                    "regime": pos["regime"],
                    "mfe": float(pos["mfe"]), "mae": float(pos["mae"]),
                    "mfe_pct": float(pos["mfe"] * 100),
                    "mae_pct": float(pos["mae"] * 100),
                    "mfe_bar": None, "mae_bar": None,
                    "mfe_before_mae": False,
                    "time_to_mfe": None, "time_to_mae": None,
                    "be_bar": None, "trail_bar": None,
                    "bars_to_be": None, "bars_to_trail": None,
                    "capture_pct": float(cap_pct),
                    "efficiency_pct": float(eff_pct),
                    "left_escape": float(left_esc),
                    "threshold_hits": {}, "signal_id": pos["signal_id"],
                    "bars_signal_to_entry": pos["T2"] - pos["T0"],
                    "bars_signal_to_confirm": None,
                    "bars_confirm_to_entry": None,
                    "adx_entry": float(adx_arr[si, pos["T2"]])
                                 if adx_arr is not None and np.isfinite(adx_arr[si, pos["T2"]])
                                 else float("nan"),
                })
                pos = None
            continue
        if pend is not None:
            si = pend["si"]; T0 = pend["T0"]
            sc = G[:, i]
            if not np.any(np.isfinite(sc)):
                pend = None; continue
            srt = np.argsort(-sc)
            if len(srt) <= rank_idx:
                pend = None; continue
            ti = int(srt[rank_idx]); ts_ = float(sc[ti])
            if i - T0 > mw:
                pend = None; continue
            if pend["T1"] is None:
                si2 = int(srt[min(rank_idx + 1, len(srt) - 1)])
                mg_ = ts_ - float(sc[si2])
                if ti == si and mg_ >= mm:
                    pend["T1"] = i; pend["margin"] = mg_
            ent = False
            if et == "immediate":
                ent = pend["T1"] is not None
            elif et == "confirm":
                if pend["T1"] is not None and i > pend["T1"]:
                    if ti == si and ts_ >= th: ent = True
                    else: pend = None; continue
            elif et == "breakout":
                if pend["T1"] is not None and i > pend["T1"]:
                    if ti == si and ts_ >= th - 5:
                        if dir_ == "short":
                            ent = close[si, i] < low[si, T0:i].min()
                        else:
                            ent = close[si, i] > high[si, T0:i].max()
            if ent:
                if gates is not None:
                    gv = gates["volatility"][si, i]
                    gl = gates["liquidity"][si, i]
                    if gv < gates_cfg["vol_min"] or gl < gates_cfg["liq_min"]:
                        pend = None; continue
                e = close[si, i]; ea = atr_[si, i]
                if np.isfinite(ea) and ea > 0 and np.isfinite(e):
                    if dir_ == "short":
                        sl_p = float(e + sl_m * ea)
                        tp_p = float(e - tp_m * ea)
                    else:
                        sl_p = float(e - sl_m * ea)
                        tp_p = float(e + tp_m * ea)
                    rmask = {}
                    if regimes is not None:
                        for rk in REGIMES:
                            rmask[rk] = int(regimes[rk][si, i])
                    pos = {
                        "si": si, "T0": T0, "T2": i,
                        "entry": float(e), "atr": float(ea),
                        "sl": sl_p, "tp": tp_p, "be": None, "trail": None,
                        "mfe": 0.0, "mae": 0.0,
                        "score": float(sc[si]), "margin": float(pend["margin"]),
                        "regime": rmask, "signal_id": sid,
                    }
                    sid += 1
                    pend = None
            continue
        sc = G[:, i]
        if not np.any(np.isfinite(sc)):
            continue
        srt = np.argsort(-sc)
        if len(srt) <= rank_idx:
            continue
        ti = int(srt[rank_idx]); ts_ = float(sc[ti])
        if ts_ < th:
            continue
        si2 = int(srt[min(rank_idx + 1, len(srt) - 1)])
        mg_now = ts_ - float(sc[si2])
        if mg_now >= mm:
            pend = {"T0": i, "T1": i, "si": ti, "margin": mg_now, "id": sid}
        else:
            pend = {"T0": i, "T1": None, "si": ti, "margin": None, "id": sid}
        sid += 1
    return trades

def asset_selection_study(arr, base_cfg, splits, glob, gates_cfg):
    """¿El top-1 es realmente el mejor? Compara rank 1 vs 2 vs 3."""
    out = {}
    for rank in [1, 2, 3]:
        trades = _simulate_with_rank(glob, arr, base_cfg, gates_cfg,
                                     splits["val_end"], splits["test_end"], rank)
        m = metrics(trades)
        cap = capital_preservation_metrics(trades)
        out[f"rank_{rank}"] = {
            "N": m["N"], "PF": m["PF"], "WR": m["WR_all"],
            "Exp_bps": m["Exp_bps"], "DD": m["DD"],
            "Neutral_WR": cap["Neutral_Win_Rate"],
            "Capital_Protected": cap["Capital_Protected"],
        }
    # Verdict
    e1 = out["rank_1"]["Exp_bps"]
    e2 = out["rank_2"]["Exp_bps"]
    e3 = out["rank_3"]["Exp_bps"]
    if e1 > e2 > e3:
        out["verdict"] = "top1_superior (ranking efectivo)"
    elif e1 > e2:
        out["verdict"] = "top1_superior_a_2, similar_a_3"
    else:
        out["verdict"] = "ranking NO efectivo (2º puede ser mejor que 1º)"
    return out

def adx_surface_study(trades):
    """Análisis de ADX entry por bins densos y dirección."""
    if not trades:
        return {"note": "sin trades"}
    has_adx = all("adx_entry" in t for t in trades) and \
              all(np.isfinite(t.get("adx_entry", np.nan))
                  for t in trades[:min(20, len(trades))])
    if not has_adx:
        return {"note": "adx_entry no presente; requiere re-simular con adx en arr",
                "action": "ver prepare_from_store() — requiere store[s]['adx']"}
    adx_v = np.array([t["adx_entry"] for t in trades])
    net = np.array([t["net"] for t in trades]) * 10000
    bins = [(10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 50), (50, 100)]
    out = {"per_direction": {}, "global": {}}
    for d in ["short", "long"]:
        mask = np.array([t["dir"] == d for t in trades])
        if mask.sum() < 5:
            continue
        out["per_direction"][d] = {}
        for lo, hi in bins:
            m = mask & (adx_v >= lo) & (adx_v < hi)
            if m.sum() < 5:
                continue
            p = net[m] / 10000.0
            gp = p[p > 0].sum() if (p > 0).any() else 0
            gl = -p[p < 0].sum() if (p < 0).any() else 0
            out["per_direction"][d][f"{lo}-{hi}"] = {
                "N": int(m.sum()),
                "Exp_bps": round(float(net[m].mean()), 2),
                "PF": round(float(gp / gl), 2) if gl > 0 else "inf",
                "WR": round(float(100 * (p > 0).mean()), 1),
            }
    for lo, hi in bins:
        m = (adx_v >= lo) & (adx_v < hi)
        if m.sum() < 5:
            continue
        p = net[m] / 10000.0
        gp = p[p > 0].sum() if (p > 0).any() else 0
        gl = -p[p < 0].sum() if (p < 0).any() else 0
        out["global"][f"{lo}-{hi}"] = {
            "N": int(m.sum()),
            "Exp_bps": round(float(net[m].mean()), 2),
            "PF": round(float(gp / gl), 2) if gl > 0 else "inf",
            "WR": round(float(100 * (p > 0).mean()), 1),
        }
    return out

# ══════════════════════════════════════════════════════════════════════════
# AUDITORIA
# ══════════════════════════════════════════════════════════════════════════
def run_audit(data, arr, best_cfg, splits, test_metrics, perm, dsr, n_trials):
    checks = {}
    checks["leakage"] = audit_leakage(arr, splits, best_cfg)
    checks["lookahead"] = lookahead_test(data)

    glob = _glob_for(arr, best_cfg)
    gates_cfg = {"vol_min": best_cfg["gate_vol_min"],
                 "liq_min": best_cfg["gate_liq_min"]}
    trades_next, _ = simulate(glob, arr, best_cfg, gates_cfg,
                              splits["val_end"], splits["test_end"],
                              entry_execution="next_open")
    m_next = metrics(trades_next)
    delta_exp = m_next["Exp_bps"] - test_metrics["Exp_bps"]
    checks["execution_bias"] = {
        "close_exp_bps": test_metrics["Exp_bps"],
        "next_open_exp_bps": m_next["Exp_bps"],
        "delta_bps": round(delta_exp, 2),
        "present": abs(delta_exp) > 1.0,
    }
    bonferroni_p = min(1.0, perm.get("p_value", 1) * n_trials)
    checks["selection_bias"] = {
        "n_trials": n_trials, "dsr": round(dsr, 4),
        "perm_p": perm.get("p_value"),
        "bonferroni_p": round(bonferroni_p, 4),
        "present": bonferroni_p > 0.10,
    }
    is_trades = simulate(glob, arr, best_cfg, gates_cfg,
                         splits["warmup"], splits["train_end"])[0]
    is_m = metrics(is_trades)
    ratio = (is_m["Exp_bps"] - test_metrics["Exp_bps"]) / max(abs(is_m["Exp_bps"]), 0.1)
    checks["overfitting"] = {
        "is_exp_bps": is_m["Exp_bps"],
        "oos_exp_bps": test_metrics["Exp_bps"],
        "ratio": round(ratio, 3),
        "present": ratio > 0.5,
    }
    checks["survivorship_bias"] = {
        "present": True,
        "note": "Universe = current symbols only; delisted assets not included.",
    }
    checks["p_hacking"] = {
        "n_trials": n_trials,
        "bonferroni_p": round(bonferroni_p, 4),
        "present": bonferroni_p > 0.10,
    }
    checks["multiple_testing"] = {
        "n_trials": n_trials, "dsr": round(dsr, 4),
        "present": dsr <= 0,
    }
    return checks

# ══════════════════════════════════════════════════════════════════════════
# INFORMES (legacy CSV, opcional con FULL=1)
# ══════════════════════════════════════════════════════════════════════════
def fmt_pf(pf):
    if pf == "inf":
        return "inf (sin perdidas)"
    return str(pf)

def write_report(path, R):
    L = []
    def w(s=""): L.append(s)
    def blk(t): w("=" * 78); w(t.center(78)); w("=" * 78)

    blk("BACKTESTER INTELIGENTE OMEGA — v6 PROTOCOLO Ω")
    w(f"Generado: {datetime.now(timezone.utc).isoformat()}")
    w(f"Hash datos: {R['training_hash']}")
    if R.get("is_fallback"):
        w("")
        w("⚠️  USANDO FALLBACK CONFIG — NO APRENDIDA")
        w(f"   Motivo: {R.get('fallback_reason', 'unknown')}")
    w()

    w("## 0) CATEGORIAS DE AFIRMACION")
    w("  [MEDIDO]    resultado numerico de una ejecucion real.")
    w("  [INFERIDO]  consecuencia logica de los resultados.")
    w("  [HIPOTESIS] pendiente de validacion.")
    w()

    w("## 1) CONFIGURACION")
    for k, v in SIM_CONFIG.items():
        w(f"  {k:22s} = {v}")
    w(f"  cost_bps total = {total_cost_bps()}")
    w(f"  THRESHOLDS_PCT: {len(THRESHOLDS_PCT)} valores ({THRESHOLDS_PCT[0]}..{THRESHOLDS_PCT[-1]})")
    w()

    w("## 2) SPLIT")
    sp = R["split"]
    w(f"  IS  : [{sp['warmup']},{sp['train_end']})  bars={sp['train_end']-sp['warmup']}")
    w(f"  VAL : [{sp['train_end']},{sp['val_end']})   bars={sp['val_end']-sp['train_end']}")
    w(f"  OOS : [{sp['val_end']},{sp['test_end']})    bars={sp['test_end']-sp['val_end']}")
    w()

    w("## 3) PARAMETROS GLOBALES")
    for k in ["threshold", "margin_min", "horizon", "k_sep",
              "gate_vol_min", "gate_liq_min", "entry_type", "direction",
              "sl_atr", "tp_atr", "be_atr", "trail", "cooldown"]:
        w(f"  {k:15s} = {R['best_cfg'].get(k)}")
    w(f"  score_weights  : {R['best_cfg']['score_weights']}")
    w(f"  global_weights : {R['best_cfg']['global_weights']}")
    w()

    w("## 4) METRICAS GLOBALES OOS [MEDIDO]")
    m = R["test_metrics"]
    for k in ["N", "WR_all", "WR_ex_BE", "PF", "Exp_bps", "DD", "Sharpe",
              "Sortino", "Calmar", "SQN", "Kelly", "Profit_bps", "Loss_bps",
              "CAGR_pct", "Bars", "MFE_bps", "MAE_bps",
              "Capture_pct", "Efficiency_pct", "Left_escape_bps",
              "Dollar_final", "Dollar_profit", "Dollar_return_pct",
              "Dollar_max_dd_pct", "stability_index"]:
        w(f"  {k:18s} = {m.get(k)}")
    w()

    w("## 5) CAPITAL PRESERVATION METRICS [MEDIDO]")
    cap = R.get("capital_preservation_global", {})
    for k, v in cap.items():
        w(f"  {k:28s} = {v}")
    w()

    w("## 6) VALIDACION")
    for f in R["wf"]:
        t = f["test"]
        w(f"  Fold {f['fold']}: N={t['N']:>3} PF={fmt_pf(t['PF']):>12} "
          f"Exp={t['Exp_bps']:+.2f}bps")
    p = R["perm"]; b = R["boot"]
    w(f"  Perm: real_PF={p.get('real_pf')} p={p.get('p_value')} n={p.get('n_iter')}")
    w(f"  Boot: PF p5/p50/p95 = {b.get('pf_p5')}/{b.get('pf_p50')}/{b.get('pf_p95')}")
    w(f"  DSR : {R['dsr']:.4f}")
    w()

    w("## 7) POR ACTIVO [MEDIDO]")
    for r in R["per_asset"]:
        w(f"  {r['rank']:>2} {r['asset']:7s} N={r['N']:>3} WR={r['WR_all']:>5.1f} "
          f"PF={fmt_pf(r['PF']):>8s} Exp={r['Exp_bps']:+.2f} DD={r['DD']:.2f}")
    w()

    w("## 8) POR DIRECCION [MEDIDO]")
    for d, x in R["per_direction"].items():
        w(f"  {d:6s}: N={x['N']:>3} PF={fmt_pf(x['PF']):>12} WR={x['WR_all']:.1f}% "
          f"Exp={x['Exp_bps']:+.2f}bps")
    w()

    w("## 9) TP SWEEP [MEDIDO]")
    for r in R.get("tp_sweep", []):
        best = " ⭐" if r.get("is_best_exp") else ""
        w(f"  tp_atr={r['tp_atr']:.2f} N={r['N']:>3} PF={fmt_pf(r['PF']):>8} "
          f"WR={r['WR']:.1f}% Exp={r['Exp_bps']:+.2f}bps{best}")
    w()

    w("## 10) BE EN % [MEDIDO]")
    for r in R.get("be_pct_study", []):
        w(f"  BE~{r['be_pct_approx']:.2f}% (atr={r['be_atr_used']:.2f}) "
          f"N={r['N']:>3} PF={fmt_pf(r['PF']):>8} WR={r['WR_all']:.1f}% "
          f"Exp={r['Exp_bps']:+.2f}bps BE_rate={r['BE_rate']}%")
    w()

    w("## 11) HIGH LEVERAGE SURVIVAL [MEDIDO]")
    lev = R.get("high_leverage_survival", {})
    for r in lev.get("leverages", []):
        w(f"  {r['leverage']:>2}x  final={r['final_equity']:.2f}  "
          f"ret={r['return_pct']:+.2f}%  dd={r['max_dd_pct']:.2f}%  "
          f"survived={r['survived']}  ruin_trade={r['ruin_at_trade']}")
    w(f"  max_consec_losses_observed = {lev.get('max_consec_losses_observed')}")
    w()

    w("## 12) ASSET SELECTION [MEDIDO]")
    sel = R.get("asset_selection", {})
    for k in ["rank_1", "rank_2", "rank_3"]:
        if k in sel:
            x = sel[k]
            w(f"  {k}: N={x['N']} PF={fmt_pf(x['PF'])} WR={x['WR']}% "
              f"Exp={x['Exp_bps']:+.2f}bps")
    w(f"  verdict = {sel.get('verdict', 'N/A')}")
    w()

    w("## 13) ADX SURFACE [MEDIDO]")
    adx_s = R.get("adx_surface", {})
    if adx_s.get("note"):
        w(f"  {adx_s['note']}")
    else:
        for k, v in adx_s.get("global", {}).items():
            w(f"  global {k}: N={v['N']} PF={fmt_pf(v['PF'])} Exp={v['Exp_bps']:+.2f}")
        for d, dd in adx_s.get("per_direction", {}).items():
            for k, v in dd.items():
                w(f"  {d} {k}: N={v['N']} PF={fmt_pf(v['PF'])} Exp={v['Exp_bps']:+.2f}")
    w()

    w("## 14) MFE / MAE [MEDIDO]")
    mm = R["mfe_mae"]
    if mm:
        w(f"  MFE global: {mm['global_mfe']}")
        w(f"  MAE global: {mm['global_mae']}")
        w(f"  MFE antes MAE: {mm['mfe_before_mae']}  |  MAE antes MFE: {mm['mae_before_mfe']}")
        w(f"  ratio MAE/MFE medio: {mm['ratio_mean']}")
        w("  Thresholds (dense):")
        for th in mm["thresholds"]:
            w(f"    +{th['threshold_pct']:.2f}% : {th['pct']:>5.1f}% (N={th['n_hit']})")
    w()

    w("## 15) CAPTURA [MEDIDO]")
    cap_s = R["capture"]
    if cap_s.get("global"):
        g = cap_s["global"]
        w(f"  Global: capture={g['capture_pct']}%  efficiency={g['efficiency_pct']}%  "
          f"left={g['left_escape_bps']}bps")
    w()

    w("## 16) DURACION [MEDIDO]")
    d = R["duration"]
    if d:
        w(f"  Todas: {d.get('all')}")
        w(f"  Ganadoras: {d.get('winners')}")
        w(f"  Perdedoras: {d.get('losers')}")
        w(f"  Duracion ideal: {d.get('ideal_bucket')}")
    w()

    w("## 17) ACTIVACION Y VIDA DE SEÑAL [MEDIDO]")
    a = R["activation"]
    if a:
        w(f"  T0->T2: {a.get('T0_to_T2')}")
        w(f"  lifetime: {a.get('lifetime', {}).get('all')}")
    w()

    w("## 18) POR HORA / DIA / MINUTO / SCORE [MEDIDO]")
    for h, x in R["per_hour"].items():
        w(f"  {h} N={x['N']} Exp={x['Exp_bps']:+.2f} WR={x['WR']:.1f}%")
    for d_, x in R["per_day"].items():
        w(f"  {d_}: N={x['N']} Exp={x['Exp_bps']:+.2f}")
    for mk, x in R.get("per_minute", {}).items():
        w(f"  {mk} N={x['N']} Exp={x['Exp_bps']:+.2f} WR={x['WR']:.1f}%")
    for sk, x in R.get("per_score_bucket", {}).items():
        w(f"  score {sk}: N={x['N']} PF={fmt_pf(x['PF'])} Exp={x['Exp_bps']:+.2f}")
    w()

    w("## 19) CALIDAD DE ACTIVO (leave-one-out)")
    aq = R["asset_quality"]
    w(f"  Full: Exp={aq['full']['Exp_bps']:+.2f} PF={fmt_pf(aq['full']['PF'])}")
    for r in aq["rows"]:
        w(f"  Quitar {r['removed']:6s} -> dExp={r['delta_Exp_bps']:+.2f} [{r['class']}]")
    w()

    w("## 20) AUDITORIA")
    au = R["audit"]
    w(f"  leakage all_pass = {au['leakage']['all_pass']}")
    w(f"  execution_bias present = {au['execution_bias']['present']}")
    w(f"  selection_bias present = {au['selection_bias']['present']}")
    w(f"  overfitting present = {au['overfitting']['present']}")
    w(f"  p_hacking present = {au['p_hacking']['present']}")
    w(f"  multiple_testing present = {au['multiple_testing']['present']}")
    w()

    w("## 21) CONCLUSION")
    ready = (m["N"] >= 15 and m["Exp_bps"] > 0 and
             (m["PF"] == "inf" or m["PF"] > 1.0) and
             p.get("p_value", 1) < 0.10 and b.get("pf_p5", 0) > 1.0)
    w(f"  deploy_ready = {ready}")
    w(f"  N={m['N']} Exp={m['Exp_bps']} PF={fmt_pf(m['PF'])}")
    w(f"  perm_p={p.get('p_value')} boot_p5={b.get('pf_p5')}")
    blk("FIN")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

def build_single_report(R):
    """Aplana TODO en un dict jerárquico. Serializa a report_full.json."""
    trades = R.get("test_trades", [])
    trades_digest = []
    for t in trades[:2000]:  # cap para no explotar JSON
        trades_digest.append({
            "sym": t["sym"], "dir": t["dir"],
            "T0": t["T0"], "T2": t["T2"], "exit": t["exit"],
            "entry": round(t["entry"], 6), "exit_px": round(t["exit_px"], 6),
            "net_bps": round(t["net"] * 10000, 2),
            "mfe_pct": round(t["mfe_pct"], 3),
            "mae_pct": round(t["mae_pct"], 3),
            "bars": t["bars"], "reason": t["reason"],
            "cls": t["cls"], "score": round(t["score"], 2),
            "regime": [k for k, v in t.get("regime", {}).items() if v == 1],
            "adx_entry": round(t["adx_entry"], 2)
                         if "adx_entry" in t and np.isfinite(t["adx_entry"])
                         else None,
        })
    def _clean(x):
        if isinstance(x, dict):
            return {str(k): _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return float(x) if isinstance(x, np.floating) else int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        return x
    report = _clean({
        "version": "v6_protocol_omega",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_hash": R.get("training_hash"),
        "config": {
            "SIM_CONFIG": SIM_CONFIG,
            "cost_bps_total": total_cost_bps(),
            "MIN_N_VAL": MIN_N_VAL,
            "MIN_N_TRAIN": MIN_N_TRAIN,
            "THRESHOLDS_PCT_dense": THRESHOLDS_PCT,
            "FORCE_DIRECTION": R.get("force_direction"),
            "ZERO_COST": R.get("zero_cost"),
        },
        "split": R.get("split"),
        "best_cfg": R.get("best_cfg"),
        "test_metrics": R.get("test_metrics"),
        "capital_preservation_global": capital_preservation_metrics(trades) if trades else {},
        "validation": {
            "wf": R.get("wf"), "perm": R.get("perm"),
            "boot": R.get("boot"), "dsr": R.get("dsr"),
        },
        "per_asset": R.get("per_asset"),
        "per_direction": R.get("per_direction"),
        "per_day": R.get("per_day"),
        "per_hour": R.get("per_hour"),
        "per_minute": R.get("per_minute"),
        "per_score_bucket": R.get("per_score_bucket"),
        "combined": R.get("combined"),
        "mfe_mae": R.get("mfe_mae"),
        "tp_study": R.get("tp_study"),
        "tp_sweep": R.get("tp_sweep"),
        "sl_study": R.get("sl_study"),
        "be_study": R.get("be_study"),
        "be_pct_study": R.get("be_pct_study"),
        "duration": R.get("duration"),
        "activation": R.get("activation"),
        "capture": R.get("capture"),
        "regime": R.get("regime"),
        "asset_quality": R.get("asset_quality"),
        "asset_selection": R.get("asset_selection"),
        "high_leverage_survival": R.get("high_leverage_survival"),
        "adx_surface": R.get("adx_surface"),
        "param_sens": R.get("param_sens"),
        "feature_imp": R.get("feature_imp"),
        "audit": R.get("audit"),
        "is_fallback": R.get("is_fallback"),
        "fallback_reason": R.get("fallback_reason"),
        "trades_digest": trades_digest,
        "trades_count": len(trades),
        "category_legend": {
            "MEDIDO": "resultado numérico de una ejecución real",
            "INFERIDO": "consecuencia lógica de los resultados",
            "HIPOTESIS": "pendiente de validación",
        },
    })
    return report

def write_csvs(R):
    def save(name, rows):
        if not rows:
            return
        p = os.path.join(OUT_DIR, name)
        try:
            pd.DataFrame(rows).to_csv(p, index=False)
        except Exception:
            pass

    if R["test_trades"]:
        cols = ["sym", "dir", "T0", "T1", "T2", "exit", "bars",
                "bars_signal_to_entry", "bars_signal_to_confirm",
                "bars_confirm_to_entry", "entry", "exit_px", "sl", "tp",
                "gross", "net", "cls", "reason", "score", "margin",
                "mfe_pct", "mae_pct", "mfe_bar", "mae_bar",
                "mfe_before_mae", "time_to_mfe", "time_to_mae",
                "be_bar", "trail_bar", "bars_to_be", "bars_to_trail",
                "capture_pct", "efficiency_pct", "left_escape", "adx_entry"]
        rows = [{k: t.get(k) for k in cols} for t in R["test_trades"]]
        save("trades.csv", rows)
    save("per_asset.csv", R["per_asset"])
    save("per_direction.csv", [{"direction": d, **x}
                               for d, x in R["per_direction"].items()])
    save("per_day.csv", [{"day": d, **x} for d, x in R["per_day"].items()])
    save("per_hour.csv", [{"hour": h, **x} for h, x in R["per_hour"].items()])
    save("per_minute.csv", [{"minute": m, **x}
                            for m, x in R["per_minute"].items()])
    save("per_score_bucket.csv", [{"bucket": b, **x}
                                  for b, x in R["per_score_bucket"].items()])
    for name, rows in R["combined"].items():
        save(f"combined_{name}.csv", rows)
    if R["mfe_mae"].get("global_mfe"):
        save("mfe_mae.csv",
             [{"metric": "global_mfe", **R["mfe_mae"]["global_mfe"]},
              {"metric": "global_mae", **R["mfe_mae"]["global_mae"]}])
    if R["tp_study"]:
        save("tp_study.csv", [{"key": k, **(v or {})}
                              for k, v in R["tp_study"].items()])
    save("tp_sweep.csv", R["tp_sweep"])
    save("sl_study.csv", R["sl_study"])
    if R["be_study"]["variants"]:
        save("be_study.csv", [{"variant": k, **v}
                              for k, v in R["be_study"]["variants"].items()])
    save("be_pct_study.csv", R["be_pct_study"])
    if R["duration"]:
        save("duration.csv", [{"metric": k, **(v or {})}
                              for k, v in R["duration"].items()
                              if isinstance(v, dict)])
    if R["activation"]:
        save("activation.csv", [{"metric": k, **(v or {})}
                                for k, v in R["activation"].items()
                                if isinstance(v, dict) and k != "per_asset"])
        lt = R["activation"].get("lifetime", {})
        if lt:
            save("signal_lifetime.csv",
                 [{"outcome": k, **(v or {})}
                  for k, v in lt.items() if isinstance(v, dict)])
    if R["capture"]:
        save("capture.csv", [{"key": k, **(v or {})}
                             for k, v in R["capture"].items()])
    save("stability.csv", [{"asset": r["asset"],
                            "stability": r["stability_index"]}
                           for r in R["per_asset"]])
    save("asset_quality.csv", R["asset_quality"]["rows"])
    save("asset_selection.csv",
         [{"rank": k, **v} for k, v in R["asset_selection"].items()
          if isinstance(v, dict)])
    save("high_leverage_survival.csv",
         R["high_leverage_survival"].get("leverages", []))
    if not R.get("adx_surface", {}).get("note"):
        save("adx_surface.csv",
             [{"bin": k, **v} for k, v in R["adx_surface"].get("global", {}).items()])
    save("regime.csv", [{"regime": k, **v}
                        for k, v in R["regime"]["per_regime"].items()
                        if isinstance(v, dict)])
    save("parameter_sensitivity.csv", R["param_sens"]["details"])
    save("feature_importance.csv", R["feature_imp"])

    with open(os.path.join(OUT_DIR, "audit.json"), "w") as f:
        json.dump(R["audit"], f, indent=2, default=str)

# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def self_test():
    print("Self-test (v6 protocolo Ω)...")
    np.random.seed(42)
    t0 = pd.Timestamp("2026-12-09 20:00:00")
    dfs = {}
    for sym, seed in [("BTC", 1), ("ETH", 2), ("SOL", 3), ("XRP", 4)]:
        rng = np.random.default_rng(seed)
        base = 100 + np.cumsum(rng.standard_normal(600) * 0.3)
        dfs[sym] = pd.DataFrame({
            "timestamp": pd.date_range(t0, periods=600, freq="1min"),
            "open": base + rng.standard_normal(600) * 0.05,
            "high": base + np.abs(rng.standard_normal(600) * 0.5),
            "low": base - np.abs(rng.standard_normal(600) * 0.5),
            "close": base,
            "volume": np.abs(rng.standard_normal(600) * 1000) + 500,
        })
    arr = prepare(dfs)
    # Check ts in ms
    ts_min = int(arr["ts"].min()); ts_max = int(arr["ts"].max())
    assert 1_000_000_000_000 < ts_min < 9_999_999_999_999
    assert 1_000_000_000_000 < ts_max < 9_999_999_999_999
    _ = datetime.fromtimestamp(ts_max / 1000, tz=timezone.utc)
    # Check adx in arr
    assert "adx" in arr, "adx missing from arr"
    sc, gt, raw = compute_features(dfs["BTC"])
    assert "momentum" in sc and "atr" in raw
    # Simulate
    cfg = sample_cfg(np.random.default_rng(42))
    glob = _glob_for(arr, cfg)
    trades, log_ = simulate(glob, arr, cfg,
                            {"vol_min": 0.5, "liq_min": 0.3},
                            WARMUP_BARS, arr["n_bars"])
    assert isinstance(trades, list) and isinstance(log_, list)
    # Check adx_entry on trades
    if trades:
        assert "adx_entry" in trades[0], "adx_entry missing in trade"
        _ = per_hour_stats(trades)
        _ = per_minute_stats(trades)
        _ = per_score_bucket_stats(trades)
        _ = combined_stats(trades, ["sym", "hour"])
        _ = capital_preservation_metrics(trades)
        _ = high_leverage_survival(trades)
        _ = stability_index(trades)
        _ = adx_surface_study(trades)
    # Empty guards
    assert combined_stats([], ["sym", "hour"]) == []
    assert per_minute_stats([]) == {}
    assert per_score_bucket_stats([]) == {}
    assert capital_preservation_metrics([])["Neutralized_Ops"] == 0
    # Single report
    single = build_single_report({"training_hash": "test",
                                   "test_trades": trades,
                                   "split": {"warmup": 0, "train_end": 1,
                                              "val_end": 2, "test_end": 3},
                                   "best_cfg": cfg,
                                   "test_metrics": metrics(trades),
                                   "wf": [], "perm": {}, "boot": {},
                                   "dsr": 0.0,
                                   "per_asset": [], "per_direction": {},
                                   "per_day": {}, "per_hour": {},
                                   "per_minute": {}, "per_score_bucket": {},
                                   "combined": {}, "mfe_mae": {},
                                   "tp_study": {}, "tp_sweep": [],
                                   "sl_study": [], "be_study": {"variants": {}},
                                   "be_pct_study": [], "duration": {},
                                   "activation": {}, "capture": {},
                                   "regime": {"per_regime": {}},
                                   "asset_quality": {"full": {}, "rows": []},
                                   "asset_selection": {"rank_1": {"N": 0, "PF": 0, "WR": 0, "Exp_bps": 0, "DD": 0, "Neutral_WR": 0, "Capital_Protected": 0}},
                                   "high_leverage_survival": {"leverages": []},
                                   "adx_surface": {"global": {}},
                                   "param_sens": {"details": [], "ranking": []},
                                   "feature_imp": [],
                                   "audit": {"leakage": {"all_pass": True}},
                                   "is_fallback": False, "fallback_reason": "",
                                   "force_direction": "", "zero_cost": False})
    assert single["version"] == "v6_protocol_omega"
    assert "trades_digest" in single
    print(f"  ts ms ok · adx ok · trades={len(trades)} · single_report ok")
    print("✅ PASSED")

# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    if "--test" in sys.argv:
        self_test()
        return

    # Parse CLI flags
    force_direction = ""
    zero_cost = False
    if "--force-direction" in sys.argv:
        try:
            force_direction = sys.argv[sys.argv.index("--force-direction") + 1]
        except Exception:
            force_direction = ""
    if "--zero-cost" in sys.argv:
        zero_cost = True

    head("BACKTESTER INTELIGENTE OMEGA — v6 PROTOCOLO Ω")

    # Apply CLI overrides
    if force_direction in ("short", "long"):
        CATEG["direction"] = [force_direction]
        print(f"  🔧 --force-direction={force_direction}")
    if zero_cost:
        SIM_CONFIG["commission_bps"] = 0.0
        SIM_CONFIG["slippage_bps"] = 0.0
        SIM_CONFIG["spread_bps"] = 0.0
        print(f"  🔧 --zero-cost (todos los costos a 0)")

    t_start = time.time()
    rng = np.random.default_rng(SEED)

    print("\n[1/9] Descargando velas...")
    data = load_panel(SYMBOLS, DAYS, force=FORCE_DL)
    if data is None:
        log("Datos insuficientes (<3 activos o interseccion <1000).")
        return
    syms = sorted(data.keys())
    for s in syms:
        log(f"{s:6s}: {len(data[s]):6d} velas")
    n_bars = len(data[syms[0]])
    log(f"-> {len(syms)} activos x {n_bars} velas")

    print("\n[2/9] Features + regimenes + adx...")
    store = build_store(data)
    arr = prepare_from_store(store, syms)

    print("\n[3/9] Split IS/Val/OOS...")
    splits = auto_split(n_bars)
    if splits is None:
        log(f"Insuficientes barras ({n_bars}). Minimo ~1800.")
        return
    log(f"IS=[{splits['warmup']},{splits['train_end']}) "
        f"VAL=[{splits['train_end']},{splits['val_end']}) "
        f"OOS=[{splits['val_end']},{splits['test_end']})")

    print("\n[4/9] Optimizacion (train+val, test intacto)...")
    best_cfg, cands = optimize(arr, splits, rng)
    is_fallback = False
    fallback_reason = ""
    if best_cfg is None:
        top_scores = [round(c[0], 3) for c in cands[:5]]
        log(f"Ninguna config paso el filtro minimo (top5={top_scores}).")
        log("Usando FALLBACK CONFIG para poder producir reporte y diagnostico.")
        best_cfg = fallback_cfg()
        is_fallback = True
        fallback_reason = f"all configs rejected (top5={top_scores})"
    else:
        log(f"Best score={cands[0][0]:.4f} dir={best_cfg['direction']} "
            f"thr={best_cfg['threshold']:.1f} horizon={best_cfg['horizon']} "
            f"sl={best_cfg['sl_atr']:.2f} tp={best_cfg['tp_atr']:.2f}")
        if force_direction in ("short", "long"):
            best_cfg["direction"] = force_direction

    print("\n[5/9] Test one-shot OOS...")
    glob = _glob_for(arr, best_cfg)
    gates_cfg = {"vol_min": best_cfg["gate_vol_min"],
                 "liq_min": best_cfg["gate_liq_min"]}
    test_trades, test_log = simulate(glob, arr, best_cfg, gates_cfg,
                                     splits["val_end"], splits["test_end"])
    test_metrics = extended_metrics(test_trades, SIM_CONFIG)
    log(f"N={test_metrics['N']} PF={fmt_pf(test_metrics['PF'])} "
        f"Exp={test_metrics['Exp_bps']:+.2f}bps WR={test_metrics['WR_all']}%")

    print("\n[6/9] Validacion (WF + perm + boot + DSR)...")
    wf = wfo_anchored(arr, splits, best_cfg, rng)
    perm = permutation_test(arr, best_cfg, splits)
    boot = bootstrap_block(test_trades)
    rets = np.array([t["net"] for t in test_trades]) if test_trades else np.array([])
    n_trials = N_RANDOM + N_LOCAL + N_FOLDS * N_WFO_SAMPLES
    dsr = deflated_sharpe(rets, n_trials) if len(rets) > 0 else 0.0
    log(f"WF folds={len(wf)} Perm p={perm['p_value']} "
        f"Boot p5={boot['pf_p5']} DSR={dsr:.3f}")

    print("\n[7/9] Estudios base...")
    per_asset = per_asset_stats(test_trades, SIM_CONFIG)
    per_dir = per_direction_stats(test_trades, SIM_CONFIG)
    per_day = per_day_stats(test_trades)
    per_hour = per_hour_stats(test_trades)
    per_minute = per_minute_stats(test_trades)
    per_score_bucket = per_score_bucket_stats(test_trades)
    combined = {
        "asset_hour": combined_stats(test_trades, ["sym", "hour"]),
        "asset_day": combined_stats(test_trades, ["sym", "day"]),
        "asset_direction": combined_stats(test_trades, ["sym", "dir"]),
        "asset_regime": combined_stats(test_trades, ["sym", "regime"]),
        "hour_regime": combined_stats(test_trades, ["hour", "regime"]),
    }
    mfe_mae = mfe_mae_study(test_trades)
    tp = tp_study(test_trades)
    sl = sl_study(arr, best_cfg, splits, glob, gates_cfg)
    be = be_study(arr, best_cfg, splits, glob, gates_cfg)
    dur = duration_study(test_trades)
    act = activation_study(test_trades, test_log)
    cap = capture_study(test_trades)
    reg = regime_study(test_trades)
    aq = asset_quality(store, syms, best_cfg, splits,
                       splits["val_end"], splits["test_end"])
    psens = parameter_sensitivity(arr, best_cfg, splits)
    fimp = feature_importance(arr, best_cfg, splits)

    print("\n[7.5/9] Estudios protocolo Ω (nuevos)...")
    tp_sweep = tp_sweep_study(arr, best_cfg, splits, glob, gates_cfg)
    be_pct = be_pct_study(arr, best_cfg, splits, glob, gates_cfg)
    lev_surv = high_leverage_survival(test_trades)
    asset_sel = asset_selection_study(arr, best_cfg, splits, glob, gates_cfg)
    adx_surf = adx_surface_study(test_trades)

    print("\n[8/9] Auditoria...")
    audit = run_audit(data, arr, best_cfg, splits, test_metrics,
                      perm, dsr, n_trials)

    print("\n[9/9] Single-file JSON...")
    R = {
        "training_hash": hashlib.sha256(
            b"".join(data[s]["close"].values.tobytes() for s in syms)
        ).hexdigest()[:16],
        "split": splits, "best_cfg": best_cfg,
        "test_trades": test_trades, "test_metrics": test_metrics,
        "wf": wf, "perm": perm, "boot": boot, "dsr": dsr,
        "per_asset": per_asset, "per_direction": per_dir,
        "per_day": per_day, "per_hour": per_hour,
        "per_minute": per_minute, "per_score_bucket": per_score_bucket,
        "combined": combined,
        "mfe_mae": mfe_mae, "tp_study": tp, "tp_sweep": tp_sweep,
        "sl_study": sl, "be_study": be, "be_pct_study": be_pct,
        "duration": dur, "activation": act, "capture": cap,
        "regime": reg, "asset_quality": aq,
        "asset_selection": asset_sel,
        "high_leverage_survival": lev_surv,
        "adx_surface": adx_surf,
        "param_sens": psens, "feature_imp": fimp, "audit": audit,
        "is_fallback": is_fallback, "fallback_reason": fallback_reason,
        "force_direction": force_direction, "zero_cost": zero_cost,
    }

    single = build_single_report(R)
    out_path = os.path.join(OUT_DIR, "report_full.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(single, f, indent=2, default=str)
    print(f"\n  ✅ report_full.json  ({os.path.getsize(out_path)/1024:.1f} KB)")

    if FULL:
        write_report(os.path.join(OUT_DIR, "report.txt"), R)
        write_csvs(R)
        print(f"  ✅ report.txt + CSVs (FULL mode)")

    if is_fallback:
        print(f"\n  ⚠️  FALLBACK CONFIG USADA — NO DEPLOY")
    print(f"\n  Tiempo total: {time.time() - t_start:.1f}s")
    head("FIN")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\nERROR:")
        traceback.print_exc()
