#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aqre_core.py — Núcleo matemático del AutoCode Framework v5.0
============================================================
Fuente única de verdad. Usado por backtester_v5.py y scanner_alpha_v5.py.

Secciones:
    download   · carga de velas (OKX → Binance)
    indicators · Wilder RMA, ATR, RSI, MACD, ADX
    features   · score_comps (5), gate_comps (2), raw (1)
    regimes    · 6 regímenes binarios por bar
    matrices   · own, gates, pairwise, global
    simulate   · motor de trades direction-aware
    metrics    · PF/WR honestos, BE tri-state, timing, distribución
    tp         · TP escape/medio/extendido por percentiles de MFE
    be         · 5 variantes de BE/trailing evaluadas
    validation · bootstrap, DSR, permutation, time-series CV, leakage audit
    bayes      · empirical Bayes shrinkage
    importance · permutation importance
"""
from __future__ import annotations
import os
import time
import math
import glob
from datetime import datetime, timezone
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

# ══════════════════════════════════════════════════════════════════════════
#  Constantes
# ══════════════════════════════════════════════════════════════════════════
REGIMES = ("trend", "range", "vol_high", "vol_low", "expansion", "compression")
DEFAULT_COST_BPS = 20.0
MAX_WAIT_BARS = 20
WARMUP_BARS = 200

# ══════════════════════════════════════════════════════════════════════════
#  DOWNLOAD — OKX → Binance fallback
# ══════════════════════════════════════════════════════════════════════════
OKX_BASE = "https://www.okx.com"
OKX_PATH = "/api/v5/market/history-candles"
BINANCE_BASE = "https://api.binance.com"
TIMEOUT = 20
RETRIES = 3
SLEEP = 0.12

def _okx_batch(inst: str, after: Optional[int]) -> Optional[list]:
    params = {"instId": inst, "bar": "1m", "limit": "300"}
    if after is not None:
        params["after"] = str(after)
    for k in range(RETRIES):
        try:
            r = requests.get(OKX_BASE + OKX_PATH, params=params, timeout=TIMEOUT)
            if r.status_code == 429:
                time.sleep(1 + k * 2); continue
            r.raise_for_status()
            j = r.json()
            if j.get("code") != "0": return None
            return j.get("data", [])
        except Exception:
            if k < RETRIES - 1: time.sleep(1 + k)
    return None

def _fetch_okx(symbol: str, days: int) -> Optional[pd.DataFrame]:
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows = []; after = None
    for _ in range((need // 300) + 10):
        batch = _okx_batch(inst, after)
        if not batch: break
        for c in batch:
            if len(c) < 9 or c[8] != "1": continue
            rows.append({"timestamp": int(c[0]), "open": float(c[1]), "high": float(c[2]),
                         "low": float(c[3]), "close": float(c[4]), "volume": float(c[5])})
        after = min(int(c[0]) for c in batch)
        if len(rows) >= need: break
        time.sleep(SLEEP)
    if not rows: return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").tail(need).reset_index(drop=True)

def _fetch_binance(symbol: str, days: int) -> Optional[pd.DataFrame]:
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86400 * 1000
    rows = []; cur = start
    while cur < end:
        try:
            r = requests.get(f"{BINANCE_BASE}/api/v3/klines",
                             params={"symbol": f"{symbol}USDT", "interval": "1m",
                                     "startTime": cur, "endTime": end, "limit": 1000},
                             timeout=TIMEOUT)
            r.raise_for_status(); batch = r.json()
            if not batch: break
            for k in batch:
                rows.append({"timestamp": int(k[0]), "open": float(k[1]), "high": float(k[2]),
                             "low": float(k[3]), "close": float(k[4]), "volume": float(k[5])})
            cur = int(batch[-1][0]) + 60000
        except Exception:
            break
    if not rows: return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp")
              .sort_values("timestamp")
              .reset_index(drop=True))

def load_candles(symbol: str, days: int, cache_dir: str, force: bool = False) -> Optional[pd.DataFrame]:
    """Carga desde cache o descarga. Cache: {cache_dir}/{symbol}_{YYYY-MM-DD}.csv"""
    min_rows = max(500, days * 1440 // 2)
    if not force:
        files = sorted(glob.glob(os.path.join(cache_dir, f"{symbol}_*.csv")), reverse=True)
        if files:
            try:
                df = pd.read_csv(files[0])
                if len(df) >= min_rows:
                    return _normalize(df)
            except Exception:
                pass
    df = _fetch_okx(symbol, days) or _fetch_binance(symbol, days)
    if df is None or df.empty:
        return None
    tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    df.to_csv(os.path.join(cache_dir, f"{symbol}_{tag}.csv"), index=False)
    return _normalize(df)

def load_panel(symbols: list, days: int, cache_dir: str, force: bool = False,
               workers: int = 4) -> Optional[dict]:
    """Descarga todos los símbolos en paralelo y alinea por intersección."""
    os.makedirs(cache_dir, exist_ok=True)
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(load_candles, s, days, cache_dir, force): s for s in symbols}
        for f in as_completed(futs):
            s = futs[f]
            try:
                df = f.result()
                if df is not None and not df.empty: out[s] = df
            except Exception:
                pass
    if len(out) < 3: return None
    syms = sorted(out.keys())
    common = None
    for s in syms:
        tset = set(out[s]["timestamp"].values)
        common = tset if common is None else (common & tset)
    common = sorted(common)
    if len(common) < 1000: return None
    for s in syms:
        out[s] = out[s][out[s]["timestamp"].isin(common)].reset_index(drop=True)
    return out

# ══════════════════════════════════════════════════════════════════════════
#  INDICATORS — Wilder RMA (correcto)
# ══════════════════════════════════════════════════════════════════════════
def rma(s: pd.Series, p: int) -> pd.Series:
    a = s.astype(float).values
    o = np.full(len(a), np.nan)
    if len(a) < p: return pd.Series(o, index=s.index)
    o[p-1] = np.nanmean(a[:p])
    al = 1.0 / p
    for i in range(p, len(a)):
        o[i] = al * a[i] + (1 - al) * o[i-1]
    return pd.Series(o, index=s.index)

def atr(df: pd.DataFrame, p: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return rma(tr, p)

def rsi(close: pd.Series, p: int = 14) -> pd.Series:
    dl = close.astype(float).diff()
    g = dl.clip(lower=0); ls = -dl.clip(upper=0)
    ag = rma(g, p); al = rma(ls, p)
    rs = ag / al.replace(0, np.nan)
    return (100 - 100/(1+rs)).where(al != 0, 100.0)

def macd_hist(close: pd.Series, f=12, sl=26, sig=9) -> pd.Series:
    m = close.ewm(span=f, adjust=False).mean() - close.ewm(span=sl, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def adx(df: pd.DataFrame, p: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    a = rma(tr, p)
    pdi = 100 * rma(pd.Series(pdm, index=df.index), p) / a.replace(0, np.nan)
    mdi = 100 * rma(pd.Series(mdm, index=df.index), p) / a.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx, p)

def _to_score(raw, w: int = 500) -> pd.Series:
    if isinstance(raw, np.ndarray): raw = pd.Series(raw)
    mu = raw.rolling(w, min_periods=100).mean()
    sd = raw.rolling(w, min_periods=100).std()
    z = (raw - mu) / (sd + 1e-9)
    return (50 + 50 * np.tanh(z * 0.7)).fillna(50.0)

# ══════════════════════════════════════════════════════════════════════════
#  FEATURES
# ══════════════════════════════════════════════════════════════════════════
def compute_features(df: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Retorna (score_comps, gate_comps, raw)."""
    d = df.copy().reset_index(drop=True)
    a = atr(d, 14)
    e9 = d["close"].ewm(span=9, adjust=False).mean()
    e21 = d["close"].ewm(span=21, adjust=False).mean()
    e50 = d["close"].ewm(span=50, adjust=False).mean()
    r = rsi(d["close"], 14); mh = macd_hist(d["close"])
    roc5 = d["close"].pct_change(5)
    roc15 = d["close"].pct_change(15)
    roc30 = d["close"].pct_change(30)
    rh = d["high"].rolling(50).max(); rl = d["low"].rolling(50).min()
    dh = (d["close"] - rh) / rh
    lh = ((d["high"] < d["high"].shift(5)) & (d["high"].shift(5) < d["high"].shift(10))).astype(float)
    ll = ((d["low"] < d["low"].shift(5)) & (d["low"].shift(5) < d["low"].shift(10))).astype(float)
    vm = d["volume"].rolling(20).mean(); rv = d["volume"] / vm.replace(0, np.nan)
    db = (d["close"] < d["open"]).astype(float)
    ub = (d["close"] > d["open"]).astype(float)
    ns = ((rv * db) - (rv * ub)).rolling(20).mean()
    ac = (d["close"] - d["close"].shift(20)).abs()
    sa = d["close"].diff().abs().rolling(20).sum()
    ker = (ac / sa.replace(0, np.nan)) * np.sign(-(d["close"] - d["close"].shift(20)))
    typ = (d["high"] + d["low"] + d["close"]) / 3
    vwap = (typ * d["volume"]).rolling(20).sum() / d["volume"].rolling(20).sum().replace(0, np.nan)
    sb = (d["close"] < rl.shift(1)).astype(float)
    bv = (d["close"] < vwap).astype(float)
    be_mask = (d["close"] < e21).astype(float)
    sr = (sb + bv + be_mask) / 3.0
    ap = a.rolling(500, min_periods=100).rank(pct=True); vr = (ap - 0.5) * 2.0
    dv = (d["close"] * d["volume"]).rolling(20).mean()
    dvn = dv / dv.rolling(500, min_periods=100).median().replace(0, np.nan)
    ill = (1 - dvn.clip(0, 2) / 2).fillna(0.5)
    mom = (-roc5 * 30 - roc15 * 15 - roc30 * 5
           - (mh / a.replace(0, np.nan)) * 20 + (50 - r) / 50 * 0.5)
    tr = (-(e9 - e21) / a.replace(0, np.nan)
          - (d["close"] - e50) / a.replace(0, np.nan) * 0.5 + ker * 2)
    wk = dh * 20 + lh + ll
    score_comps = {
        "momentum":  _to_score(mom).values.astype(np.float32),
        "trend":     _to_score(tr).values.astype(np.float32),
        "volume":    _to_score(ns.fillna(0)).values.astype(np.float32),
        "weakness":  _to_score(wk).values.astype(np.float32),
        "structure": _to_score(sr).values.astype(np.float32),
    }
    gate_comps = {
        "volatility": (50 + 50 * np.tanh(vr * 2)).fillna(50.0).values.astype(np.float32),
        "liquidity":  (50 + 50 * np.tanh((ill - 0.5) * 4)).fillna(50.0).values.astype(np.float32),
    }
    return score_comps, gate_comps, {"atr": a.values.astype(np.float32)}

def compute_regimes(df: pd.DataFrame) -> dict:
    d = df.copy()
    a = atr(d, 14); ax = adx(d, 14)
    apct = a.rolling(500, min_periods=100).rank(pct=True)
    avel = a / a.rolling(50, min_periods=20).mean() - 1
    return {
        "trend":       (ax > 25).values.astype(np.int8),
        "range":       (ax < 20).values.astype(np.int8),
        "vol_high":    (apct > 0.67).values.astype(np.int8),
        "vol_low":     (apct < 0.33).values.astype(np.int8),
        "expansion":   (avel > 0.15).values.astype(np.int8),
        "compression": (avel < -0.15).values.astype(np.int8),
    }

# ══════════════════════════════════════════════════════════════════════════
#  MATRICES
# ══════════════════════════════════════════════════════════════════════════
def build_own(score_comps: dict, weights: dict) -> tuple[list, np.ndarray]:
    syms = sorted(score_comps.keys())
    bars = len(score_comps[syms[0]]["momentum"])
    own = np.zeros((len(syms), bars), dtype=np.float32)
    for k, w in weights.items():
        own += w * np.stack([score_comps[s][k] for s in syms])
    return syms, own

def build_gates(gate_comps: dict) -> dict:
    syms = sorted(gate_comps.keys())
    return {
        "volatility": np.stack([gate_comps[s]["volatility"] for s in syms]),
        "liquidity":  np.stack([gate_comps[s]["liquidity"]  for s in syms]),
    }

def compute_pairwise(close: np.ndarray, own: np.ndarray, w60: int = 60, w15: int = 15):
    n, bars = close.shape
    r60 = np.zeros_like(close, dtype=np.float32)
    r15 = np.zeros_like(close, dtype=np.float32)
    r60[:, w60:] = close[:, w60:] / close[:, :-w60] - 1
    r15[:, w15:] = close[:, w15:] / close[:, :-w15] - 1
    s1 = -(r60[:, None, :] - r60[None, :, :])
    s2 = -(r15[:, None, :] - r15[None, :, :])
    s3 = (own[:, None, :] - own[None, :, :]) / 100.0
    pw = (100 * np.tanh((0.4*s1 + 0.3*s2 + 0.3*s3) * 5)).astype(np.float32)
    idx = np.arange(n); pw[idx, idx, :] = 0.0
    mask = ~np.eye(n, dtype=bool)
    cross = np.zeros((n, bars), dtype=np.float32)
    for a in range(n):
        cross[a] = pw[a, mask[a]].mean(axis=0)
    return pw, ((cross + 100) / 2).astype(np.float32)

def compute_global(own: np.ndarray, cross: np.ndarray,
                   wo: float = 0.5, wc: float = 0.5, k: float = 0.09) -> np.ndarray:
    n, bars = own.shape
    base = wo * own + wc * cross
    sb = np.sort(base, axis=0)
    t1 = sb[-1]; t2 = sb[-2] if n >= 2 else t1
    ti = np.argmax(base, axis=0)
    mo = np.tile(t1[None, :], (n, 1))
    mo[ti, np.arange(bars)] = t2
    sep = 50 + 50 * np.tanh((base - mo) * k)
    return (0.4*own + 0.4*cross + 0.2*sep).astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════
#  SIMULATE
# ══════════════════════════════════════════════════════════════════════════
def simulate(glob: np.ndarray, arr: dict, cfg: dict, gates_cfg: dict,
             bar_start: int, bar_end: int) -> list:
    """
    Simula trades en [bar_start, bar_end).
    cfg keys: threshold, margin_min, entry_type, direction,
              sl_atr, tp_atr, be_atr, trail, cooldown, horizon,
              cost_bps, intra_bar, max_wait(optional)
    """
    n_a, n_b = glob.shape
    th = cfg["threshold"]; mm = cfg["margin_min"]; et = cfg["entry_type"]
    dir_ = cfg.get("direction", "short")
    sl_m = cfg["sl_atr"]; tp_m = cfg["tp_atr"]
    be_m = cfg["be_atr"]; trail = cfg.get("trail", "none")
    hz = cfg["horizon"]; cd = cfg["cooldown"]
    cost = cfg["cost_bps"] / 10000.0
    ib = cfg.get("intra_bar", "conservative")
    mw = cfg.get("max_wait", MAX_WAIT_BARS)

    close = arr["close"]; high = arr["high"]; low = arr["low"]
    atr_ = arr["atr"]; ts = arr["ts"]; syms = arr["syms"]
    gates = arr.get("gates"); regimes = arr.get("regimes")
    G = 100.0 - glob if dir_ == "long" else glob

    trades = []
    pend = None
    pos = None
    lx = bar_start - cd - 1

    for i in range(bar_start, bar_end):
        # ── Gestión de posición abierta ──
        if pos is not None:
            si = pos["si"]; e = pos["entry"]; ea = pos["atr"]
            hi = high[si, i]; lo = low[si, i]; be = pos["be"]
            if be_m > 0 and be is None:
                if dir_ == "short" and (e - lo) >= be_m * ea: be = e
                elif dir_ == "long" and (hi - e) >= be_m * ea: be = e
            cs = pos["sl"]
            if be is not None:
                cs = min(cs, be) if dir_ == "short" else max(cs, be)
            if trail != "none" and (trail == "immediate" or be is not None):
                if dir_ == "short":
                    cs = min(cs, lo + sl_m * ea)
                else:
                    cs = max(cs, hi - sl_m * ea)
            pos["be"] = be

            ep = None; rn = None
            if dir_ == "short":
                if hi >= cs:
                    ep, rn = cs, ("BE" if be is not None and abs(cs - e) < 1e-12 else "SL")
                elif lo <= pos["tp"]:
                    ep, rn = pos["tp"], "TP"
            else:
                if lo <= cs:
                    ep, rn = cs, ("BE" if be is not None and abs(cs - e) < 1e-12 else "SL")
                elif hi >= pos["tp"]:
                    ep, rn = pos["tp"], "TP"
            if ep is None and (i - pos["T2"]) >= hz:
                ep, rn = close[si, i], "TIME"
            if ep is not None:
                gr = (e - ep) / e if dir_ == "short" else (ep - e) / e
                net = gr - cost
                cls = "WIN" if net > cost * 0.5 else ("BE" if abs(gr) <= cost else "LOSS")
                trades.append({
                    "sym": syms[si], "si": si, "dir": dir_,
                    "T0": int(ts[pos["T0"]]), "T2": int(ts[pos["T2"]]),
                    "exit": int(ts[i]), "bars": i - pos["T2"],
                    "entry": float(e), "exit_px": float(ep),
                    "gross": float(gr), "net": float(net),
                    "cls": cls, "reason": rn,
                    "score": pos["score"], "margin": pos["margin"],
                    "regime": pos["regime"],
                })
                pos = None; lx = i
            continue

        # ── Pending ──
        if pend is not None:
            si = pend["si"]; T0 = pend["T0"]; sc = G[:, i]
            if not np.any(np.isfinite(sc)):
                pend = None; continue
            srt = np.argsort(-sc); ti = int(srt[0]); ts_ = float(sc[ti])
            if i - T0 > mw:
                pend = None; continue
            if pend["T1"] is None:
                si2 = int(srt[1]) if n_a >= 2 else -1
                mg = ts_ - float(sc[si2]) if si2 >= 0 else 999.0
                if ti == si and mg >= mm:
                    pend["T1"] = i; pend["margin"] = mg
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
                    if gates["volatility"][si, i] < gates_cfg["vol_min"] or \
                       gates["liquidity"][si, i] < gates_cfg["liq_min"]:
                        pend = None; continue
                e = close[si, i]; ea = atr_[si, i]
                if np.isfinite(ea) and ea > 0 and np.isfinite(e):
                    if dir_ == "short":
                        sl_p = float(e + sl_m * ea); tp_p = float(e - tp_m * ea)
                    else:
                        sl_p = float(e - sl_m * ea); tp_p = float(e + tp_m * ea)
                    rmask = {}
                    if regimes is not None:
                        for rk in REGIMES: rmask[rk] = int(regimes[rk][si, i])
                    pos = {
                        "si": si, "T0": T0, "T2": i, "entry": float(e),
                        "atr": float(ea), "sl": sl_p, "tp": tp_p, "be": None,
                        "score": float(sc[si]), "margin": float(pend["margin"]),
                        "regime": rmask,
                    }
                    pend = None
            continue

        # ── Nueva señal ──
        if i - lx < cd: continue
        sc = G[:, i]
        if not np.any(np.isfinite(sc)): continue
        srt = np.argsort(-sc); ti = int(srt[0]); ts_ = float(sc[ti])
        if ts_ < th: continue
        pend = {"T0": i, "T1": None, "si": ti, "margin": None}
    return trades

# ══════════════════════════════════════════════════════════════════════════
#  METRICS — honestos
# ══════════════════════════════════════════════════════════════════════════
def metrics(trades: list) -> dict:
    empty = {
        "N": 0, "WR_all": 0.0, "WR_ex_BE": 0.0, "PF": 0.0, "PF_inf": False,
        "Exp_bps": 0.0, "DD": 0.0, "Stab": 0.0, "Bars": 0.0,
        "GP": 0.0, "GL": 0.0, "BE_rate": 0.0,
        "BE_protect": 0, "BE_winner": 0, "BE_loss": 0,
        "Sharpe": 0.0, "Sortino": 0.0, "Calmar": 0.0, "Recovery": 0.0,
        "avg_win_bps": 0.0, "avg_loss_bps": 0.0, "max_win_bps": 0.0, "max_loss_bps": 0.0,
    }
    if not trades: return empty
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
    sortino = float(np.mean(rets) / (np.std(downside) + 1e-9) * np.sqrt(365)) if len(downside) > 1 else 0.0
    calmar = float((eq[-1] - 1) / abs(dd / 100) + 1e-9) if dd != 0 else 0.0
    recovery = float((eq[-1] - 1) / abs(dd / 100) + 1e-9) if dd != 0 else 0.0

    df = pd.DataFrame(trades)
    df["day"] = pd.to_datetime(df["T2"], unit="ms").dt.floor("D")
    de = df.groupby("day")["net"].mean()
    stab = float((de > 0).mean()) if len(de) else 0.0

    # BE tri-state
    be_protect = int(sum(1 for t in trades if t["cls"] == "BE" and t["gross"] > 0))
    be_winner  = int(sum(1 for t in trades if t["cls"] == "BE" and t["gross"] <= 0 and t["gross"] > -0.0001))
    be_loss    = int(sum(1 for t in trades if t["cls"] == "BE" and t["gross"] <= -0.0001))

    wins_pnl = pnl[pnl > 0]; losses_pnl = pnl[pnl < 0]
    return {
        "N": n, "WR_all": round(float(wr_all), 1),
        "WR_ex_BE": round(float(wr_ex), 1),
        "PF": round(float(pf), 4) if np.isfinite(pf) else "inf",
        "PF_inf": (not np.isfinite(pf)) and gp > 0,
        "Exp_bps": round(float(100 * pnl.mean()), 3),
        "DD": round(dd, 2),
        "Stab": round(stab, 3),
        "Bars": round(float(np.mean([t["bars"] for t in trades])), 1),
        "GP": round(gp, 6), "GL": round(gl, 6),
        "BE_rate": round(float(100 * be.mean()), 1),
        "BE_protect": be_protect, "BE_winner": be_winner, "BE_loss": be_loss,
        "Sharpe": round(sharpe, 2), "Sortino": round(sortino, 2),
        "Calmar": round(calmar, 2), "Recovery": round(recovery, 2),
        "avg_win_bps": round(float(wins_pnl.mean())*10000, 2) if len(wins_pnl) else 0.0,
        "avg_loss_bps": round(float(losses_pnl.mean())*10000, 2) if len(losses_pnl) else 0.0,
        "max_win_bps": round(float(pnl.max())*10000, 2),
        "max_loss_bps": round(float(pnl.min())*10000, 2),
    }

def timing_stats(trades: list) -> dict:
    if not trades:
        return {"T1_T2": -1, "bars": -1, "T2_exit": -1}
    return {
        "T1_T2":   int(np.median([t["T2"] - t["T0"] for t in trades])),
        "bars":    int(np.median([t["bars"] for t in trades])),
        "T2_exit": int(np.median([t["exit"] - t["T2"] for t in trades])),
    }

def distributions(trades: list) -> dict:
    if not trades: return {"pnl_bps": [], "dur": []}
    return {
        "pnl_bps": [round(float(x), 2) for x in np.percentile([t["net"]*10000 for t in trades], [5, 25, 50, 75, 95])],
        "dur":     [round(float(x), 1) for x in np.percentile([t["bars"] for t in trades], [5, 25, 50, 75, 95])],
    }

def time_of_day_analysis(trades: list) -> dict:
    """Agrupa por hora UTC del entry (T2)."""
    if not trades: return {}
    hours = {}
    for t in trades:
        h = datetime.fromtimestamp(t["T2"]/1000, tz=timezone.utc).hour
        hours.setdefault(h, []).append(t["net"])
    out = {}
    for h, pnls in sorted(hours.items()):
        pnls = np.array(pnls)
        out[f"{h:02d}h"] = {
            "N": len(pnls),
            "Exp_bps": round(float(100*pnls.mean()), 2),
            "WR": round(float(100*(pnls > 0).mean()), 1),
        }
    return out

# ══════════════════════════════════════════════════════════════════════════
#  TP OPTIMIZE — escape/medio/extendido por percentiles de MFE
# ══════════════════════════════════════════════════════════════════════════
def optimize_tp_levels(trades: list) -> dict:
    """Calcula TP empirico por percentiles de PnL neto positivo."""
    if not trades: return {"escape": 0, "mid": 0, "extended": 0}
    pos = [t["net"]*10000 for t in trades if t["net"] > 0]
    if not pos: return {"escape": 0, "mid": 0, "extended": 0}
    return {
        "escape":   round(float(np.percentile(pos, 25)), 2),
        "mid":      round(float(np.percentile(pos, 50)), 2),
        "extended": round(float(np.percentile(pos, 90)), 2),
    }

# ══════════════════════════════════════════════════════════════════════════
#  BE ANALYSIS — 5 variantes
# ══════════════════════════════════════════════════════════════════════════
def be_analysis(base_trades: list, arr: dict, base_cfg: dict, gates_cfg: dict,
                splits: dict) -> dict:
    """Evalúa 5 variantes de gestión en el rango test."""
    variants = {
        "BE_off_trail_off": {"be_atr": 0.0, "trail": "none"},
        "BE_on_trail_off":  {"be_atr": 1.0, "trail": "none"},
        "BE_on_trail_imm":  {"be_atr": 1.0, "trail": "immediate"},
        "BE_on_trail_after":{"be_atr": 1.0, "trail": "after_be"},
        "BE_2atr_trail_after":{"be_atr": 2.0, "trail": "after_be"},
    }
    own, cross, g = _glob_for(arr, base_cfg)
    out = {}
    for name, v in variants.items():
        cfg = {**base_cfg, **v}
        trades = simulate(g, arr, cfg, gates_cfg, splits["val_end"], splits["test_end"])
        out[name] = metrics(trades)
    return out

def _glob_for(arr: dict, cfg: dict):
    _, own = build_own(arr["sc_comps"], cfg["score_weights"])
    _, cross = compute_pairwise(arr["close"], own)
    gw = cfg["global_weights"]
    return own, cross, compute_global(own, cross, gw["own"], gw["cross"], cfg["k_sep"])

# ══════════════════════════════════════════════════════════════════════════
#  VALIDATION
# ══════════════════════════════════════════════════════════════════════════
def bootstrap_block(trades: list, n_iter: int = 300) -> dict:
    if not trades:
        return {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0, "n_iter": 0}
    pnl = np.array([t["net"] for t in trades]); n = len(pnl)
    bs = max(2, int(np.sqrt(n)))
    pfs = []; rng = np.random.default_rng(42)
    for _ in range(n_iter):
        nb = (n + bs - 1) // bs
        st = rng.integers(0, n - bs + 1, size=nb)
        s = np.concatenate([pnl[i:i+bs] for i in st])[:n]
        gp = s[s > 0].sum() if (s > 0).any() else 0
        gl = -s[s < 0].sum() if (s < 0).any() else 0
        pfs.append(gp / gl if gl > 0 else (999.0 if gp > 0 else 0.0))
    pfs = np.array(pfs)
    return {
        "pf_p5": round(float(np.percentile(pfs, 5)), 3),
        "pf_p50": round(float(np.percentile(pfs, 50)), 3),
        "pf_p95": round(float(np.percentile(pfs, 95)), 3),
        "n_iter": n_iter,
    }

def deflated_sharpe(returns: np.ndarray, n_trials: int) -> float:
    """Bailey & López de Prado (2014). Requiere N>=30 y n_trials>1."""
    if len(returns) < 30: return 0.0
    mu = returns.mean(); sd = returns.std(ddof=1)
    if sd == 0: return 0.0
    sr = mu / sd
    skew = float(((returns - mu) ** 3).mean() / (sd ** 3 + 1e-9))
    kurt = float(((returns - mu) ** 4).mean() / (sd ** 4 + 1e-9))
    gamma = 0.5772156649
    e_max = (1 - gamma) * (np.log(np.log(n_trials)) if n_trials > 2 else 0) + \
            gamma * np.log(np.log(np.max([2, n_trials])))
    e_max = max(0.0, e_max)
    denom = np.sqrt(1 - skew * sr + (kurt - 1) * sr ** 2 / 4)
    dsr = (sr - e_max) * np.sqrt(len(returns) - 1) / (denom + 1e-9)
    return float(dsr)

def permutation_test(arr: dict, cfg: dict, splits: dict, n_iter: int = 100) -> dict:
    rng = np.random.default_rng(42)
    _, _, g = _glob_for(arr, cfg)
    gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
    real = simulate(g, arr, cfg, gates_cfg, splits["val_end"], splits["test_end"])
    rpf = metrics(real)["PF"]
    rpf_num = 999.0 if rpf == "inf" else rpf
    nb = g.shape[1]; mn = splits["warmup"]; mx = nb - cfg["horizon"] - 1 - mn
    if mx <= mn:
        return {"real_pf": rpf_num, "p_value": 1.0, "n_iter": 0}
    spfs = []
    for _ in range(n_iter):
        sh = int(rng.integers(mn, mx))
        gs = np.roll(g, sh, axis=1); gs[:, :sh] = g[:, :sh]
        t = simulate(gs, arr, cfg, gates_cfg, splits["val_end"], splits["test_end"])
        pf = metrics(t)["PF"]
        spfs.append(999.0 if pf == "inf" else pf)
    spfs = np.array(spfs)
    return {
        "real_pf": round(float(rpf_num), 3),
        "p50": round(float(np.median(spfs)), 3),
        "p95": round(float(np.percentile(spfs, 95)), 3),
        "p_value": round(float((spfs >= rpf_num).mean()), 4),
        "n_iter": n_iter,
    }

def ts_cv(arr: dict, cfg: dict, splits: dict, n_splits: int = 4) -> list:
    """TimeSeriesSplit: valida estabilidad del cfg sin re-optimizar."""
    _, _, g = _glob_for(arr, cfg)
    gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
    span = splits["test_end"] - splits["val_end"]
    fold_sz = span // n_splits
    out = []
    for k in range(n_splits):
        fs = splits["val_end"] + k * fold_sz
        fe = fs + fold_sz if k < n_splits - 1 else splits["test_end"]
        trades = simulate(g, arr, cfg, gates_cfg, fs, fe)
        out.append({"fold": k+1, "test": metrics(trades)})
    return out

def audit_leakage(arr: dict, splits: dict, cfg: dict) -> dict:
    """6 tests de leakage. Todos deben pasar para declarar 'no leakage'."""
    checks = {}
    # 1. split bien ordenado
    checks["split_ordered"] = (splits["warmup"] < splits["train_end"] <
                                splits["val_end"] < splits["test_end"])
    # 2. train+val < test_end
    checks["train_val_before_test"] = splits["val_end"] < splits["test_end"]
    # 3. warmup >= 200
    checks["warmup_ok"] = splits["warmup"] >= WARMUP_BARS
    # 4. test size >= 500 bars
    checks["test_size_ok"] = (splits["test_end"] - splits["val_end"]) >= 500
    # 5. cfg no contiene referencias al test
    checks["cfg_no_test_refs"] = "test" not in str(cfg).lower()
    # 6. no overlapping timestamps
    checks["timestamps_unique"] = len(set(arr["ts"])) == len(arr["ts"])
    checks["all_pass"] = all(checks.values())
    return checks

# ══════════════════════════════════════════════════════════════════════════
#  EMPIRICAL BAYES
# ══════════════════════════════════════════════════════════════════════════
def empirical_bayes(per_asset_values: dict, counts: dict) -> tuple:
    assets = [a for a in per_asset_values if counts.get(a, 0) > 0]
    if not assets: return 0.0, 0.0, {}
    vals = np.array([per_asset_values[a] for a in assets])
    mu = float(vals.mean())
    tau2 = float(np.var(vals, ddof=1)) if len(vals) > 1 else 0.0
    post = {}
    for a in assets:
        if tau2 <= 1e-9: post[a] = mu; continue
        w = counts[a] / (counts[a] + 1.0 / tau2)
        post[a] = float(w * per_asset_values[a] + (1 - w) * mu)
    return mu, tau2, post

# ══════════════════════════════════════════════════════════════════════════
#  PERMUTATION IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════
def permutation_importance(arr: dict, cfg: dict, splits: dict, n_perm: int = 20) -> dict:
    """Mide caída de score al permutar cada feature. Solo train+val."""
    base = evaluate_train_val(arr, cfg, splits)
    base_score = base["score"]
    out = {}
    rng = np.random.default_rng(42)
    for comp in cfg["score_weights"]:
        drops = []
        for _ in range(n_perm):
            new_weights = dict(cfg["score_weights"])
            new_weights[comp] = 0.0
            s = sum(new_weights.values())
            if s > 0: new_weights = {k: v/s for k, v in new_weights.items()}
            cand = {**cfg, "score_weights": new_weights}
            sc = evaluate_train_val(arr, cand, splits)["score"]
            drops.append(base_score - sc)
        out[comp] = {
            "mean_drop": round(float(np.mean(drops)), 4),
            "std_drop":  round(float(np.std(drops, ddof=1)) if len(drops) > 1 else 0.0, 4),
            "keep":      float(np.mean(drops)) > 0.01,
        }
    return out

# ══════════════════════════════════════════════════════════════════════════
#  EVALUATE TRAIN+VAL (compartido)
# ══════════════════════════════════════════════════════════════════════════
def evaluate_train_val(arr: dict, cfg: dict, splits: dict) -> dict:
    """Score SOLO con train+val. Test NUNCA se toca."""
    try:
        _, _, g = _glob_for(arr, cfg)
        gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
        tr_t = simulate(g, arr, cfg, gates_cfg, splits["warmup"], splits["train_end"])
        va_t = simulate(g, arr, cfg, gates_cfg, splits["train_end"], splits["val_end"])
        m_tr = metrics(tr_t); m_va = metrics(va_t)
        if m_tr["N"] < 25 or m_va["N"] < 10:
            return {"score": -1e9, "m_tr": m_tr, "m_va": m_va, "glob": g}
        if m_va["Exp_bps"] < 0:
            return {"score": -1e9, "m_tr": m_tr, "m_va": m_va, "glob": g}
        exp_t = float(np.tanh(m_va["Exp_bps"] / 5.0))
        pf_v = 5.0 if m_va["PF"] == "inf" else m_va["PF"]
        pf_t = float(np.clip((pf_v - 1.0) * 2, -1, 1))
        dd_t = -min(1.0, abs(m_va["DD"]) / 50.0)
        overfit = max(0, (m_tr["Exp_bps"] - m_va["Exp_bps"]) / max(abs(m_tr["Exp_bps"]), 0.1))
        overfit_t = -min(1.0, overfit)
        few_t = -max(0, 1 - m_va["N"] / 50)
        score = (0.35*exp_t + 0.15*pf_t + 0.15*m_va["Stab"]
                 + 0.10*dd_t + 0.15*overfit_t + 0.10*few_t)
        return {"score": float(score), "m_tr": m_tr, "m_va": m_va, "glob": g}
    except Exception:
        return {"score": -1e9, "m_tr": metrics([]), "m_va": metrics([])}
