#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D.A.P.S. — AQRE FRONTIER v4.0 — Short + Long. Single-file. GitHub + Pydroid.
Bloques v4: régimen, long+short, lead-lag, NxN, margin ball, learning frontier.
Salidas: trades.csv, frontier_manifest.json, metrics.json, report.txt
"""
import os, sys, glob, json, math, time, threading, warnings, traceback, hashlib
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
OUT_DIR = BASE_DIR
os.makedirs(CACHE_DIR, exist_ok=True)

SEED = 42
QUICK_MODE = os.environ.get("AQRE_QUICK", "0") == "1"
AQRE_FULL = os.environ.get("AQRE_FULL", "0") == "1"
SYMBOLS = [s.strip().upper() for s in os.environ.get(
    "AQRE_SYMBOLS", "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC").split(",") if s.strip()]
DAYS_BACK = int(os.environ.get("AQRE_DAYS", "7"))
FORCE_DL = os.environ.get("AQRE_FORCE_DL", "0") == "1"

MIN_TRAIN_BARS = 500
TARGET_TEST_TRADES = 30
TARGET_TRAIN_TRADES = 60
N_RANDOM = 60
N_LOCAL = 15
N_PERM = 50
N_BOOT = 200
MIN_TRADES_OK = 20
MAX_WAIT = 20
LEARNING_FRONTIER_THRESHOLD = 0.01
REGIMES = ["trend", "range", "vol_high", "vol_low", "expansion", "compression"]
DIRECTIONS = ["short", "long"]
FUNDING_BPS_PER_8H = 1.0

PARAM_RANGES = {
    "threshold": (55.0, 90.0), "margin_min": (0.0, 20.0),
    "cooldown": (5, 50), "horizon": (15, 60),
    "sl_atr": (0.8, 3.0), "tp_atr": (1.0, 4.5), "be_atr": (0.0, 1.5),
    "k_sep": (0.05, 0.15), "gate_vol_min": (0.3, 0.7), "gate_liq_min": (0.2, 0.6),
}
CATEG = {"trail": ["none", "after_be", "immediate"],
         "entry_type": ["immediate", "confirm", "breakout"],
         "direction": DIRECTIONS}
OBJ_W = {"expectancy": 0.35, "pf_bonus": 0.15, "stability": 0.15,
         "dd_penalty": 0.10, "overfit": 0.15, "fewtrades": 0.10}

OKX_BASE = "https://www.okx.com"
OKX_PATH = "/api/v5/market/history-candles"
BINANCE_BASE = "https://api.binance.com"
OKX_TIMEOUT, OKX_RETRIES, OKX_SLEEP = 20, 3, 0.12
DOWNLOAD_WORKERS = 4

_print_lock = threading.Lock()
_first_exc_logged = {"flag": False}

def _p(*args, **kw):
    with _print_lock:
        print(*args, **kw, flush=True)

def hr(c="=", w=76): print(c * w)
def head(t): hr(); print(t.center(76)); hr()
def log(m): _p(f"  {m}")

# ============================================================ DOWNLOAD
def _okx_batch(inst, after):
    params = {"instId": inst, "bar": "1m", "limit": "300"}
    if after is not None: params["after"] = str(after)
    for attempt in range(OKX_RETRIES):
        try:
            r = requests.get(OKX_BASE + OKX_PATH, params=params, timeout=OKX_TIMEOUT)
            if r.status_code == 429: time.sleep(1 + attempt * 2); continue
            r.raise_for_status()
            p = r.json()
            if p.get("code") != "0": return None
            return p.get("data", [])
        except Exception:
            if attempt < OKX_RETRIES - 1: time.sleep(1 + attempt)
            else: return None
    return None

def _download_okx(symbol, days):
    inst = f"{symbol}-USDT"; need = days * 1440 + 100
    rows = []; after = None
    for _ in range((need // 300) + 10):
        batch = _okx_batch(inst, after)
        if not batch: break
        for c in batch:
            if len(c) < 9 or c[8] != "1": continue
            rows.append({"timestamp": int(c[0]), "open": float(c[1]), "high": float(c[2]),
                         "low": float(c[3]), "close": float(c[4]), "volume": float(c[5])})
        oldest = min(int(c[0]) for c in batch); after = oldest
        if len(rows) >= need: break
        time.sleep(OKX_SLEEP)
    if not rows: return None
    df = pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp")
    return df.tail(need).reset_index(drop=True)

def _download_binance(symbol, days):
    pair = f"{symbol}USDT"
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - days * 86400 * 1000
    rows = []; cursor = start_ms
    while cursor < end_ms:
        try:
            r = requests.get(f"{BINANCE_BASE}/api/v3/klines",
                             params={"symbol": pair, "interval": "1m",
                                     "startTime": cursor, "endTime": end_ms, "limit": 1000},
                             timeout=OKX_TIMEOUT)
            r.raise_for_status(); batch = r.json()
            if not batch: break
            for b in batch:
                rows.append({"timestamp": int(b[0]), "open": float(b[1]), "high": float(b[2]),
                             "low": float(b[3]), "close": float(b[4]), "volume": float(b[5])})
            cursor = int(batch[-1][0]) + 60000
        except Exception: break
    if not rows: return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

def _cache_path(symbol):
    tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return os.path.join(CACHE_DIR, f"{symbol}_{tag}.csv")

def ensure_symbol_data(symbol, days):
    min_rows = max(500, days * 1440 // 2)
    if not FORCE_DL:
        files = sorted(glob.glob(os.path.join(CACHE_DIR, f"{symbol}_*.csv")), reverse=True)
        if files:
            try:
                df = pd.read_csv(files[0])
                if len(df) >= min_rows:
                    _p(f"  [{symbol}] caché {len(df)} velas")
                    return df
            except Exception: pass
    _p(f"  [{symbol}] descargando…", end="")
    df = _download_okx(symbol, days); src = "OKX"
    if df is None or df.empty:
        df = _download_binance(symbol, days); src = "Binance"
    if df is None or df.empty:
        _p(" SIN DATOS"); return None
    df.to_csv(_cache_path(symbol), index=False)
    _p(f" {src} {len(df)} velas")
    return df

def load_data():
    _p("Asegurando velas…")
    out = {}
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        futs = {ex.submit(ensure_symbol_data, s, DAYS_BACK): s for s in SYMBOLS}
        for f in as_completed(futs):
            sym = futs[f]
            try:
                df = f.result()
                if df is not None and not df.empty:
                    df = df.copy(); df.columns = [str(c).strip().lower() for c in df.columns]
                    if pd.api.types.is_numeric_dtype(df["timestamp"]):
                        v = df["timestamp"].astype(float)
                        unit = "ms" if np.nanmax(v) > 1e12 else "s"
                        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce")
                    df = (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
                            .drop_duplicates("timestamp")
                            .sort_values("timestamp").reset_index(drop=True))
                    out[sym] = df
            except Exception as e:
                _p(f"  [{sym}] error: {e}")
    if len(out) < 3:
        _p(f"  Solo {len(out)} activos: no se puede continuar.")
        return None
    syms = sorted(out.keys())
    common = None
    for s in syms:
        tset = set(out[s]["timestamp"].values)
        common = tset if common is None else (common & tset)
    common = sorted(common)
    if len(common) < 500:
        _p(f"  ⚠️ Intersección muy pequeña: {len(common)}")
        return None
    _p(f"  → Intersección: {len(common)} timestamps comunes")
    for s in syms:
        out[s] = out[s][out[s]["timestamp"].isin(common)].reset_index(drop=True)
    return out

# ============================================================ INDICATORS
def _rma(s, p):
    a = s.astype(float).values; o = np.full(len(a), np.nan)
    if len(a) < p: return pd.Series(o, index=s.index)
    o[p-1] = np.nanmean(a[:p]); al = 1.0/p
    for i in range(p, len(a)): o[i] = al*a[i] + (1-al)*o[i-1]
    return pd.Series(o, index=s.index)

def _atr(d, p=14):
    h, l, c = d["high"], d["low"], d["close"]
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return _rma(tr, p)

def _rsi(c, p=14):
    dl = c.astype(float).diff(); g = dl.clip(lower=0); ls = -dl.clip(upper=0)
    ag = _rma(g, p); al = _rma(ls, p); rs = ag/al.replace(0, np.nan)
    return (100-100/(1+rs)).where(al != 0, 100.0)

def _macd(s, f=12, sl=26, sig=9):
    m = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def _adx(d, p=14):
    h, l, c = d["high"], d["low"], d["close"]; up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    a = _rma(tr, p)
    pdi = 100*_rma(pd.Series(pdm, index=d.index), p)/a.replace(0, np.nan)
    mdi = 100*_rma(pd.Series(mdm, index=d.index), p)/a.replace(0, np.nan)
    dx = 100*(pdi-mdi).abs()/(pdi+mdi).replace(0, np.nan)
    return _rma(dx, p)

def to_score(raw, w=500):
    if isinstance(raw, np.ndarray): raw = pd.Series(raw)
    mu = raw.rolling(w, min_periods=100).mean(); sd = raw.rolling(w, min_periods=100).std()
    z = (raw-mu)/(sd+1e-9); return (50+50*np.tanh(z*0.7)).fillna(50.0)

def compute_features(df):
    d = df.copy().reset_index(drop=True)
    atr = _atr(d, 14); e9 = d["close"].ewm(span=9, adjust=False).mean()
    e21 = d["close"].ewm(span=21, adjust=False).mean(); e50 = d["close"].ewm(span=50, adjust=False).mean()
    rsi = _rsi(d["close"], 14); mh = _macd(d["close"])
    roc5 = d["close"].pct_change(5); roc15 = d["close"].pct_change(15); roc30 = d["close"].pct_change(30)
    rh50 = d["high"].rolling(50).max(); rl50 = d["low"].rolling(50).min()
    dh = (d["close"]-rh50)/rh50
    lh = ((d["high"] < d["high"].shift(5)) & (d["high"].shift(5) < d["high"].shift(10))).astype(float)
    ll = ((d["low"] < d["low"].shift(5)) & (d["low"].shift(5) < d["low"].shift(10))).astype(float)
    vm = d["volume"].rolling(20).mean(); rv = d["volume"]/vm.replace(0, np.nan)
    db = (d["close"] < d["open"]).astype(float); ub = (d["close"] > d["open"]).astype(float)
    ns = ((rv*db)-(rv*ub)).rolling(20).mean()
    ac = (d["close"]-d["close"].shift(20)).abs(); sa = d["close"].diff().abs().rolling(20).sum()
    ker = (ac/sa.replace(0, np.nan))*np.sign(-(d["close"]-d["close"].shift(20)))
    typ = (d["high"]+d["low"]+d["close"])/3
    vwap = (typ*d["volume"]).rolling(20).sum()/d["volume"].rolling(20).sum().replace(0, np.nan)
    sb = (d["close"] < rl50.shift(1)).astype(float); bv = (d["close"] < vwap).astype(float)
    be = (d["close"] < e21).astype(float); sr = (sb+bv+be)/3.0
    ap = atr.rolling(500, min_periods=100).rank(pct=True); vr = (ap-0.5)*2.0
    dv = (d["close"]*d["volume"]).rolling(20).mean()
    dvn = dv/dv.rolling(500, min_periods=100).median().replace(0, np.nan)
    ill = (1-dvn.clip(0, 2)/2).fillna(0.5)
    mom = (-roc5*30-roc15*15-roc30*5-(mh/atr.replace(0, np.nan))*20+(50-rsi)/50*0.5)
    tr = (-(e9-e21)/atr.replace(0, np.nan)-(d["close"]-e50)/atr.replace(0, np.nan)*0.5+ker*2)
    wk = dh*20+lh+ll
    sc = {"momentum": to_score(mom).values.astype(np.float32),
          "trend": to_score(tr).values.astype(np.float32),
          "volume": to_score(ns.fillna(0)).values.astype(np.float32),
          "weakness": to_score(wk).values.astype(np.float32),
          "structure": to_score(sr).values.astype(np.float32)}
    gt = {"volatility": (50+50*np.tanh(vr*2)).fillna(50.0).values.astype(np.float32),
          "liquidity": (50+50*np.tanh((ill-0.5)*4)).fillna(50.0).values.astype(np.float32)}
    return sc, gt, {"atr": atr.values.astype(np.float32)}

def compute_regimes(df):
    d = df.copy(); atr = _atr(d, 14); adx = _adx(d, 14)
    atr_pct = atr.rolling(500, min_periods=100).rank(pct=True)
    atr_vel = atr / atr.rolling(50, min_periods=20).mean() - 1
    return {"trend": (adx > 25).values.astype(np.int8),
            "range": (adx < 20).values.astype(np.int8),
            "vol_high": (atr_pct > 0.67).values.astype(np.int8),
            "vol_low": (atr_pct < 0.33).values.astype(np.int8),
            "expansion": (atr_vel > 0.15).values.astype(np.int8),
            "compression": (atr_vel < -0.15).values.astype(np.int8)}

def lead_lag_matrix(close, window=60, max_lag=15):
    N = close.shape[0]; returns = np.diff(np.log(close + 1e-9), axis=1)
    best_lag = np.zeros((N, N), dtype=np.int8); best_corr = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j: continue
            best = -2.0; best_l = 0
            for lag in range(-max_lag, max_lag + 1):
                if lag >= 0:
                    a = returns[i, :returns.shape[1] - lag] if lag > 0 else returns[i]
                    b = returns[j, lag:] if lag > 0 else returns[j]
                else:
                    a = returns[i, -lag:]; b = returns[j, :returns.shape[1] + lag]
                if len(a) < 200: continue
                c = np.corrcoef(a, b)[0, 1]
                if np.isfinite(c) and c > best:
                    best = c; best_l = lag
            best_lag[i, j] = best_l; best_corr[i, j] = best if best > -2 else 0.0
    return best_lag, best_corr

def rolling_corr_matrix(close, window=120):
    N, T = close.shape
    returns = np.diff(np.log(close + 1e-9), axis=1, prepend=close[:, :1])
    r_mean = pd.DataFrame(returns.T).rolling(window, min_periods=10).mean().values.T
    r_var = pd.DataFrame((returns ** 2).T).rolling(window, min_periods=10).mean().values.T - r_mean ** 2
    corr = np.zeros((N, N, T), dtype=np.float32)
    for i in range(N):
        corr[i, i, :] = 1.0
        for j in range(i + 1, N):
            cross = pd.Series(returns[i] * returns[j]).rolling(window, min_periods=10).mean().values
            c = (cross - r_mean[i] * r_mean[j]) / (np.sqrt(np.maximum(r_var[i], 1e-12)) * np.sqrt(np.maximum(r_var[j], 1e-12)) + 1e-9)
            corr[i, j, :] = c; corr[j, i, :] = c
    return corr.astype(np.float32)

def build_own(sc_comps, weights):
    syms = sorted(sc_comps.keys()); n = len(syms); bars = len(sc_comps[syms[0]]["momentum"])
    own = np.zeros((n, bars), dtype=np.float32)
    for k, w in weights.items(): own += w * np.stack([sc_comps[s][k] for s in syms])
    return syms, own

def build_gates(gt_comps):
    syms = sorted(gt_comps.keys())
    return {"volatility": np.stack([gt_comps[s]["volatility"] for s in syms]),
            "liquidity": np.stack([gt_comps[s]["liquidity"] for s in syms])}

def compute_pairwise(close, own, w60=60, w15=15):
    n, bars = close.shape
    r60 = np.zeros_like(close, dtype=np.float32); r15 = np.zeros_like(close, dtype=np.float32)
    r60[:, w60:] = close[:, w60:]/close[:, :-w60]-1; r15[:, w15:] = close[:, w15:]/close[:, :-w15]-1
    s1 = -(r60[:, None, :]-r60[None, :, :]); s2 = -(r15[:, None, :]-r15[None, :, :])
    s3 = (own[:, None, :]-own[None, :, :])/100.0
    pw = (100*np.tanh((0.4*s1+0.3*s2+0.3*s3)*5)).astype(np.float32)
    idx = np.arange(n); pw[idx, idx, :] = 0.0
    mask = ~np.eye(n, dtype=bool); cross = np.zeros((n, bars), dtype=np.float32)
    for a in range(n): cross[a] = pw[a, mask[a]].mean(axis=0)
    return pw, ((cross+100)/2).astype(np.float32)

def compute_global(own, cross, wo, wc, k):
    n, bars = own.shape; base = wo*own+wc*cross
    sb = np.sort(base, axis=0); t1 = sb[-1]; t2 = sb[-2] if n >= 2 else t1
    ti = np.argmax(base, axis=0); mo = np.tile(t1[None, :], (n, 1)); mo[ti, np.arange(bars)] = t2
    sep = 50+50*np.tanh((base-mo)*k)
    gw = {"own": 0.4, "cross": 0.4, "sep": 0.2}
    return (gw["own"]*own+gw["cross"]*cross+gw["sep"]*sep).astype(np.float32)

def auto_split(n_bars, trade_rate_estimate):
    tr = max(trade_rate_estimate, 1.0/200)
    need_test = TARGET_TEST_TRADES / tr; need_train = TARGET_TRAIN_TRADES / tr
    min_total = need_train + need_test + MIN_TRAIN_BARS
    if n_bars < min_total: return 0.60, 0.40, False
    train_frac = np.clip(need_train / n_bars, 0.50, 0.75)
    return float(train_frac), float(1.0-train_frac), True

def simulate(glob, own, cross, sep, arr, params, gates_cfg, bar_start, bar_end):
    n_a, n_b = glob.shape
    th = params["threshold"]; mm = params["margin_min"]; et = params["entry_type"]
    dir_ = params.get("direction", "short")
    mg = params["mgmt"]; hz = params["horizon"]; cd = params["cooldown"]; mw = params.get("max_wait", MAX_WAIT)
    cost = params["cost_bps"] / 10000.0; ib = params["intra_bar"]
    close = arr["close"]; high = arr["high"]; low = arr["low"]; atr = arr["atr"]; ts = arr["ts"]; syms = arr["syms"]
    gates = arr.get("gates"); regime_arr = arr.get("regimes")
    G = 100.0 - glob if dir_ == "long" else glob
    trades = []; alog = []; pend = None; pos = None; lx = bar_start - cd - 1
    for i in range(bar_start, bar_end):
        if pos is not None:
            si = pos["sym_idx"]; e = pos["entry"]; ea = pos["atr"]
            hi = high[si, i]; lo = low[si, i]; be = pos["be_price"]
            if dir_ == "short":
                if mg["be_atr"] > 0 and be is None and (e-lo) >= mg["be_atr"]*ea: be = e
                cs = pos["sl"]
                if be is not None: cs = min(cs, be)
                tl = pos["trail_sl"]
                if mg["trail"] == "immediate" or (mg["trail"] == "after_be" and be is not None):
                    nt = lo+mg["sl_atr"]*ea; tl = nt if tl is None else min(tl, nt); cs = min(cs, tl)
            else:
                if mg["be_atr"] > 0 and be is None and (hi-e) >= mg["be_atr"]*ea: be = e
                cs = pos["sl"]
                if be is not None: cs = max(cs, be)
                tl = pos["trail_sl"]
                if mg["trail"] == "immediate" or (mg["trail"] == "after_be" and be is not None):
                    nt = hi-mg["sl_atr"]*ea; tl = nt if tl is None else max(tl, nt); cs = max(cs, tl)
            pos["be_price"] = be; pos["trail_sl"] = tl
            fav = (e-lo)/e if dir_ == "short" else (hi-e)/e
            if fav > pos["max_fav"]: pos["max_fav"] = fav
            ep = None; rn = None
            if dir_ == "short":
                if ib == "conservative":
                    if hi >= cs:
                        ep = cs; rn = "TRAIL" if (tl is not None and cs < pos["sl"]) else ("BE" if (be is not None and abs(cs-e) < 1e-12) else "SL")
                    elif lo <= pos["tp"]: ep = pos["tp"]; rn = "TP"
                else:
                    if lo <= pos["tp"]: ep = pos["tp"]; rn = "TP"
                    elif hi >= cs: ep = cs; rn = "TRAIL" if (tl is not None and cs < pos["sl"]) else ("BE" if (be is not None and abs(cs-e) < 1e-12) else "SL")
            else:
                if ib == "conservative":
                    if lo <= cs:
                        ep = cs; rn = "TRAIL" if (tl is not None and cs > pos["sl"]) else ("BE" if (be is not None and abs(cs-e) < 1e-12) else "SL")
                    elif hi >= pos["tp"]: ep = pos["tp"]; rn = "TP"
                else:
                    if hi >= pos["tp"]: ep = pos["tp"]; rn = "TP"
                    elif lo <= cs: ep = cs; rn = "TRAIL" if (tl is not None and cs > pos["sl"]) else ("BE" if (be is not None and abs(cs-e) < 1e-12) else "SL")
            if ep is None and (i-pos["T2"]) >= hz: ep = close[si, i]; rn = "TIME"
            if ep is not None:
                gr = (e-ep)/e if dir_ == "short" else (ep-e)/e
                net = gr-cost
                cl = "WIN" if net > 0 else ("BE" if abs(gr) <= cost else "LOSS")
                if rn == "TRAIL" and net > 0: cl = "TRAIL_PROFIT"
                trades.append({"sym": syms[si], "sym_idx": si, "direction": dir_,
                               "T0_ts": int(ts[pos["T0"]]), "T2_ts": int(ts[pos["T2"]]),
                               "exit_ts": int(ts[i]), "bars_in_trade": i-pos["T2"],
                               "entry": float(e), "exit": float(ep),
                               "gross_pnl": float(gr), "net_pnl": float(net), "cls": cl, "exit_reason": rn,
                               "entry_score": pos["audit"]["entry_score"], "entry_margin": pos["audit"]["entry_margin"],
                               "regime_mask": pos["regime_mask"], "T2_bar": pos["T2"]})
                pos = None; lx = i
            continue
        if pend is not None:
            si = pend["sym_idx"]; T0 = pend["T0"]; sc = G[:, i]
            if not np.any(np.isfinite(sc)): pend = None; continue
            srt = np.argsort(-sc); ti = int(srt[0]); ts_ = float(sc[ti])
            if i-T0 > mw:
                alog.append({"T0_ts": int(ts[T0]), "outcome": "timeout"}); pend = None; continue
            if pend["T1"] is None:
                si2 = int(srt[1]) if n_a >= 2 else -1
                mg_ = ts_-float(sc[si2]) if si2 >= 0 else 999.0
                if ti == si and mg_ >= mm: pend["T1"] = i; pend["margin"] = mg_
            ent = False
            if et == "immediate":
                if pend["T1"] is not None: ent = True
            elif et == "confirm":
                if pend["T1"] is not None and i > pend["T1"]:
                    if ti == si and ts_ >= th: ent = True
                    else: alog.append({"T0_ts": int(ts[T0]), "outcome": "lost_confirm"}); pend = None; continue
            elif et == "breakout":
                if pend["T1"] is not None and i > pend["T1"]:
                    if ti == si and ts_ >= th-5:
                        if dir_ == "short":
                            ml = low[si, T0:i].min(); ent = close[si, i] < ml
                        else:
                            mh = high[si, T0:i].max(); ent = close[si, i] > mh
            if ent:
                if gates is not None:
                    vg = gates["volatility"][si, i]; lg = gates["liquidity"][si, i]
                    if vg < gates_cfg["vol_min"] or lg < gates_cfg["liq_min"]:
                        alog.append({"T0_ts": int(ts[T0]), "outcome": "gate_blocked"}); pend = None; continue
                e = close[si, i]; ea = atr[si, i]
                if np.isfinite(ea) and ea > 0 and np.isfinite(e):
                    if dir_ == "short":
                        sl_p = float(e+mg["sl_atr"]*ea); tp_p = float(e-mg["tp_atr"]*ea)
                    else:
                        sl_p = float(e-mg["sl_atr"]*ea); tp_p = float(e+mg["tp_atr"]*ea)
                    rmask = {}
                    if regime_arr is not None:
                        for rk in REGIMES: rmask[rk] = int(regime_arr[rk][si, i])
                    pos = {"sym_idx": si, "T0": T0, "T1": pend["T1"], "T2": i, "max_fav": 0.0,
                           "entry": float(e), "atr": float(ea),
                           "sl": sl_p, "tp": tp_p, "be_price": None, "trail_sl": None,
                           "audit": {"entry_score": float(sc[si]), "entry_margin": float(pend["margin"])},
                           "regime_mask": rmask}
                    alog.append({"T0_ts": int(ts[T0]), "outcome": "entered"}); pend = None
            continue
        if i-lx < cd: continue
        sc = G[:, i]
        if not np.any(np.isfinite(sc)): continue
        srt = np.argsort(-sc); ti = int(srt[0]); ts_ = float(sc[ti])
        if ts_ < th: continue
        pend = {"T0": i, "T1": None, "sym_idx": ti, "margin": None}
    return trades, alog

def metrics(trades):
    if not trades: return {"N": 0, "WR_real": 0.0, "PF": 0.0, "Exp": 0.0, "DD": 0.0, "Stability": 0.0, "AvgBars": 0.0}
    pnl = np.array([t["net_pnl"] for t in trades]); cls = np.array([t["cls"] for t in trades])
    wins = (cls == "WIN") | (cls == "TRAIL_PROFIT"); losses = cls == "LOSS"
    gp = pnl[wins].sum() if wins.any() else 0.0; gl = -pnl[losses].sum() if losses.any() else 0.0
    eq = (1+pnl).cumprod(); peak = np.maximum.accumulate(eq)
    dd = float((eq/peak-1).min()) if len(eq) else 0.0
    wr = 100.0*wins.sum()/max(1, wins.sum()+losses.sum())
    df = pd.DataFrame(trades); df["day"] = pd.to_datetime(df["T2_ts"], unit="ms").dt.floor("D")
    de = df.groupby("day")["net_pnl"].mean(); stab = float((de > 0).mean()) if len(de) else 0.0
    return {"N": len(trades), "WR_real": round(float(wr), 1), "PF": round(float(gp/gl), 2) if gl > 0 else 99.0,
            "Exp": round(float(100*pnl.mean()), 3), "DD": round(float(100*dd), 1),
            "AvgBars": round(float(np.mean([t["bars_in_trade"] for t in trades])), 1),
            "Stability": round(stab, 3)}

def regime_breakdown(trades):
    out = {}
    for rk in REGIMES:
        sub = [t for t in trades if t.get("regime_mask", {}).get(rk, 0) == 1]
        out[rk] = metrics(sub) if sub else {"N": 0, "WR_real": 0.0, "PF": 0.0, "Exp": 0.0, "DD": 0.0, "Stability": 0.0, "AvgBars": 0.0}
    return out

def fit_hierarchical(asset_values, asset_counts, n_iter=50):
    assets = [a for a in asset_values if asset_counts.get(a, 0) > 0]
    if not assets: return 0.0, 0.0, {}
    yb = {a: float(asset_values[a]) for a in assets}; n = {a: int(asset_counts[a]) for a in assets}
    vals = np.array(list(yb.values())); mu = float(vals.mean())
    tau2 = float(np.var(vals, ddof=1)) if len(vals) > 1 else 0.0
    post = {}
    for a in assets:
        if tau2 <= 1e-9: post[a] = mu; continue
        w = n[a] / (n[a] + 1.0/tau2)
        post[a] = float(w*yb[a] + (1.0-w)*mu)
    return mu, tau2, post

def sample_config(rng):
    cfg = {}
    for k, (lo, hi) in PARAM_RANGES.items():
        cfg[k] = int(rng.integers(int(lo), int(hi)+1)) if k in ("cooldown", "horizon") else float(rng.uniform(lo, hi))
    for k, opts in CATEG.items(): cfg[k] = str(rng.choice(opts))
    sw = rng.dirichlet(np.ones(5))
    cfg["score_weights"] = dict(zip(["momentum","trend","volume","weakness","structure"], sw.tolist()))
    gw = rng.dirichlet(np.ones(3))
    cfg["global_weights"] = {"own": float(gw[0]), "cross": float(gw[1]), "sep": float(gw[2])}
    return cfg

def evaluate_config(cfg, arr, split_idx, regime_filter=None):
    try:
        _, own = build_own(arr["sc_comps"], cfg["score_weights"])
        _, cross = compute_pairwise(arr["close"], own)
        gw = cfg["global_weights"]
        glob = compute_global(own, cross, gw["own"], gw["cross"], cfg["k_sep"])
        sim_p = {"threshold": cfg["threshold"], "margin_min": cfg["margin_min"],
                 "entry_type": cfg["entry_type"], "direction": cfg.get("direction", "short"),
                 "mgmt": {"sl_atr": cfg["sl_atr"], "tp_atr": cfg["tp_atr"], "be_atr": cfg["be_atr"], "trail": cfg["trail"]},
                 "cooldown": cfg["cooldown"], "horizon": cfg["horizon"], "max_wait": MAX_WAIT,
                 "cost_bps": arr["cost_bps"], "intra_bar": arr["intra_bar"]}
        gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
        te_start = split_idx; te_end = arr["n_bars"] - cfg["horizon"] - 1
        if te_end <= te_start: return {"score": -1e9, "m_train": metrics([]), "m_test": metrics([])}
        tr_t, _ = simulate(glob, own, cross, own, arr, sim_p, gates_cfg, arr["warmup"], split_idx)
        te_t, _ = simulate(glob, own, cross, own, arr, sim_p, gates_cfg, te_start, te_end)
        if regime_filter:
            tr_t = [t for t in tr_t if t.get("regime_mask", {}).get(regime_filter, 0) == 1]
            te_t = [t for t in te_t if t.get("regime_mask", {}).get(regime_filter, 0) == 1]
        m_tr = metrics(tr_t); m_te = metrics(te_t)
        if m_te["N"] < 5 or m_tr["N"] < 15:
            return {"score": -1e9, "m_train": m_tr, "m_test": m_te, "glob": glob}
        exp_term = float(np.tanh(m_te["Exp"]/5.0))
        pf_term = float(np.clip((m_te["PF"]-1.0)*2, -1, 1))
        stab_term = m_te["Stability"]
        dd_term = -min(1.0, abs(m_te["DD"])/50.0)
        overfit = max(0, (m_tr["Exp"]-m_te["Exp"])/max(abs(m_tr["Exp"]), 0.1))
        overfit_term = -min(1.0, overfit)
        few_term = -max(0, 1-m_te["N"]/30)
        score = (OBJ_W["expectancy"]*exp_term + OBJ_W["pf_bonus"]*pf_term
                 + OBJ_W["stability"]*stab_term + OBJ_W["dd_penalty"]*dd_term
                 + OBJ_W["overfit"]*overfit_term + OBJ_W["fewtrades"]*few_term)
        return {"score": float(score), "m_train": m_tr, "m_test": m_te, "glob": glob}
    except Exception as e:
        if not _first_exc_logged["flag"]:
            _p(f"⚠️ evaluate_config first exception: {type(e).__name__}: {e}")
            traceback.print_exc()
            _first_exc_logged["flag"] = True
        return {"score": -1e9, "m_train": metrics([]), "m_test": metrics([])}

def local_refine(base, arr, split_idx, rng, n_iter=N_LOCAL, step_frac=0.1, regime_filter=None):
    best = dict(base); best_score = evaluate_config(best, arr, split_idx, regime_filter)["score"]
    for _ in range(n_iter):
        cand = dict(best); k = rng.choice(list(PARAM_RANGES.keys())); lo, hi = PARAM_RANGES[k]
        step = (hi-lo)*step_frac*rng.normal()
        cand[k] = int(np.clip(cand[k]+step, lo, hi)) if k in ("cooldown", "horizon") else float(np.clip(cand[k]+step, lo, hi))
        s = evaluate_config(cand, arr, split_idx, regime_filter)["score"]
        if s > best_score: best = cand; best_score = s
    return best, best_score

def optimize(arr, split_idx, rng):
    candidates = []
    for _ in range(N_RANDOM):
        cfg = sample_config(rng); res = evaluate_config(cfg, arr, split_idx)
        candidates.append((res["score"], cfg, res))
    candidates.sort(key=lambda x: x[0], reverse=True)
    refined, _ = local_refine(candidates[0][1], arr, split_idx, rng)
    return refined, candidates[:10]

def optimize_per_regime(base_cfg, arr, split_idx, rng, n_iter=10):
    regime_params = {}
    for rk in REGIMES:
        best = dict(base_cfg); best_score = evaluate_config(best, arr, split_idx, regime_filter=rk)["score"]
        for _ in range(n_iter):
            cand = dict(best); k = rng.choice(list(PARAM_RANGES.keys()))
            lo, hi = PARAM_RANGES[k]; step = (hi-lo)*0.08*rng.normal()
            cand[k] = int(np.clip(cand[k]+step, lo, hi)) if k in ("cooldown", "horizon") else float(np.clip(cand[k]+step, lo, hi))
            s = evaluate_config(cand, arr, split_idx, regime_filter=rk)["score"]
            if s > best_score: best = cand; best_score = s
        regime_params[rk] = {"params": {k: best[k] for k in
            ["threshold","margin_min","sl_atr","tp_atr","be_atr","trail","cooldown","horizon"]},
            "score": best_score}
    return regime_params

def learning_frontier(base_cfg, arr, split_idx):
    base_score = evaluate_config(base_cfg, arr, split_idx)["score"]; importance = {}
    for comp in base_cfg["score_weights"]:
        w_test = {k: (0.0 if k == comp else v) for k, v in base_cfg["score_weights"].items()}
        s = sum(w_test.values())
        if s > 0: w_test = {k: v/s for k, v in w_test.items()}
        cand = {**base_cfg, "score_weights": w_test}
        s_ = evaluate_config(cand, arr, split_idx)["score"]
        importance[comp] = {"drop": round(base_score - s_, 4), "keep": (base_score - s_) > LEARNING_FRONTIER_THRESHOLD}
    return importance

def nxn_conditional_matrix(trades, glob, syms, threshold=70):
    N = len(syms); count = np.zeros((N, N)); pnl_sum = np.zeros((N, N))
    for t in trades:
        j = syms.index(t["sym"]); T2 = t.get("T2_bar")
        if T2 is None: continue
        for i in range(N):
            if i == j: continue
            if glob[i, T2] > threshold:
                count[i, j] += 1; pnl_sum[i, j] += t["net_pnl"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(count > 0, pnl_sum/count, np.nan)
    return count, mean

def margin_ball_estimator(trades, syms, holding_bars_avg=30):
    N = len(syms); matrix = np.full((N, N), np.nan)
    funding_cost_bps = FUNDING_BPS_PER_8H * (holding_bars_avg / (8*60))
    for i, borrow in enumerate(syms):
        for j, trade in enumerate(syms):
            if i == j: continue
            t_j = [t for t in trades if t["sym"] == trade]
            if len(t_j) < 5: continue
            exp_bps = np.mean([t["net_pnl"] for t in t_j]) * 10000
            matrix[i, j] = exp_bps - funding_cost_bps
    return matrix

def walk_forward(arr, split_idx, cfg, n_folds=3):
    _, own = build_own(arr["sc_comps"], cfg["score_weights"])
    _, cross = compute_pairwise(arr["close"], own)
    gw = cfg["global_weights"]; glob = compute_global(own, cross, gw["own"], gw["cross"], cfg["k_sep"])
    sim_p = {"threshold": cfg["threshold"], "margin_min": cfg["margin_min"],
             "entry_type": cfg["entry_type"], "direction": cfg.get("direction", "short"),
             "mgmt": {"sl_atr": cfg["sl_atr"], "tp_atr": cfg["tp_atr"], "be_atr": cfg["be_atr"], "trail": cfg["trail"]},
             "cooldown": cfg["cooldown"], "horizon": cfg["horizon"], "max_wait": MAX_WAIT,
             "cost_bps": arr["cost_bps"], "intra_bar": arr["intra_bar"]}
    gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
    folds = []; wf_bars = arr["n_bars"] - split_idx; fold_size = wf_bars // n_folds
    for f in range(n_folds):
        fs = split_idx + f*fold_size
        fe = split_idx + (f+1)*fold_size if f < n_folds-1 else arr["n_bars"]-cfg["horizon"]-1
        tr_t, _ = simulate(glob, own, cross, own, arr, sim_p, gates_cfg, arr["warmup"], fs)
        te_t, _ = simulate(glob, own, cross, own, arr, sim_p, gates_cfg, fs, fe)
        folds.append({"fold": f+1, "train": metrics(tr_t), "test": metrics(te_t)})
    return folds

def permutation_test(arr, cfg, n_iter=None):
    if n_iter is None: n_iter = N_PERM
    _, own = build_own(arr["sc_comps"], cfg["score_weights"])
    _, cross = compute_pairwise(arr["close"], own)
    gw = cfg["global_weights"]; glob = compute_global(own, cross, gw["own"], gw["cross"], cfg["k_sep"])
    sim_p = {"threshold": cfg["threshold"], "margin_min": cfg["margin_min"],
             "entry_type": cfg["entry_type"], "direction": cfg.get("direction", "short"),
             "mgmt": {"sl_atr": cfg["sl_atr"], "tp_atr": cfg["tp_atr"], "be_atr": cfg["be_atr"], "trail": cfg["trail"]},
             "cooldown": cfg["cooldown"], "horizon": cfg["horizon"], "max_wait": MAX_WAIT,
             "cost_bps": arr["cost_bps"], "intra_bar": arr["intra_bar"]}
    gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
    real_t, _ = simulate(glob, own, cross, own, arr, sim_p, gates_cfg, arr["warmup"], arr["n_bars"]-cfg["horizon"]-1)
    rpf = metrics(real_t)["PF"]
    nb = glob.shape[1]; mn = arr["warmup"]; mx = nb - cfg["horizon"] - 1 - mn
    if mx <= mn: return {"real_pf": float(rpf), "shuffled_p50": 0, "shuffled_p95": 0, "p_value": 1.0, "n_iter": 0}
    spfs = []; rng = np.random.default_rng(SEED)
    for _ in range(n_iter):
        sh = int(rng.integers(mn, mx)); gs = np.roll(glob, sh, axis=1); gs[:, :sh] = glob[:, :sh]
        t, _ = simulate(gs, own, cross, own, arr, sim_p, gates_cfg, arr["warmup"], arr["n_bars"]-cfg["horizon"]-1)
        spfs.append(metrics(t)["PF"])
    spfs = np.array(spfs); pv = float((spfs >= rpf).mean())
    return {"real_pf": float(rpf), "shuffled_p50": float(np.median(spfs)),
            "shuffled_p95": float(np.percentile(spfs, 95)), "p_value": pv, "n_iter": n_iter}

def bootstrap_block(trades, n_iter=None):
    if n_iter is None: n_iter = N_BOOT
    if not trades: return {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0, "dd_p5": 0, "dd_p50": 0, "dd_p95": 0}
    pnls = np.array([t["net_pnl"] for t in trades]); n = len(pnls)
    bs = max(2, int(np.sqrt(n))); pfs = []; dds = []; rng = np.random.default_rng(SEED+1)
    for _ in range(n_iter):
        nb = (n+bs-1)//bs; st = rng.integers(0, n-bs+1, size=nb)
        s = np.concatenate([pnls[i:i+bs] for i in st])[:n]
        gp = s[s > 0].sum() if (s > 0).any() else 0; gl = -s[s < 0].sum() if (s < 0).any() else 0
        pf = gp/gl if gl > 0 else 99.0
        eq = (1+s).cumprod(); pk = np.maximum.accumulate(eq); dd = (eq/pk-1).min()*100 if len(eq) else 0
        pfs.append(pf); dds.append(dd)
    return {"pf_p5": round(float(np.percentile(pfs, 5)), 2), "pf_p50": round(float(np.percentile(pfs, 50)), 2),
            "pf_p95": round(float(np.percentile(pfs, 95)), 2),
            "dd_p5": round(float(np.percentile(dds, 5)), 1), "dd_p50": round(float(np.percentile(dds, 50)), 1),
            "dd_p95": round(float(np.percentile(dds, 95)), 1), "n_iter": n_iter}

def explain_params(cfg, arr, split_idx, rng):
    base = evaluate_config(cfg, arr, split_idx)["score"]; out = {}
    for k, (lo, hi) in PARAM_RANGES.items():
        up = dict(cfg); dn = dict(cfg); delta = (hi-lo)*0.1
        up[k] = int(np.clip(cfg[k]+delta, lo, hi)) if k in ("cooldown", "horizon") else float(np.clip(cfg[k]+delta, lo, hi))
        dn[k] = int(np.clip(cfg[k]-delta, lo, hi)) if k in ("cooldown", "horizon") else float(np.clip(cfg[k]-delta, lo, hi))
        s_up = evaluate_config(up, arr, split_idx)["score"]; s_dn = evaluate_config(dn, arr, split_idx)["score"]
        drop = max(0, base - max(s_up, s_dn))
        out[k] = {"value": cfg[k], "score_drop_10pct": round(drop, 4),
                  "sensitivity": "high" if drop > 0.05 else ("medium" if drop > 0.02 else "low")}
    return out

def build_frontier_manifest(trades, syms, hier, per_asset, cfg, m_global, wf, perm, boot,
                             reg_break, regime_params, lead_corr, nxn_c, nxn_m, margin_ball,
                             importance, arr, split_idx, data_hash):
    manifest = {"version": "4.0", "generated_at": datetime.now(timezone.utc).isoformat(),
                "training_hash": data_hash,
                "split": {"idx": split_idx, "n_bars": arr["n_bars"]},
                "global_model": {"mu_exp": hier["mu_exp"], "tau2_exp": hier["tau2_exp"],
                                 "N": m_global["N"], "PF": m_global["PF"], "Exp_bps": m_global["Exp"],
                                 "WR": m_global["WR_real"], "DD": m_global["DD"]},
                "params_global": {k: cfg[k] for k in cfg if k not in ("score_weights", "global_weights")},
                "score_weights": cfg["score_weights"], "global_weights": cfg["global_weights"],
                "params_per_regime": regime_params, "regime_performance": reg_break,
                "validation": {"walk_forward": wf, "permutation": perm, "bootstrap": boot},
                "feature_importance": importance,
                "cross_asset": {"lead_lag_corr": lead_corr.tolist() if isinstance(lead_corr, np.ndarray) else None,
                                "syms": syms},
                "nxn_conditional": {"count": nxn_c.tolist() if isinstance(nxn_c, np.ndarray) else None,
                                    "mean_pnl": np.nan_to_num(nxn_m, nan=-999).tolist() if isinstance(nxn_m, np.ndarray) else None,
                                    "syms": syms},
                "margin_ball": {"matrix": np.nan_to_num(margin_ball, nan=-999).tolist() if isinstance(margin_ball, np.ndarray) else None,
                                "funding_bps_8h": FUNDING_BPS_PER_8H,
                                "note": "requiere validación con funding real", "syms": syms},
                "assets": {}, "assets_ranked": []}
    by_sym = {s: [t for t in trades if t["sym"] == s] for s in syms}
    for s in syms:
        ts_ = by_sym[s]
        if not ts_: manifest["assets"][s] = {"n_trades": 0, "note": "sin trades"}; continue
        m = metrics(ts_); pp = per_asset.get(s, {})
        conf = "high" if pp.get("exp_ci_low", -1) > 0 else ("medium" if pp.get("exp_mean", 0) > 0 else "low")
        manifest["assets"][s] = {"n_trades": m["N"], "WR": m["WR_real"], "PF": m["PF"],
                                  "Exp_bps": m["Exp"], "DD": m["DD"], "params_asset": pp, "confidence": conf}
    manifest["assets_ranked"] = sorted(
        [{"asset": s, **v} for s, v in manifest["assets"].items() if v.get("n_trades", 0) > 0],
        key=lambda x: x.get("params_asset", {}).get("exp_mean", -999), reverse=True)
    return manifest

def write_report(path, P):
    L = []
    def w(s=""): L.append(s)
    def block(t): w("="*76); w(t.center(76)); w("="*76)
    block("D.A.P.S. — AQRE FRONTIER v4.0 — INFORME")
    w(f"Generado: {datetime.now(timezone.utc).isoformat()}"); w()
    w("## 1) SPLIT")
    sp = P["split"]
    w(f"  train_frac={sp['train_frac']:.3f} test_frac={sp['test_frac']:.3f} "
      f"train_bars={sp['train_bars']} test_bars={sp['test_bars']} suff={sp['sufficient']}"); w()
    w("## 2) PARÁMETROS GLOBALES")
    for k, v in P["manifest"]["params_global"].items(): w(f"  {k:15s} = {v}")
    w(f"  score_weights: {P['manifest']['score_weights']}")
    w(f"  global_weights: {P['manifest']['global_weights']}"); w()
    w("## 3) PARÁMETROS POR RÉGIMEN")
    for rk, v in P["regime_params"].items():
        w(f"  {rk:12s} score={v['score']:.4f} thr={v['params']['threshold']:.1f} "
          f"sl={v['params']['sl_atr']:.2f} tp={v['params']['tp_atr']:.2f}")
    w()
    w("## 4) SENSIBILIDAD ±10%")
    for k, v in P["explain"].items():
        w(f"  {k:15s} valor={v['value']:<10} caída={v['score_drop_10pct']:.4f} sens={v['sensitivity']}")
    w()
    w("## 5) WALK-FORWARD")
    for f in P["wf"]:
        w(f"  Fold {f['fold']}: train PF={f['train']['PF']:>5.2f} Exp={f['train']['Exp']:>+7.3f}% | "
          f"test PF={f['test']['PF']:>5.2f} Exp={f['test']['Exp']:>+7.3f}%")
    pt = P["perm"]; bs = P["boot"]
    w(f"  Permutation: real_PF={pt.get('real_pf',0):.2f} p={pt.get('p_value',1):.3f}")
    w(f"  Bootstrap: PF p5/p50/p95={bs.get('pf_p5',0):.2f}/{bs.get('pf_p50',0):.2f}/{bs.get('pf_p95',0):.2f}"); w()
    w("## 6) JERÁRQUICO")
    h = P["hier"]
    w(f"  mu={h['mu_exp']:+.3f} tau2={h['tau2_exp']:.3f}")
    for s, d in sorted(P["manifest"]["assets"].items(),
                       key=lambda x: x[1].get("params_asset", {}).get("exp_mean", -999) if isinstance(x[1], dict) else -999, reverse=True):
        if not isinstance(d, dict) or d.get("n_trades", 0) == 0: continue
        pp = d["params_asset"]
        w(f"  {s:6s} N={d['n_trades']:>3d} raw={pp.get('exp_raw',0):>+8.3f} post={pp.get('exp_mean',0):>+8.3f} "
          f"CI=[{pp.get('exp_ci_low',0):>+7.3f},{pp.get('exp_ci_high',0):>+7.3f}] {d['confidence']}")
    w()
    w("## 7) LEAD-LAG")
    ll = P["lead_corr"]
    if ll is not None:
        for i, s_i in enumerate(P["syms"]):
            for j, s_j in enumerate(P["syms"]):
                if i != j and abs(ll[i, j]) > 0.4:
                    w(f"  {s_i:5s} → {s_j:5s}  corr={ll[i,j]:+.3f}")
    w()
    w("## 8) NxN CONDICIONAL")
    nc = P["nxn_c"]; nm = P["nxn_m"]; syms = P["syms"]
    for i, s_i in enumerate(syms):
        row = f"  {s_i:5s} "
        for j in range(len(syms)):
            row += f"{nm[i,j]:>+7.3f} " if nc[i,j] > 0 else f"{'--':>7s} "
        w(row)
    w()
    w("## 9) MARGIN BALL")
    mb = P["margin_ball"]
    for i, s_i in enumerate(syms):
        row = f"  {s_i:5s} "
        for j in range(len(syms)):
            row += f"{'--':>7s} " if i == j or np.isnan(mb[i,j]) else f"{mb[i,j]:>+7.2f} "
        w(row)
    w()
    w("## 10) IMPORTANCIA DE FEATURES")
    for comp, v in P["importance"].items():
        w(f"  {comp:12s} drop={v['drop']:+.4f} {'KEEP' if v['keep'] else 'DISCARD'}")
    w()
    w("## 11) RÉGIMEN")
    for rk, m in P["reg_break"].items():
        w(f"  {rk:12s} N={m['N']:>3d} WR={m['WR_real']:>5.1f}% PF={m['PF']:>5.2f} Exp={m['Exp']:>+7.3f}%")
    w()
    w("## 12) DIAGNÓSTICO")
    for d in P["diags"]: w(f"  {d}")
    w()
    w("## 13) RECOMENDACIONES")
    for r in P["recommendations"]: w(f"  • {r}")
    w()
    block("FIN")
    with open(path, "w", encoding="utf-8") as f: f.write("\n".join(L))

def run_self_test():
    print("Self-test v4.0...")
    np.random.seed(42)
    av = {"BTC": 0.0, "ETH": 5.0, "SOL": 15.0, "XRP": -5.0}
    ac = {"BTC": 50, "ETH": 50, "SOL": 30, "XRP": 40}
    mu, tau2, post = fit_hierarchical(av, ac)
    assert mu != 0 and post["SOL"] < av["SOL"] and post["SOL"] > mu
    tr, te, ok = auto_split(5000, 1.0/100); assert 0.5 <= tr <= 0.75
    tr, te, ok = auto_split(500, 1.0/100); assert not ok
    rng = np.random.default_rng(42); cfg = sample_config(rng)
    assert "direction" in cfg and cfg["direction"] in DIRECTIONS
    assert abs(sum(cfg["score_weights"].values()) - 1.0) < 1e-6
    close_test = np.cumprod(1 + np.random.randn(3, 300) * 0.01, axis=1) * 100
    lag, corr = lead_lag_matrix(close_test, window=60, max_lag=5)
    assert lag.shape == (3, 3) and np.allclose(np.diag(lag), 0)
    corr_dyn = rolling_corr_matrix(close_test, window=60)
    assert corr_dyn.shape == (3, 3, 300) and np.allclose(corr_dyn[0, 0], 1.0)
    # Verificar que ts es int64
    ts_test = pd.Series(pd.to_datetime([1700000000000, 1700000060000], unit="ms"))
    ts_arr = (ts_test.astype("int64") // 1_000_000).values
    assert ts_arr.dtype == np.int64 and int(ts_arr[0]) == 1700000000000
    print("✅ Self-test PASSED")

def prepare_arrays(data, syms):
    sc = {}; gt = {}; raw = {}; reg = {}
    for s in syms:
        sc[s], gt[s], raw[s] = compute_features(data[s])
        reg[s] = compute_regimes(data[s])
    close = np.stack([data[s]["close"].values for s in syms]).astype(np.float32)
    high = np.stack([data[s]["high"].values for s in syms]).astype(np.float32)
    low = np.stack([data[s]["low"].values for s in syms]).astype(np.float32)
    atr = np.stack([raw[s]["atr"] for s in syms]).astype(np.float32)
    gates = build_gates(gt)
    regime_arr = {rk: np.stack([reg[s][rk] for s in syms]) for rk in REGIMES}
    # ── FIX: ts debe ser int64 (ms desde epoch) para int() en simulate() ──
    ts_series = data[syms[0]]["timestamp"]
    if pd.api.types.is_datetime64_any_dtype(ts_series):
        ts_arr = (ts_series.astype("int64") // 1_000_000).values.astype(np.int64)
    else:
        ts_arr = ts_series.values.astype(np.int64)
    return {"sc_comps": sc, "gt_comps": gt, "close": close, "high": high,
            "low": low, "atr": atr, "ts": ts_arr,
            "syms": syms, "n_bars": close.shape[1], "warmup": 200, "gates": gates,
            "cost_bps": 20.0, "intra_bar": "conservative", "regimes": regime_arr}

def main():
    if "--test" in sys.argv: run_self_test(); return
    head("D.A.P.S. — AQRE FRONTIER v4.0")
    log(f"Cache: {CACHE_DIR}  Modo: {'QUICK' if QUICK_MODE else 'FULL'}")
    t0 = time.time(); np.random.seed(SEED); rng = np.random.default_rng(SEED)

    print("\n[1/9] Cargando datos...")
    data = load_data()
    if data is None: log("Sin CSVs."); return
    syms = sorted(data.keys())
    for s in syms: log(f"{s:6s}: {len(data[s]):6d} velas")
    n_bars = len(data[syms[0]]); log(f"→ {len(syms)} activos × {n_bars} velas")
    h = hashlib.sha256()
    for s in syms: h.update(data[s].values.tobytes())
    data_hash = h.hexdigest()[:16]

    print("\n[2/9] Features + regímenes...")
    arr = prepare_arrays(data, syms)

    print("\n[3/9] Split automático...")
    tr_f, te_f, suff = auto_split(n_bars, 1.0/100)
    split_idx = int(n_bars * tr_f)
    sp = {"train_frac": tr_f, "test_frac": te_f, "train_bars": split_idx,
          "test_bars": n_bars - split_idx, "sufficient": suff}
    log(f"train_frac={tr_f:.2f} split_idx={split_idx}")

    print("\n[4/9] Optimización global...")
    best_cfg, candidates = optimize(arr, split_idx, rng)
    log(f"Score={candidates[0][0]:.4f} thr={best_cfg['threshold']:.1f} dir={best_cfg['direction']}")

    print("\n[5/9] Optimización por régimen...")
    regime_params = optimize_per_regime(best_cfg, arr, split_idx, rng, n_iter=8)
    for rk, v in regime_params.items(): log(f"  {rk:12s} score={v['score']:.4f}")

    print("\n[6/9] Lead-lag...")
    t_ll = time.time()
    lag, corr_ll = lead_lag_matrix(arr["close"], window=60, max_lag=10)
    log(f"Lead-lag en {time.time()-t_ll:.1f}s")

    print("\n[7/9] Validación...")
    wf = walk_forward(arr, split_idx, best_cfg)
    _, own = build_own(arr["sc_comps"], best_cfg["score_weights"])
    _, cross = compute_pairwise(arr["close"], own)
    gw = best_cfg["global_weights"]
    glob = compute_global(own, cross, gw["own"], gw["cross"], best_cfg["k_sep"])
    sim_p = {"threshold": best_cfg["threshold"], "margin_min": best_cfg["margin_min"],
             "entry_type": best_cfg["entry_type"], "direction": best_cfg["direction"],
             "mgmt": {"sl_atr": best_cfg["sl_atr"], "tp_atr": best_cfg["tp_atr"],
                      "be_atr": best_cfg["be_atr"], "trail": best_cfg["trail"]},
             "cooldown": best_cfg["cooldown"], "horizon": best_cfg["horizon"], "max_wait": MAX_WAIT,
             "cost_bps": arr["cost_bps"], "intra_bar": arr["intra_bar"]}
    gates_cfg = {"vol_min": best_cfg["gate_vol_min"], "liq_min": best_cfg["gate_liq_min"]}
    full_trades, _ = simulate(glob, own, cross, own, arr, sim_p, gates_cfg,
                              arr["warmup"], n_bars - best_cfg["horizon"] - 1)
    m_global = metrics(full_trades)
    log(f"Global: N={m_global['N']} WR={m_global['WR_real']:.1f}% PF={m_global['PF']:.2f}")
    perm = {"real_pf": m_global["PF"], "shuffled_p50": 0, "shuffled_p95": 0, "p_value": 1.0, "n_iter": 0, "skipped": True}
    if not QUICK_MODE: perm = permutation_test(arr, best_cfg)
    boot = {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0, "dd_p5": 0, "dd_p50": 0, "dd_p95": 0, "n_iter": 0, "skipped": True}
    if not QUICK_MODE: boot = bootstrap_block(full_trades)

    print("\n[8/9] Jerárquico + NxN + Margin Ball + Learning frontier...")
    per_asset_exp = {s: [t["net_pnl"]*10000 for t in full_trades if t["sym"] == s] for s in syms}
    asset_counts = {s: len(per_asset_exp[s]) for s in syms}
    exp_mean = {s: float(np.mean(per_asset_exp[s])) if asset_counts[s] > 0 else 0.0 for s in syms}
    mu_exp, tau2_exp, exp_post = fit_hierarchical(exp_mean, asset_counts)
    per_asset_thr = {}
    for s in syms:
        st = [t for t in full_trades if t["sym"] == s]
        if st:
            best_th, best_e = best_cfg["threshold"], -1e9
            for th_try in np.arange(55, 90, 5):
                sub = [t for t in st if t["entry_score"] >= th_try]
                if len(sub) < 5: continue
                e = np.mean([t["net_pnl"] for t in sub]) * 10000
                if e > best_e: best_e = e; best_th = th_try
            per_asset_thr[s] = best_th
        else: per_asset_thr[s] = best_cfg["threshold"]
    mu_th, tau2_th, thr_post = fit_hierarchical(per_asset_thr, asset_counts)
    per_asset = {}
    for s in syms:
        if asset_counts[s] == 0: continue
        n_s = asset_counts[s]; sd = np.std(per_asset_exp[s], ddof=1) if n_s > 1 else 0
        se = sd / np.sqrt(max(n_s, 1))
        per_asset[s] = {"exp_mean": round(float(exp_post.get(s, 0)), 3),
                         "exp_raw": round(float(exp_mean[s]), 3),
                         "exp_ci_low": round(float(exp_post.get(s, 0) - 1.28*se), 3),
                         "exp_ci_high": round(float(exp_post.get(s, 0) + 1.28*se), 3),
                         "threshold_mean": round(float(thr_post.get(s, best_cfg["threshold"])), 1),
                         "threshold_raw": round(float(per_asset_thr[s]), 1),
                         "n_trades": n_s}
    nxn_c, nxn_m = nxn_conditional_matrix(full_trades, glob, syms, threshold=best_cfg["threshold"])
    margin_ball = margin_ball_estimator(full_trades, syms)
    importance = learning_frontier(best_cfg, arr, split_idx) if AQRE_FULL else {
        k: {"drop": 0.0, "keep": True} for k in best_cfg["score_weights"]}

    print("\n[9/9] Manifest + reporte...")
    reg_break = regime_breakdown(full_trades)
    explain = explain_params(best_cfg, arr, split_idx, rng)
    manifest = build_frontier_manifest(full_trades, syms, {"mu_exp": mu_exp, "tau2_exp": tau2_exp},
                                        per_asset, best_cfg, m_global, wf, perm, boot, reg_break,
                                        regime_params, corr_ll, nxn_c, nxn_m, margin_ball,
                                        importance, arr, split_idx, data_hash)
    diags = []
    if m_global["N"] < MIN_TRADES_OK: diags.append(f"❌ N={m_global['N']} < {MIN_TRADES_OK}")
    else: diags.append(f"✅ N={m_global['N']}")
    if m_global["PF"] >= 1.05: diags.append(f"✅ PF={m_global['PF']:.2f}")
    else: diags.append(f"⚠️ PF={m_global['PF']:.2f} < 1.05")
    if wf and wf[-1]["test"]["PF"] < wf[-1]["train"]["PF"] * 0.7:
        diags.append(f"⚠️ WF overfitting")
    if not perm.get("skipped") and perm.get("p_value", 1) > 0.10:
        diags.append(f"⚠️ Permutation p={perm['p_value']:.3f} > 0.10")
    if not boot.get("skipped") and boot.get("pf_p5", 0) < 1.0:
        diags.append(f"⚠️ Bootstrap pf_p5={boot['pf_p5']:.2f} < 1.0")
    n_high = sum(1 for p in per_asset.values() if p["exp_ci_low"] > 0)
    diags.append(f"{'✅' if n_high > 0 else '⚠️'} {n_high} activos con CI80 > 0")
    discarded = [k for k, v in importance.items() if not v["keep"]]
    if discarded: diags.append(f"→ Features descartables: {', '.join(discarded)}")

    recs = []
    best_regime = max(reg_break.items(), key=lambda x: x[1]["Exp"] if x[1]["N"] >= 5 else -999)
    if best_regime[1]["N"] >= 5:
        recs.append(f"Régimen preferente: '{best_regime[0]}' (Exp={best_regime[1]['Exp']:+.3f}%)")
    recs.append(f"Direction global: {best_cfg['direction']}. Threshold: {best_cfg['threshold']:.1f}.")
    if n_high > 0:
        recs.append(f"Activos con edge: {', '.join(s for s, p in per_asset.items() if p['exp_ci_low'] > 0)}")
    else: recs.append("Sin activos con CI80>0: no desplegar capital real.")

    if full_trades:
        pd.DataFrame([{k: v for k, v in t.items() if k != "regime_mask"} for t in full_trades]).to_csv(
            os.path.join(OUT_DIR, "trades.csv"), index=False)
    with open(os.path.join(OUT_DIR, "frontier_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump({"version": "4.0", "data_hash": data_hash, "global": m_global, "split": sp,
                   "hierarchical": {"mu_exp": mu_exp, "tau2_exp": tau2_exp},
                   "per_asset": per_asset, "regime_params": regime_params,
                   "walk_forward": wf, "permutation": perm, "bootstrap": boot,
                   "regime_breakdown": reg_break, "feature_importance": importance,
                   "diagnostics": diags}, f, indent=2, default=str)
    write_report(os.path.join(OUT_DIR, "report.txt"),
                 {"split": sp, "manifest": manifest, "explain": explain, "wf": wf,
                  "perm": perm, "boot": boot, "hier": {"mu_exp": mu_exp, "tau2_exp": tau2_exp},
                  "reg_break": reg_break, "regime_params": regime_params, "importance": importance,
                  "lead_corr": corr_ll, "nxn_c": nxn_c, "nxn_m": nxn_m, "margin_ball": margin_ball,
                  "syms": syms, "diags": diags, "recommendations": recs})
    print(f"\n  ✅ trades.csv ({len(full_trades)} trades)")
    print(f"  ✅ frontier_manifest.json ({len(manifest['assets_ranked'])} activos)")
    print(f"  ✅ metrics.json / report.txt")
    print(f"  Tiempo total: {time.time()-t0:.1f}s")
    head("AQRE FRONTIER v4.0 COMPLETADO")

if __name__ == "__main__":
    try: main()
    except Exception:
        print("\n❌ ERROR:"); print(traceback.format_exc())
