#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_alpha_v5.py — Scanner en tiempo real
============================================
Lee manifest.json. Usa aqre_core. NO re-optimiza.
Uso: python scanner_alpha_v5.py [--watch N]
"""
import os, sys, json, time, traceback
from datetime import datetime, timezone
import numpy as np
import pandas as pd

import aqre_core as core

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
MANIFEST_PATH = os.path.join(BASE_DIR, "manifest.json")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

SYMBOLS = [s.strip().upper() for s in os.environ.get(
    "AQRE_SYMBOLS", "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC").split(",") if s.strip()]

def fetch_live(sym: str, need: int = 600) -> pd.DataFrame | None:
    cache = os.path.join(CACHE_DIR, f"{sym}_live.csv")
    old = None
    if os.path.exists(cache):
        try:
            old = pd.read_csv(cache)
            old["timestamp"] = pd.to_datetime(old["timestamp"], errors="coerce")
        except Exception: old = None
    new = core._fetch_okx(sym) or core._fetch_binance(sym)
    if new is None: return old
    new = core._normalize(new)
    if old is not None:
        new = pd.concat([old, new], ignore_index=True)\
                .drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    new.tail(max(need*3, 2000)).to_csv(cache, index=False)
    return new.tail(need).reset_index(drop=True)

def scan(manifest: dict, data: dict) -> list:
    cfg = manifest["params_global"]
    sc_w = manifest["score_weights"]; gw = manifest["global_weights"]
    gates_th = manifest["gate_thresholds"]
    syms = sorted(data.keys())
    common = None
    for s in syms:
        tset = set(data[s]["timestamp"].values)
        common = tset if common is None else (common & tset)
    common = sorted(common)
    if len(common) < 250: return []
    for s in syms:
        data[s] = data[s][data[s]["timestamp"].isin(common)].reset_index(drop=True)

    sc = {}; gt = {}
    for s in syms: sc[s], gt[s], _ = core.compute_features(data[s])
    _, own = core.build_own(sc, sc_w)
    _, cross = core.compute_pairwise(np.stack([data[s]["close"].values for s in syms]).astype(np.float32), own)
    g = core.compute_global(own, cross, gw["own"], gw["cross"], cfg["k_sep"])
    gates = core.build_gates(gt)

    i = g.shape[1] - 1
    if i < 250: return []
    scores = g[:, i]
    srt = np.argsort(-scores)
    out = []
    for rank, si in enumerate(srt):
        si = int(si); s = syms[si]
        score = float(scores[si])
        second = float(scores[srt[1]]) if len(srt) > 1 else 0
        margin = score - second if rank == 0 else 0
        gate_v = float(gates["volatility"][si, i])
        gate_l = float(gates["liquidity"][si, i])
        gate_ok = gate_v >= gates_th["vol_min"] and gate_l >= gates_th["liq_min"]
        if score < cfg["threshold"]: state = "ESPERANDO"
        elif not gate_ok: state = "GATE"
        elif rank > 0: state = "PREPARANDO"
        elif margin < cfg["margin_min"]: state = "PREPARANDO"
        else: state = "LISTA"
        conf = min(1.0, (score - cfg["threshold"])/30 + margin/30 + 0.3) if state == "LISTA" else 0.0
        pa = manifest["per_asset"].get(s, {})
        out.append({
            "asset": s, "rank": rank+1, "score": round(score, 2), "margin": round(margin, 2),
            "gate_vol": round(gate_v, 1), "gate_liq": round(gate_l, 1), "gate_ok": gate_ok,
            "direction": "LONG" if cfg["direction"] == "long" else "SHORT",
            "state": state, "confidence": round(conf, 2),
            "ci": f"[{pa.get('ci_low', 0):+.1f},{pa.get('ci_high', 0):+.1f}]" if pa else "-",
        })
    return out

def render(signals: list, manifest: dict):
    cfg = manifest["params_global"]
    print()
    print("=" * 100)
    print(f"  SCANNER ALPHA v5  ·  {datetime.now().strftime('%H:%M:%S')}  ·  "
          f"dir={cfg['direction']}  thr={cfg['threshold']:.1f}  margin={cfg['margin_min']:.1f}")
    print("=" * 100)
    print(f"  {'#':>2} {'ASSET':7s} {'STATE':12s} {'DIR':6s} {'SCORE':>7s} {'MARG':>6s} "
          f"{'GATE_V':>7s} {'GATE_L':>7s} {'CONF':>5s} {'CI80':>16s}")
    print("-" * 100)
    for r in signals:
        print(f"  {r['rank']:>2} {r['asset']:7s} {r['state']:12s} {r['direction']:6s} "
              f"{r['score']:>7.2f} {r['margin']:>6.2f} {r['gate_vol']:>7.1f} "
              f"{r['gate_liq']:>7.1f} {r['confidence']:>5.2f} {r['ci']:>16s}")
    print("-" * 100)
    ready = [r for r in signals if r["state"] == "LISTA"]
    if ready:
        print(f"\n  ✅ {len(ready)} señal(es) LISTA(S):")
        for r in ready:
            print(f"     → {r['direction']} {r['asset']}  score={r['score']}  conf={r['confidence']}")
    else:
        print(f"\n  ⏸ Sin señales LISTA.")
    print()

def main():
    if "--test" in sys.argv:
        print("Self-test scanner…")
        np.random.seed(42)
        manifest = {"params_global": {"direction": "short", "threshold": 60, "margin_min": 5,
                                       "k_sep": 0.09, "horizon": 30, "cooldown": 15,
                                       "sl_atr": 1.5, "tp_atr": 2.5, "be_atr": 1.2, "trail": "none",
                                       "entry_type": "confirm", "cost_bps": 20, "intra_bar": "conservative"},
                    "score_weights": {k: 0.2 for k in ["momentum","trend","volume","weakness","structure"]},
                    "global_weights": {"own": 0.4, "cross": 0.4, "sep": 0.2},
                    "gate_thresholds": {"vol_min": 0.5, "liq_min": 0.3},
                    "per_asset": {"BTC": {"ci_low": -22.0, "ci_high": 0.5},
                                   "ETH": {"ci_low": -35.0, "ci_high": -25.0}}}
        t0 = pd.Timestamp("2026-12-09 20:00:00")
        df = pd.DataFrame({
            "timestamp": [t0 + pd.Timedelta(minutes=i) for i in range(600)],
            "open": 100 + np.cumsum(np.random.randn(600) * 0.1),
            "high": 101 + np.cumsum(np.random.randn(600) * 0.1),
            "low":   99 + np.cumsum(np.random.randn(600) * 0.1),
            "close":100 + np.cumsum(np.random.randn(600) * 0.1),
            "volume": np.random.rand(600) * 1000 + 500,
        })
        data = {"BTC": df.copy(), "ETH": df.copy()}
        sig = scan(manifest, data)
        assert len(sig) == 2
        print("✅ Self-test PASSED")
        return

    if not os.path.exists(MANIFEST_PATH):
        print(f"❌ No existe {MANIFEST_PATH}. Ejecuta backtester_v5.py primero.")
        return
    with open(MANIFEST_PATH) as f: manifest = json.load(f)

    deploy = manifest.get("deploy", {})
    if not deploy.get("ready", False):
        print("⚠️  El manifest NO está READY.")
        print(f"   Motivo: {deploy.get('reason', 'desconocido')}")
        print("   Puedes usar el scanner para observación, NO para ejecutar capital.\n")

    watch = False; interval = 60
    if "--watch" in sys.argv:
        watch = True
        try: interval = int(sys.argv[sys.argv.index("--watch")+1])
        except Exception: interval = 60

    while True:
        t0 = time.time()
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Cargando velas…")
        data = {}
        for s in SYMBOLS:
            try:
                df = fetch_live(s)
                if df is not None and len(df) >= 250: data[s] = df
            except Exception as e:
                print(f"  [{s}] {e}")
        if len(data) < 2:
            print("  ❌ Datos insuficientes.")
            if not watch: return
            time.sleep(interval); continue
        signals = scan(manifest, data)
        if not signals:
            print("  ❌ No se pudieron calcular señales.")
            if not watch: return
            time.sleep(interval); continue
        render(signals, manifest)
        print(f"  Tiempo: {time.time()-t0:.1f}s")
        if not watch: return
        try: time.sleep(max(1, interval - (time.time()-t0)))
        except KeyboardInterrupt: print("\nDetenido."); return

if __name__ == "__main__":
    try: main()
    except Exception:
        print("\n❌ ERROR:"); traceback.print_exc()
