#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtester_v5.py — Framework de investigación cuantitativa
=========================================================
Orquesta: split 60/20/20, optimización train+val, WFO anchored,
test one-shot, permutation, bootstrap, DSR, EB, TP optimize, BE analysis,
time-of-day, leakage audit, deploy gate.
"""
import os, sys, json, time, math, hashlib, traceback
from datetime import datetime, timezone
import numpy as np
import pandas as pd

import aqre_core as core

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
CACHE = os.path.join(BASE_DIR, "cache")
OUT = BASE_DIR

SEED = 42
SYMBOLS = [s.strip().upper() for s in os.environ.get(
    "AQRE_SYMBOLS", "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC").split(",") if s.strip()]
DAYS = int(os.environ.get("AQRE_DAYS", "7"))
FORCE = os.environ.get("AQRE_FORCE_DL", "0") == "1"
FULL = os.environ.get("AQRE_FULL", "0") == "1"

N_RANDOM = 80
N_LOCAL = 20
N_PERM = 100
N_BOOT = 300
N_FOLDS = 4
MIN_TEST_TRADES = 15
MIN_VAL_TRADES = 10

RANGES = {
    "threshold": (55.0, 90.0), "margin_min": (0.0, 20.0),
    "cooldown": (5, 50), "horizon": (15, 60),
    "sl_atr": (1.2, 3.5), "tp_atr": (1.5, 5.0), "be_atr": (1.0, 2.5),
    "k_sep": (0.05, 0.15), "gate_vol_min": (0.3, 0.7), "gate_liq_min": (0.2, 0.6),
}
CATEG = {"trail": ["none", "after_be", "immediate"],
         "entry_type": ["immediate", "confirm", "breakout"],
         "direction": ["short", "long"]}

def _log(m): print(f"  {m}", flush=True)

# ══════════════════════════════════════════════════════════════════════════
#  PREPARE
# ══════════════════════════════════════════════════════════════════════════
def prepare(data: dict) -> dict:
    syms = sorted(data.keys())
    sc, gt, raw, reg = {}, {}, {}, {}
    for s in syms:
        sc[s], gt[s], raw[s] = core.compute_features(data[s])
        reg[s] = core.compute_regimes(data[s])
    close = np.stack([data[s]["close"].values for s in syms]).astype(np.float32)
    high  = np.stack([data[s]["high"].values for s in syms]).astype(np.float32)
    low   = np.stack([data[s]["low"].values for s in syms]).astype(np.float32)
    atr   = np.stack([raw[s]["atr"] for s in syms]).astype(np.float32)
    ts = data[syms[0]]["timestamp"]
    if pd.api.types.is_datetime64_any_dtype(ts):
        ts_i = (ts.astype("int64") // 1_000_000).values.astype(np.int64)
    else:
        ts_i = ts.values.astype(np.int64)
    return {
        "syms": syms, "sc_comps": sc, "gt_comps": gt,
        "close": close, "high": high, "low": low, "atr": atr,
        "ts": ts_i, "n_bars": close.shape[1], "warmup": core.WARMUP_BARS,
        "gates": core.build_gates(gt),
        "regimes": {rk: np.stack([reg[s][rk] for s in syms]) for rk in core.REGIMES},
        "cost_bps": core.DEFAULT_COST_BPS, "intra_bar": "conservative",
    }

def auto_split(n_bars: int) -> dict | None:
    warmup = core.WARMUP_BARS
    usable = n_bars - warmup - 60
    if usable < 1500: return None
    return {
        "warmup": warmup,
        "train_end": warmup + int(usable * 0.60),
        "val_end":   warmup + int(usable * 0.80),
        "test_end":  n_bars - 60,
    }

# ══════════════════════════════════════════════════════════════════════════
#  SAMPLE + OPTIMIZE
# ══════════════════════════════════════════════════════════════════════════
def sample_cfg(rng) -> dict:
    cfg = {}
    for k, (lo, hi) in RANGES.items():
        cfg[k] = int(rng.integers(int(lo), int(hi)+1)) if k in ("cooldown","horizon") else float(rng.uniform(lo, hi))
    for k, opts in CATEG.items(): cfg[k] = str(rng.choice(opts))
    cfg["be_atr"] = max(cfg["be_atr"], 1.0)
    if cfg["be_atr"] >= 1.5 and rng.random() < 0.4: cfg["trail"] = "none"
    if cfg["trail"] != "none": cfg["sl_atr"] = max(cfg["sl_atr"], 2.0)
    sw = rng.dirichlet(np.ones(5))
    cfg["score_weights"] = dict(zip(["momentum","trend","volume","weakness","structure"], sw.tolist()))
    gw = rng.dirichlet(np.ones(3))
    cfg["global_weights"] = {"own": float(gw[0]), "cross": float(gw[1]), "sep": float(gw[2])}
    cfg["cost_bps"] = core.DEFAULT_COST_BPS
    cfg["intra_bar"] = "conservative"
    return cfg

def optimize(arr, splits, rng):
    cands = []
    for _ in range(N_RANDOM):
        c = sample_cfg(rng)
        cands.append((core.evaluate_train_val(arr, c, splits)["score"], c))
    cands.sort(key=lambda x: x[0], reverse=True)
    if cands[0][0] < 0: return None, cands[:5]
    best = dict(cands[0][1]); best_s = cands[0][0]
    for _ in range(N_LOCAL):
        c = dict(best)
        k = rng.choice(list(RANGES.keys()))
        lo, hi = RANGES[k]; st = (hi-lo) * 0.08 * rng.normal()
        c[k] = int(np.clip(c[k]+st, lo, hi)) if k in ("cooldown","horizon") else float(np.clip(c[k]+st, lo, hi))
        s = core.evaluate_train_val(arr, c, splits)["score"]
        if s > best_s: best = c; best_s = s
    return best, cands[:5]

# ══════════════════════════════════════════════════════════════════════════
#  WFO ANCHORED
# ══════════════════════════════════════════════════════════════════════════
def wfo_anchored(arr, splits, base_cfg, rng, n_folds=N_FOLDS) -> list:
    wf_start = splits["val_end"]
    wf_end   = splits["test_end"]
    span = wf_end - wf_start
    fold_sz = span // n_folds
    out = []
    for f in range(n_folds):
        fs = wf_start + f * fold_sz
        fe = fs + fold_sz if f < n_folds - 1 else wf_end
        # Re-opt sobre [warmup, fs) con 80/20 interno
        warmup = splits["warmup"]
        tr_end = fs - int((fs - warmup) * 0.20)
        sub = {"warmup": warmup, "train_end": tr_end, "val_end": fs, "test_end": fs}
        # 30 samples rápidos
        best_s = -1e9; best_c = base_cfg
        for _ in range(30):
            c = sample_cfg(rng)
            s = core.evaluate_train_val(arr, c, sub)["score"]
            if s > best_s: best_s = s; best_c = c
        cfg_f = best_c if best_s > 0 else base_cfg
        _, _, g = core._glob_for(arr, cfg_f)
        gates_cfg = {"vol_min": cfg_f["gate_vol_min"], "liq_min": cfg_f["gate_liq_min"]}
        te = core.simulate(g, arr, cfg_f, gates_cfg, fs, fe)
        out.append({"fold": f+1, "test": core.metrics(te), "score": round(float(best_s), 4)})
    return out

# ══════════════════════════════════════════════════════════════════════════
#  REPORT
# ══════════════════════════════════════════════════════════════════════════
def write_report(path: str, M: dict):
    L = []
    def w(s=""): L.append(s)
    def block(t): w("="*76); w(t.center(76)); w("="*76)

    block("AUTOCODE FRAMEWORK v5.0 — INFORME CIENTÍFICO")
    w(f"Generado: {M['generated_at']}")
    w(f"Training hash: {M['training_hash']}")
    w()

    w("## 1) SPLIT")
    sp = M["split"]
    w(f"  train: [{sp['warmup']}, {sp['train_end']})  bars={sp['train_end']-sp['warmup']}")
    w(f"  val  : [{sp['train_end']}, {sp['val_end']})  bars={sp['val_end']-sp['train_end']}")
    w(f"  test : [{sp['val_end']}, {sp['test_end']})   bars={sp['test_end']-sp['val_end']}")
    w()

    w("## 2) PARÁMETROS GLOBALES")
    for k in ["threshold","margin_min","cooldown","horizon","sl_atr","tp_atr","be_atr",
              "trail","entry_type","direction","k_sep","cost_bps"]:
        w(f"  {k:14s} = {M['params_global'][k]}")
    w(f"  score_weights  : {M['score_weights']}")
    w(f"  global_weights : {M['global_weights']}")
    w()

    w("## 3) MÉTRICAS GLOBALES (TEST, una sola vez)")
    m = M["global_test"]
    w(f"  N            : {m['N']}")
    w(f"  WR_all       : {m['WR_all']}%  (BE en denominador)")
    w(f"  WR_ex_BE     : {m['WR_ex_BE']}%")
    w(f"  PF           : {m['PF']}{'  (N/A, sin pérdidas)' if m['PF_inf'] else ''}")
    w(f"  Exp_bps      : {m['Exp_bps']:+.3f}")
    w(f"  DD           : {m['DD']}%")
    w(f"  Sharpe       : {m['Sharpe']}")
    w(f"  Sortino      : {m['Sortino']}")
    w(f"  Calmar       : {m['Calmar']}")
    w(f"  GP / GL      : {m['GP']:.6f} / {m['GL']:.6f}")
    w(f"  BE_rate      : {m['BE_rate']}%  "
      f"(protect={m['BE_protect']}, winner={m['BE_winner']}, loss={m['BE_loss']})")
    w()

    w("## 4) VALIDACIÓN")
    for f in M["validation"]["walk_forward"]:
        t = f["test"]
        w(f"  Fold {f['fold']}: N={t['N']:>3d} PF={t['PF']!s:>6s} "
          f"Exp={t['Exp_bps']:>+7.3f}bps  (score_opt={f['score']:+.4f})")
    p = M["validation"]["permutation"]
    w(f"  Permutation : real_PF={p['real_pf']} p_value={p['p_value']} (n={p['n_iter']})")
    b = M["validation"]["bootstrap"]
    w(f"  Bootstrap   : PF p5/p50/p95 = {b['pf_p5']}/{b['pf_p50']}/{b['pf_p95']}")
    w(f"  Deflated SR : {M['validation']['deflated_sharpe']}")
    if M["validation"]["ts_cv"]:
        w("  TimeSeriesCV:")
        for f in M["validation"]["ts_cv"]:
            t = f["test"]
            w(f"    Fold {f['fold']}: N={t['N']:>3d} PF={t['PF']!s:>6s} Exp={t['Exp_bps']:>+7.3f}bps")
    w()

    w("## 5) LEAKAGE AUDIT")
    for k, v in M["leakage_audit"].items():
        if k == "all_pass": continue
        w(f"  {'✅' if v else '❌'} {k}")
    w(f"  → all_pass = {M['leakage_audit']['all_pass']}")
    w()

    w("## 6) JERÁRQUICO (Empirical Bayes)")
    h = M["hierarchical"]
    w(f"  mu = {h['mu']:+.3f} bps   tau2 = {h['tau2']:.3f}")
    w(f"  {'Activo':8s} {'N':>4s} {'Exp_post':>10s} {'CI80':>22s} {'Conf':>6s}")
    for s, d in M["per_asset"].items():
        w(f"  {s:8s} {d['n_trades']:>4d} {d['exp_bps']:>+10.3f}  "
          f"[{d['ci_low']:>+8.3f},{d['ci_high']:>+8.3f}]  {d['confidence']:>6s}")
    w()

    w("## 7) TP OPTIMIZE (empírico por percentiles de MFE)")
    tp = M["tp_levels"]
    w(f"  TP_escape   : {tp['escape']} bps")
    w(f"  TP_mid      : {tp['mid']} bps")
    w(f"  TP_extended : {tp['extended']} bps")
    w()

    w("## 8) BE ANALYSIS (5 variantes)")
    for name, m_ in M["be_analysis"].items():
        w(f"  {name:22s} N={m_['N']:>3d} PF={m_['PF']!s:>6s} WR={m_['WR_all']:>5.1f}% "
          f"Exp={m_['Exp_bps']:>+7.3f}bps DD={m_['DD']:>6.2f}%")
    w()

    w("## 9) TIMING Y DISTRIBUCIONES")
    ts = M["timing"]
    w(f"  T1→T2 (bars) : {ts['T1_T2']}")
    w(f"  Duración     : {ts['bars']}")
    w(f"  PnL percentiles (bps): {M['distributions']['pnl_bps']}")
    w(f"  Duración percentiles : {M['distributions']['dur']}")
    w()

    w("## 10) ANÁLISIS POR HORA (UTC)")
    for h, d in M["time_of_day"].items():
        w(f"  {h}: N={d['N']:>2d} Exp={d['Exp_bps']:>+7.2f}bps WR={d['WR']:>5.1f}%")
    w()

    w("## 11) FEATURE IMPORTANCE (permutation)")
    for f, v in M["feature_importance"].items():
        w(f"  {f:12s} drop={v['mean_drop']:+.4f}±{v['std_drop']:.4f}  {'KEEP' if v['keep'] else 'DISCARD'}")
    w()

    w("## 12) DEPLOY GATE")
    dg = M["deploy"]
    w(f"  ready      : {dg['ready']}")
    w(f"  reason     : {dg['reason']}")
    w(f"  checks     :")
    for k, v in dg["checks"].items():
        w(f"    {'✅' if v else '❌'} {k}")
    w()

    block("FIN")
    with open(path, "w", encoding="utf-8") as f: f.write("\n".join(L))

# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    if "--test" in sys.argv:
        print("Self-test…")
        np.random.seed(42)
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(np.arange(400) * 60000 + 1700000000000, unit="ms"),
            "open": 100 + np.cumsum(np.random.randn(400) * 0.1),
            "high": 101 + np.cumsum(np.random.randn(400) * 0.1),
            "low":   99 + np.cumsum(np.random.randn(400) * 0.1),
            "close":100 + np.cumsum(np.random.randn(400) * 0.1),
            "volume": np.random.rand(400) * 1000 + 500,
        })
        sc, gt, raw = core.compute_features(df)
        assert "momentum" in sc and "volatility" in gt
        assert core.metrics([])["PF"] == 0.0
        assert core.deflated_sharpe(np.random.randn(100), 50) != 0.0
        print("✅ Self-test PASSED")
        return

    print("="*76); print("  AUTOCODE FRAMEWORK v5.0".center(76)); print("="*76)
    t0 = time.time(); rng = np.random.default_rng(SEED)

    print("\n[1/8] Descarga…")
    data = core.load_panel(SYMBOLS, DAYS, CACHE, force=FORCE)
    if data is None:
        print("  ❌ Datos insuficientes"); return
    syms = sorted(data.keys()); n_bars = len(data[syms[0]])
    for s in syms: _log(f"{s:6s}: {len(data[s]):6d}")
    h = hashlib.sha256()
    for s in syms: h.update(data[s].values.tobytes())
    hash_ = h.hexdigest()[:16]

    print("\n[2/8] Features + regímenes…")
    arr = prepare(data)

    print("\n[3/8] Split 60/20/20…")
    splits = auto_split(n_bars)
    if splits is None:
        print(f"  ❌ Insuficientes barras ({n_bars}). Mínimo ~1800."); return
    _log(f"train=[{splits['warmup']},{splits['train_end']}) "
         f"val=[{splits['train_end']},{splits['val_end']}) "
         f"test=[{splits['val_end']},{splits['test_end']})")

    print("\n[4/8] Optimización (train+val, test intacto)…")
    cfg, cands = optimize(arr, splits, rng)
    if cfg is None:
        print("\n  🚫 Ninguna config con score>0 en train+val. NO DEPLOY.")
        print(f"  Top-5 scores: {[round(c[0],3) for c in cands[:5]]}")
        return
    _log(f"Best score={cands[0][0]:.4f} thr={cfg['threshold']:.1f} dir={cfg['direction']} "
         f"be={cfg['be_atr']:.2f} sl={cfg['sl_atr']:.2f} tp={cfg['tp_atr']:.2f}")

    print("\n[5/8] Test one-shot…")
    _, _, g = core._glob_for(arr, cfg)
    gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
    te_t = core.simulate(g, arr, cfg, gates_cfg, splits["val_end"], splits["test_end"])
    m_test = core.metrics(te_t)
    _log(f"N={m_test['N']} PF={m_test['PF']} Exp={m_test['Exp_bps']:+.3f}bps WR_all={m_test['WR_all']}%")

    print("\n[6/8] Validación…")
    wf = wfo_anchored(arr, splits, cfg, rng)
    perm = core.permutation_test(arr, cfg, splits, n_iter=N_PERM)
    boot = core.bootstrap_block(te_t, n_iter=N_BOOT)
    _log(f"Perm p={perm['p_value']}  Boot p5={boot['pf_p5']}")
    equity_rets = np.array([t["net"] for t in te_t])
    dsr = core.deflated_sharpe(equity_rets, n_trials=N_RANDOM + N_LOCAL)
    ts_cv = core.ts_cv(arr, cfg, splits, n_splits=4)
    leak = core.audit_leakage(arr, splits, cfg)

    print("\n[7/8] Análisis extendido…")
    per_asset_trades = {}
    for t in te_t:
        per_asset_trades.setdefault(t["sym"], []).append(t)
    exp_vals = {}; counts = {}
    for s in syms:
        ts_ = per_asset_trades.get(s, [])
        exp_vals[s] = float(np.mean([t["net"] for t in ts_]))*10000 if ts_ else 0.0
        counts[s] = len(ts_)
    mu, tau2, post = core.empirical_bayes(exp_vals, counts)
    per_asset = {}
    for s in syms:
        if counts[s] == 0: continue
        pnls = [t["net"]*10000 for t in per_asset_trades[s]]
        se = (np.std(pnls, ddof=1)/np.sqrt(counts[s])) if counts[s] > 1 else 0
        pm = post[s]
        conf = "high" if (pm - 1.28*se) > 0 else ("medium" if pm > 0 else "low")
        per_asset[s] = {
            "n_trades": counts[s], "exp_bps": round(float(pm), 3),
            "ci_low": round(float(pm - 1.28*se), 3),
            "ci_high": round(float(pm + 1.28*se), 3),
            "confidence": conf,
        }
    tp_levels = core.optimize_tp_levels(te_t)
    be_variants = core.be_analysis(te_t, arr, cfg, gates_cfg, splits)
    time_of_day = core.time_of_day_analysis(te_t)
    timing = core.timing_stats(te_t)
    dists = core.distributions(te_t)
    feat_imp = core.permutation_importance(arr, cfg, splits, n_perm=10) if FULL else {
        k: {"mean_drop": 0.0, "std_drop": 0.0, "keep": True} for k in cfg["score_weights"]}

    print("\n[8/8] Deploy gate + reporte…")
    n_high = sum(1 for d in per_asset.values() if d["confidence"] == "high")
    checks = {
        "N_test>=15": m_test["N"] >= MIN_TEST_TRADES,
        "PF>1": m_test["PF"] != "inf" and m_test["PF"] > 1.0,
        "Exp>0": m_test["Exp_bps"] > 0,
        "perm_p<0.10": perm["p_value"] < 0.10,
        "boot_p5>1": boot["pf_p5"] > 1.0,
        "DSR>0": dsr > 0,
        "n_high>0": n_high > 0,
        "leakage_clean": leak["all_pass"],
    }
    ready = all(checks.values())
    reasons = [k for k, v in checks.items() if not v]

    manifest = {
        "version": "5.0", "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_hash": hash_,
        "split": splits, "params_global": cfg,
        "score_weights": cfg["score_weights"],
        "global_weights": cfg["global_weights"],
        "gate_thresholds": {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]},
        "per_asset": per_asset,
        "hierarchical": {"mu": mu, "tau2": tau2},
        "validation": {
            "walk_forward": wf, "permutation": perm, "bootstrap": boot,
            "deflated_sharpe": round(dsr, 4), "ts_cv": ts_cv,
        },
        "leakage_audit": leak,
        "management": {
            "sl_atr": cfg["sl_atr"], "tp_atr": cfg["tp_atr"],
            "be_atr": cfg["be_atr"], "trail": cfg["trail"],
            "cooldown": cfg["cooldown"], "horizon": cfg["horizon"],
        },
        "tp_levels": tp_levels, "be_analysis": be_variants,
        "timing": timing, "distributions": dists,
        "time_of_day": time_of_day,
        "feature_importance": feat_imp,
        "global_test": m_test,
        "deploy": {"ready": ready, "reason": "OK" if ready else "; ".join(reasons), "checks": checks},
    }

    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    write_report(os.path.join(OUT, "report.txt"), manifest)

    print(f"\n  ✅ manifest.json  (deploy={'READY' if ready else 'NOT READY'})")
    print(f"  ✅ report.txt")
    if not ready:
        print(f"  🚫 {', '.join(reasons)}")
    print(f"\n  Tiempo total: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    try: main()
    except Exception:
        print("\n❌ ERROR:"); traceback.print_exc()
