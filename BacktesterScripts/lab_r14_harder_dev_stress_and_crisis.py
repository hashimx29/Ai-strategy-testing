"""ROUND 14: Harder DEV Stress Audit (1x-3.5x Costs, Bootstrap, DSR, Bucket Perturbation) + Crisis/Asian24h Lab.

STRICTLY 2018-01-01 .. 2021-12-31 UTC DEV ONLY! Zero peeking at 2022-2023! Vault >=2024 sealed!
Tests:
  1. AW_MASTER_20 | BktBal | Raw (1.10x) & EW | Raw (0.68x) stress ladder:
     - 1.0x, 1.5x, 2.0x, 2.5x, 3.0x, 3.5x REAL Dukascopy spreads!
     - Year-by-year (2018, 2019, 2020, 2021) Net, Mo%, & yrDD on fresh $100!
     - Worst Day / Week / Month / Longest Underwater Streak / Monthly Win%!
     - 10,000-trial Stationary Block Bootstrap (block=10 trading days) @ 2x real costs!
     - Deflated Sharpe Ratio (DSR, Bailey & Lopez de Prado 2014) w/ N_trials=450!
     - 1,000 random bucket-weight perturbations (+-35% around 25/12/22/18/18/5)!
     - Exact Geometric Compounding vs Fixed-$100-Base!
  2. Round 14 Crisis-Regime Plateau (vr_th in {1.15,1.25,1.35}, hold in {3,5,7}) +
     Cross-Asset Stress Reversal on US30 + Asian(00-07UTC)->48h Multi-Day FX/Commodity BO!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip, _sp
from BacktesterScripts.promax_holdout_2022_2023 import NORM_SYMS, _trade_metrics
from BacktesterScripts.step1b_exact_base6_replication_dev_2x import DAYS_DEV, DEV_END, DEV_START, _daily, _dstats
from BacktesterScripts.dev_freeze_aw_master_20 import MASTER_META, _bucket_rp
from BacktesterScripts.lab_r10_causal_crabel_and_plateaus_dev_2x import _d1, r_stress2
from BacktesterScripts.lab_r13_dev_upgrade_and_loo import r_crisis_regime

OUT_JSON = REPO_ROOT / "reports" / "lab_r14_harder_dev_stress_and_crisis.json"


def _dsr(rets: np.ndarray, n_trials: int = 450) -> tuple[float, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio on monthly returns."""
    t = len(rets)
    sd = float(np.std(rets, ddof=1))
    if t < 6 or sd <= 0:
        return 0.0, 0.0
    sr_m = float(np.mean(rets)) / sd
    sk = float(pd.Series(rets).skew())
    ku = float(pd.Series(rets).kurtosis()) + 3.0
    euler = 0.5772156649
    sr0 = float(np.sqrt(1.0 / max(t - 1, 1)) * ((1.0 - euler) * norm.ppf(1.0 - 1.0 / n_trials) + euler * norm.ppf(1.0 - 1.0 / (n_trials * np.e))))
    denom = np.sqrt(max(1.0 - sk * sr_m + ((ku - 1.0) / 4.0) * sr_m * sr_m, 1e-8))
    z = (sr_m - sr0) * np.sqrt(t - 1) / denom
    return round(sr_m * np.sqrt(12.0), 3), round(float(norm.cdf(z)), 4)


def _block_bs(darr: np.ndarray, n_sim: int = 10000, blk: int = 10) -> dict:
    rng = np.random.default_rng(42)
    n = len(darr)
    n_blk = int(np.ceil(n / blk))
    mos, dds = np.empty(n_sim), np.empty(n_sim)
    for b in range(n_sim):
        starts = rng.integers(0, n - blk + 1, size=n_blk)
        idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:n]
        sim = darr[idx]
        eq = STARTING_EQ + np.cumsum(sim)
        pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
        dds[b] = float(abs(((eq - pk) / np.maximum(pk, STARTING_EQ) * 100.0).min()))
        mos[b] = float(sim.sum()) / 48.0
    return {
        "p_pos": round(float((mos > 0).mean()), 4),
        "p_mo_ge_3": round(float((mos >= 3.0).mean()), 4),
        "p_dd_le_10": round(float((dds <= 10.0).mean()), 4),
        "med_mo": round(float(np.median(mos)), 2),
        "p05_mo": round(float(np.percentile(mos, 5)), 2),
        "med_dd": round(float(np.median(dds)), 2),
        "p95_dd": round(float(np.percentile(dds, 95)), 2),
    }


def _asian_48h(sym: str, cm: float, hold_h: int = 36) -> list:
    df, _ = load_bars(sym, 60, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-01-01", tz="UTC")) & (df.index < DEV_END)].copy()
    days = df.index.normalize()
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=(sym in NORM_SYMS))
    pm = PositionManager(PositionManagerConfig(f"AS48_{sym}", 901, "backtester", STARTING_EQ), eng)
    h_all = df["high"].to_numpy(); l_all = df["low"].to_numpy(); o_all = df["open"].to_numpy(); c_all = df["close"].to_numpy()
    sp_all = df["spread"].to_numpy() if "spread" in df.columns else None
    ts_all = df.index
    hrs = ts_all.hour
    pos_map = {t: i for i, t in enumerate(ts_all)}
    next_free = 0
    for d, g in df.groupby(days, sort=True):
        if d < DEV_START or d >= DEV_END:
            continue
        asia = g[(g.index.hour >= 0) & (g.index.hour < 7)]
        if len(asia) < 4:
            continue
        ah, al = float(asia["high"].max()), float(asia["low"].min())
        rng = ah - al
        if rng <= 0:
            continue
        sess = g[(g.index.hour >= 7) & (g.index.hour < 16)]
        for ts2, r2 in sess.iterrows():
            pi = pos_map[ts2]
            if pi < next_free:
                continue
            dr = 1 if float(r2["close"]) > ah else (-1 if float(r2["close"]) < al else 0)
            if dr != 0 and pi + 1 < len(df):
                ei = pi + 1
                entry = float(o_all[ei])
                sl_px = al if dr == 1 else ah
                if dr * (entry - sl_px) <= 0:
                    break
                xi = min(len(df) - 1, ei + hold_h)
                xp, rsn = float(c_all[xi]), f"t{hold_h}h"
                for k in range(ei, xi + 1):
                    hit = eng.resolve_bar_exit(dr, float(o_all[k]), float(h_all[k]), float(l_all[k]), sl_px, None)
                    if hit is not None:
                        xp, xi, rsn = hit[0], k, hit[1]
                        break
                ds = d.strftime("%Y-%m-%d")
                if pm.request_signal_slot(sym, ds):
                    lots, ru, er_r = pm.calculate_position_size(sym, entry, sl_px, 0.01)
                    pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, entry, xp, lots, ts_all[ei], ts_all[xi], rsn, sl_px, None, _sp(sp_all, ei, sym), _sp(sp_all, xi, sym), risk_usd_override=ru), er_r, ru)
                    next_free = xi + 1
                break
    return pm.trades


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    frozen = json.loads((REPO_ROOT / "reports" / "dev_frozen_aw_master_2018_2021.json").read_text())
    cfg_bal = frozen["portfolios"]["AW_MASTER_20__BktBal__Raw"]
    cfg_ew = frozen["portfolios"]["AW_MASTER_20__EW__Raw"]
    cols = cfg_bal["cols"]
    w_bal = cfg_bal["weights"]
    sc_bal = cfg_bal["sc2_d"]
    w_ew = cfg_ew["weights"]
    sc_ew = cfg_ew["sc2_d"]

    print(f"=== 1. HARDER DEV STRESS AUDIT: AW_MASTER_20 BktBal (sc={sc_bal:.2f}x) & EW (sc={sc_ew:.2f}x) ===", flush=True)
    cost_ladder = {}
    df_by_cm = {}
    for cm in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        dfc = pd.DataFrame({c: _daily(_clip(MASTER_META[c][2](cm), DEV_START, DEV_END, True)) for c in cols})
        df_by_cm[cm] = dfc
        pb = sum(dfc[c] * w_bal[c] for c in cols) * sc_bal
        pe = sum(dfc[c] * w_ew[c] for c in cols) * sc_ew
        sb, se = _dstats(pb), _dstats(pe)
        print(f"  Cost {cm:.1f}x | BktBal: {sb['mo']:+5.2f}%/m dDD={sb['dDD']:5.2f}% Sh={sb['sh']:+.2f} Cal={sb['cal']:+.2f} | EW: {se['mo']:+5.2f}%/m dDD={se['dDD']:5.2f}% Sh={se['sh']:+.2f} Cal={se['cal']:+.2f}")
        cost_ladder[f"{cm:.1f}x"] = {"BktBal": sb, "EW": pe.sum() and se}

    # Detailed 2.0x stats
    d2 = df_by_cm[2.0]
    p2 = sum(d2[c] * w_bal[c] for c in cols) * sc_bal
    ms = p2.resample("ME").sum().to_numpy(dtype=float)
    sr_ann, dsr_p = _dsr(ms, n_trials=450)
    bs = _block_bs(p2.to_numpy(dtype=float), 10000, 10)
    # Geometric compounding
    g_eq = STARTING_EQ * np.cumprod(1.0 + p2.to_numpy(dtype=float) / STARTING_EQ)
    g_pk = np.maximum.accumulate(np.insert(g_eq, 0, STARTING_EQ))[1:]
    g_dd = float(abs(((g_eq - g_pk) / np.maximum(g_pk, STARTING_EQ) * 100.0).min()))
    g_mo = ((g_eq[-1] / STARTING_EQ) ** (1.0 / 48.0) - 1.0) * 100.0
    # Worst streaks
    eq = STARTING_EQ + np.cumsum(p2.to_numpy(dtype=float))
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    uw = (eq < pk)
    max_uw, cur = 0, 0
    for u in uw:
        cur = cur + 1 if u else 0
        max_uw = max(max_uw, cur)
    wk = p2.resample("W").sum()
    print(f"\n  --- 2.0x DEEP RISK AUDIT (AW_MASTER_20 BktBal @ {sc_bal:.2f}x) ---")
    print(f"    Additive: {p2.sum()/48.0:+.2f}%/m (${STARTING_EQ+p2.sum():.1f}) | Geometric Compound: {g_mo:+.2f}%/m (${g_eq[-1]:.1f}), gDD={g_dd:.2f}%")
    print(f"    DSR (N=450 trials): annSh={sr_ann:+.2f}, p(skill>0)={dsr_p:.4f}")
    print(f"    10k Block-BS (b=10d): P(>0)={bs['p_pos']:.3f}, P(mo>=3%)={bs['p_mo_ge_3']:.3f}, P(dDD<=10%)={bs['p_dd_le_10']:.3f}, med={bs['med_mo']:+.2f}%/m, p95_DD={bs['p95_dd']:.1f}%")
    print(f"    Worst Day: ${p2.min():+.2f} | Worst Week: ${wk.min():+.2f} | Worst Month: ${ms.min():+.2f} | Best Month: ${ms.max():+.2f} | MoWin%={(ms>0).mean()*100:.1f}% | MaxUW={max_uw}d")
    for yr in (2018, 2019, 2020, 2021):
        ys = p2[p2.index.year == yr]
        yeq = STARTING_EQ + np.cumsum(ys.to_numpy(dtype=float))
        ypk = np.maximum.accumulate(np.insert(yeq, 0, STARTING_EQ))[1:]
        ydd = float(abs(((yeq - ypk) / np.maximum(ypk, STARTING_EQ) * 100.0).min()))
        print(f"    {yr}: ${ys.sum():+6.2f} ({ys.sum()/12.0:+.2f}%/m) | fresh-$100 yrDD={ydd:.2f}%")

    # Bucket-Weight Perturbation Sensitivity (1,000 random draws +-40%)
    rng = np.random.default_rng(7)
    base_caps = np.array([0.25, 0.12, 0.22, 0.18, 0.18, 0.05])
    b_names = ["Equities", "StressRev", "Energy", "Gold", "FX", "Crisis"]
    pmos, pshs = [], []
    for _ in range(1000):
        jit = base_caps * rng.uniform(0.6, 1.4, size=6)
        cm_d = {b_names[i]: float(jit[i]) for i in range(6)}
        wt = _bucket_rp(d2, cols, cm_d)
        px = sum(d2[c] * wt[c] for c in cols) * sc_bal
        sx = _dstats(px)
        pmos.append(sx["mo"]); pshs.append(sx["sh"])
    print(f"    Bucket Perturb (1000 draws ±40%): mo% p10={np.percentile(pmos,10):.2f} med={np.median(pmos):.2f} p90={np.percentile(pmos,90):.2f} | Sh p10={np.percentile(pshs,10):.2f} med={np.median(pshs):.2f}")

    # Round 14 New Tests
    print("\n=== 2. ROUND 14: CRISIS PLATEAU, US30 STRESS-REV, ASIAN->48h (2018-2021 DEV @ 2x!) ===", flush=True)
    r14 = []
    for tg, dm in (("BRENTCMDUSD", "S"), ("US100", "S"), ("US30", "S"), ("XAUUSD", "L")):
        for vr in (1.15, 1.25, 1.35):
            for hd in (3, 5, 7):
                t1 = _clip(r_crisis_regime(tg, dm, 1.0, vr, hd), DEV_START, DEV_END, True)
                t2 = _clip(r_crisis_regime(tg, dm, 2.0, vr, hd), DEV_START, DEV_END, True)
                if len(t1) < 12: continue
                m1, m2 = _trade_metrics(t1, 1.0, 4.0), _trade_metrics(t2, 1.0, 4.0)
                st = _dstats(_daily(t2))
                if m2["pf"] >= 1.15:
                    fl = "★" if (st["h1"] > 0 and st["h2"] > 0) else "◆"
                    print(f"  {fl}CRI_{tg[:5]}_{dm}_v{vr}_{hd}d | n={len(t1):2d} PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} H1/2={st['h1']:+4.1f}/{st['h2']:+4.1f} Sh2={st['sh']:+.2f}")
                    r14.append({"name": f"CRI_{tg[:5]}_{dm}_v{vr}_{hd}d", "n": len(t1), "pf1": round(m1["pf"], 2), "pf2": round(m2["pf"], 2), **st})
    for ptn in ("USDJPY", "BRENTCMDUSD", "XAUUSD"):
        t1 = _clip(r_stress2("US30", ptn, 1.0, -0.75, -0.50, 3), DEV_START, DEV_END, True)
        t2 = _clip(r_stress2("US30", ptn, 2.0, -0.75, -0.50, 3), DEV_START, DEV_END, True)
        if len(t1) >= 15:
            m1, m2 = _trade_metrics(t1, 1.0, 4.0), _trade_metrics(t2, 1.0, 4.0)
            st = _dstats(_daily(t2))
            print(f"   STR_US30_{ptn[:2]}_3d     | n={len(t1):2d} PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} H1/2={st['h1']:+4.1f}/{st['h2']:+4.1f} Sh2={st['sh']:+.2f}")
    for sym in ("USDJPY", "EURUSD", "EURGBP", "XAUUSD", "BRENTCMDUSD"):
        t1 = _clip(_asian_48h(sym, 1.0, 36), DEV_START, DEV_END, True)
        t2 = _clip(_asian_48h(sym, 2.0, 36), DEV_START, DEV_END, True)
        if len(t1) >= 20:
            m1, m2 = _trade_metrics(t1, 1.0, 4.0), _trade_metrics(t2, 1.0, 4.0)
            st = _dstats(_daily(t2))
            print(f"   AS36_{sym:11s} | n={len(t1):3d} PF1={m1['pf']:.2f} PF2={m2['pf']:.2f} H1/2={st['h1']:+5.1f}/{st['h2']:+5.1f} Sh2={st['sh']:+.2f}")

    OUT_JSON.write_text(json.dumps({"cost_ladder": cost_ladder, "dsr": {"ann_sh": sr_ann, "p": dsr_p}, "bootstrap": bs, "geo_mo": round(g_mo, 2), "geo_dd": round(g_dd, 2), "r14": r14}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
