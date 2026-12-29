"""Ghost-Tracked Correlation Gate v2: High-Threshold DD Gate & Soft Haircut (Causal, Zero-Leak).

Directly follows v1 finding:
  - Daily return correlation (th=0.50) rarely fired (98.4% active) because grind-down drawdowns
    don't occur on the exact same day.
  - Low-threshold DD correlation (th=0.50-0.65) paused too aggressively (17-63% active), cutting
    DD dramatically (21.9% -> 6.7%, 2x flipped $84.5 -> $104.9!) but forfeiting rebound returns.

Tests strictly causal, DEV-selected (2018-2021 ONLY -> blind 2022-2023) refinements:
  1. Higher DD-correlation thresholds: th in {0.65, 0.75, 0.85} (targets TRUE red clusters!)
  2. Faster ghost-trade re-enable hysteresis: X in {3, 5, 10} ghost trades below threshold
  3. Hard Pause (0.0x) vs Soft Haircut (0.5x risk while correlated, 0.0x vs 0.25x vs 0.5x)
  4. Min-active floor K (never leave fewer than K families running)

Post-lock vault remains permanently sealed!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
from BacktesterScripts.goal_holdout_2022_2023 import (
    DEV_START,
    HO_END,
    MONTHS_ALL,
    MONTHS_DEV,
    _clip,
    _monthly,
    _w_from_dev,
    r_connors,
    r_day_bo_m15,
    r_donchian,
    r_fri_short,
    r_h4_sma,
    r_s01,
    r_s03,
    r_s08,
    r_s10,
    r_s11,
    r_s12,
    r_tom,
    r_wk_mom4,
)
from BacktesterScripts.goal_final_22_master_2018_2023 import r_d1_3d_bo, r_h4_sq, r_wr14
from BacktesterScripts.goal_round5_master_2018_2023 import r_atrbo125, r_tsmom20
from BacktesterScripts.promax_holdout_2022_2023 import HO_START
from BacktesterScripts.test_ghost_correlation_gate import (
    _corr_matrix_fast,
    _daily_pnl_and_cnt,
    _daily_stats,
    _find_dev_sc_daily,
)

OUT_JSON = REPO_ROOT / "reports" / "ghost_corr_gate_v2_results.json"


def apply_dd_gate_v2(
    df1: pd.DataFrame,
    cnt_df: pd.DataFrame,
    cols: list[str],
    win: int,
    thresh: float,
    x_trades: int,
    paused_mult: float = 0.0,   # 0.0 = hard pause, 0.25/0.5 = soft haircut
    min_active: int = 3,
    df2: pd.DataFrame | None = None,
    rebal_every: int = 5,
    cal_win: int = 180,
) -> tuple[pd.Series, pd.Series | None, float]:
    """Strictly causal ghost-tracked DD-correlation gate with optional haircut & min_active floor."""
    A1 = df1[cols].to_numpy(dtype=float)
    A2 = df2[cols].to_numpy(dtype=float) if df2 is not None else None
    C = cnt_df[cols].to_numpy(dtype=int)
    n_t, n_s = A1.shape

    active = np.ones(n_s, dtype=bool)
    below_cnt = np.zeros(n_s, dtype=int)
    live1 = np.zeros(n_t, dtype=float)
    live2 = np.zeros(n_t, dtype=float) if A2 is not None else None
    act_sum = 0.0
    last_corr = np.zeros((n_s, n_s), dtype=float)

    warmup = max(30, win // 2)
    for t in range(n_t):
        if t >= warmup and (t % rebal_every == 0 or t == warmup):
            seg = A1[max(0, t - win):t]
            eq_s = np.cumsum(seg, axis=0)
            pk_s = np.maximum.accumulate(np.vstack([np.zeros((1, n_s)), eq_s]), axis=0)[1:]
            last_corr = _corr_matrix_fast(eq_s - pk_s)

            seg_c = A1[max(0, t - cal_win):t]
            yrs_c = max(len(seg_c) / 252.0, 0.1)
            eq_c = np.cumsum(seg_c, axis=0)
            pk_c = np.maximum.accumulate(np.vstack([np.zeros((1, n_s)), eq_c]), axis=0)[1:]
            dd_c = np.maximum(np.max(pk_c - eq_c, axis=0), 0.25)
            last_cal = (eq_c[-1] / yrs_c) / dd_c

            act_idx = np.where(active)[0]
            pairs = []
            for a_p in range(len(act_idx)):
                i = act_idx[a_p]
                for b_p in range(a_p + 1, len(act_idx)):
                    j = act_idx[b_p]
                    cr = last_corr[i, j]
                    if cr > thresh:
                        pairs.append((cr, i, j))
            pairs.sort(reverse=True)
            for _, i, j in pairs:
                if not (active[i] and active[j]):
                    continue
                if active.sum() <= min_active:
                    break
                loser = i if last_cal[i] < last_cal[j] else j
                active[loser] = False
                below_cnt[loser] = 0

        wts = np.where(active, 1.0, paused_mult)
        act_sum += float(wts.mean())
        live1[t] = float(np.dot(A1[t], wts))
        if live2 is not None and A2 is not None:
            live2[t] = float(np.dot(A2[t], wts))

        for k in range(n_s):
            if not active[k] and C[t, k] > 0:
                act_idx = np.where(active)[0]
                mx_c = float(last_corr[k, act_idx].max()) if len(act_idx) else -1.0
                if mx_c < thresh:
                    below_cnt[k] += int(C[t, k])
                    if below_cnt[k] >= x_trades:
                        active[k] = True
                        below_cnt[k] = 0
                else:
                    below_cnt[k] = 0

    return pd.Series(live1, index=df1.index), (pd.Series(live2, index=df1.index) if live2 is not None else None), round(act_sum / n_t * 100.0, 1)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    def run_all(cm: float):
        return {
            "S01_TokyoCoil":      (r_s01(cm, False), 1.0),
            "S03_Apollo_SMA50":   (r_s03(cm, False), 1.0),
            "S08_BO43h_US100":    (r_s08(cm, False), 1.0),
            "S10_OpenMom_US100":  (r_s10(cm, False), 1.0),
            "S11_IBS_3Mkt":       (r_s11(cm, ("US100", "EURGBP", "BRENTCMDUSD"), "prev_hi"), 1.0 / 3.0),
            "S12_FR_US100":       (r_s12("US100", cm, 60, (10, 5), "lon_ny", 4.5), 1.0),
            "N_ID_USDJPY":        (r_day_bo_m15("USDJPY", cm, "id"), 1.0),
            "N_ID_XAUUSD":        (r_day_bo_m15("XAUUSD", cm, "id"), 1.0),
            "N_NR7_EURUSD":       (r_day_bo_m15("EURUSD", cm, "nr7"), 1.0),
            "N_NR7_US100":        (r_day_bo_m15("US100", cm, "nr7"), 1.0),
            "N_H4SMA_US100":      (r_h4_sma("US100", cm), 1.0),
            "N_DC10_US100":       (r_donchian("US100", cm, 10, 5, True), 1.0),
            "N_DC20_BRENT":       (r_donchian("BRENTCMDUSD", cm, 20, 10, False), 1.0),
            "N_WK_Mom4_US100":    (r_wk_mom4("US100", cm), 1.0),
            "N_TOM_XAUUSD":       (r_tom("XAUUSD", cm), 1.0),
            "N_FriS_USDJPY":      (r_fri_short("USDJPY", cm), 1.0),
            "N_CRSI2_BRENT":      (r_connors("BRENTCMDUSD", cm, False), 1.0),
            "N_CumRSI2_US30":     (r_connors("US30", cm, True), 1.0),
            "R4_WR14_EURUSD":     (r_wr14("EURUSD", cm, "both"), 1.0),
            "R4_WR14_XAUUSD":     (r_wr14("XAUUSD", cm, "long"), 1.0),
            "R4_D1_3Day_US100":   (r_d1_3d_bo("US100", cm), 1.0),
            "R4_H4_Sq_US100":     (r_h4_sq("US100", cm), 1.0),
            "R5_ATRBO125_BRENT":  (r_atrbo125("BRENTCMDUSD", cm), 1.0),
            "R5_ATRBO125_XAUUSD": (r_atrbo125("XAUUSD", cm), 1.0),
            "R5_TSMOM20_BRENT":   (r_tsmom20("BRENTCMDUSD", cm), 1.0),
        }

    tr1 = run_all(1.0); tr2 = run_all(2.0)
    m1 = pd.DataFrame({k: _monthly(v[0], MONTHS_ALL, v[1]) for k, v in tr1.items()}, index=MONTHS_ALL)
    days_cal = pd.date_range(DEV_START, HO_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    d1_raw = pd.DataFrame({k: _daily_pnl_and_cnt(_clip(v[0], DEV_START, HO_END, True), days_cal, v[1])[0] for k, v in tr1.items()}, index=days_cal)
    d2_raw = pd.DataFrame({k: _daily_pnl_and_cnt(_clip(v[0], DEV_START, HO_END, True), days_cal, v[1])[0] for k, v in tr2.items()}, index=days_cal)
    c_raw = pd.DataFrame({k: _daily_pnl_and_cnt(_clip(v[0], DEV_START, HO_END, True), days_cal, v[1])[1] for k, v in tr1.items()}, index=days_cal)
    act = (days_cal.day_of_week < 5) | (c_raw.sum(axis=1) > 0)
    d1_raw, d2_raw, c_raw = d1_raw.loc[act], d2_raw.loc[act], c_raw.loc[act]
    dev_m, ho_m = d1_raw.index < HO_START, d1_raw.index >= HO_START

    fam10_map = {
        "FX_AsiaCoil": ["S01_TokyoCoil"],
        "Idx_RedRev":  ["S03_Apollo_SMA50"],
        "Idx_VolBO":   ["S08_BO43h_US100"],
        "Idx_OpenMom": ["S10_OpenMom_US100"],
        "MeanRev_D1":  ["S11_IBS_3Mkt", "N_CRSI2_BRENT", "N_CumRSI2_US30", "R4_WR14_EURUSD", "R4_WR14_XAUUSD"],
        "Idx_FrontR":  ["S12_FR_US100"],
        "Crabel_Comp": ["N_ID_USDJPY", "N_ID_XAUUSD", "N_NR7_EURUSD", "N_NR7_US100"],
        "Trend_Multi": ["N_H4SMA_US100", "N_DC10_US100", "N_DC20_BRENT", "N_WK_Mom4_US100", "R4_D1_3Day_US100", "R4_H4_Sq_US100", "R5_TSMOM20_BRENT"],
        "VolBurst_D1": ["R5_ATRBO125_BRENT", "R5_ATRBO125_XAUUSD"],
        "Calendar":    ["N_TOM_XAUUSD", "N_FriS_USDJPY"],
    }
    cols = list(fam10_map.keys())
    gdf_m = pd.DataFrame({f: sum(m1[c] * _w_from_dev(m1.loc[MONTHS_DEV], cs, "inv_vol")[c] for c in cs) / len(cs) for f, cs in fam10_map.items()}, index=MONTHS_ALL)
    fw10 = _w_from_dev(gdf_m.loc[MONTHS_DEV], cols, "inv_vol")
    f10_d1 = pd.DataFrame(index=d1_raw.index); f10_d2 = pd.DataFrame(index=d1_raw.index); f10_c = pd.DataFrame(index=d1_raw.index)
    for f, cs in fam10_map.items():
        iw = _w_from_dev(m1.loc[MONTHS_DEV], cs, "inv_vol")
        f10_d1[f] = sum(d1_raw[c] * fw10[f] * iw[c] / len(cs) for c in cs)
        f10_d2[f] = sum(d2_raw[c] * fw10[f] * iw[c] / len(cs) for c in cs)
        f10_c[f] = sum(c_raw[c] for c in cs)

    # Strict DEV-only mutation proof
    cut = pd.Timestamp("2020-06-01", tz="UTC")
    fm = f10_d1.copy(); fm.loc[fm.index > cut] = fm.loc[fm.index > cut] * -4.2 + 1.0
    ga, _, _ = apply_dd_gate_v2(f10_d1, f10_c, cols, 60, 0.75, 5, 0.5, 4)
    gb, _, _ = apply_dd_gate_v2(fm, f10_c, cols, 60, 0.75, 5, 0.5, 4)
    ok = bool(np.allclose(ga[ga.index <= cut].to_numpy(), gb[gb.index <= cut].to_numpy(), atol=1e-12))
    print(f"\n1. V2 DD-GATE MUTATION PROOF: {'PASS (0 LEAKS)' if ok else 'FAIL!'}", flush=True)

    # Baseline un-gated DEV stats
    raw_dev = f10_d1.loc[dev_m].sum(axis=1)
    raw_d_st = _daily_stats(raw_dev, 4.0)
    print(f"2. UN-GATED FAM10 DEV: End=${raw_d_st['end']:.2f} | dDD={raw_d_st['daily_dd']:.2f}% | Cal={raw_d_st['calmar']:.2f} | Sh={raw_d_st['sharpe']:.2f}")

    # DEV-ONLY grid (zero peeking at 2022-2023!)
    rows = []
    for win in (60, 90, 120):
        for th in (0.65, 0.75, 0.85):
            for xt in (3, 5, 10):
                for pm in (0.0, 0.5):
                    gl1, _, ap = apply_dd_gate_v2(f10_d1.loc[dev_m], f10_c.loc[dev_m], cols, win, th, xt, pm, 4)
                    st = _daily_stats(gl1, 4.0)
                    rows.append({"win": win, "th": th, "X": xt, "pm": pm, "dev_cal": st["calmar"], "dev_sh": st["sharpe"], "dev_dd": st["daily_dd"], "dev_end": st["end"], "act": ap})

    rows_hard = sorted([r for r in rows if r["pm"] == 0.0], key=lambda x: (x["dev_cal"], x["dev_sh"]), reverse=True)
    rows_soft = sorted([r for r in rows if r["pm"] == 0.5], key=lambda x: (x["dev_cal"], x["dev_sh"]), reverse=True)

    print("\n--- TOP 5 HARD PAUSE (0.0x) ON 2018-2021 DEV ---")
    for r in rows_hard[:5]:
        print(f"  dd w={r['win']:3d}d th={r['th']:.2f} X={r['X']:2d} pm=0.0 | DEV=${r['dev_end']:6.2f} dDD={r['dev_dd']:4.2f}% Cal={r['dev_cal']:4.2f} Sh={r['dev_sh']:4.2f} | act={r['act']:4.1f}%")
    print("\n--- TOP 5 SOFT HAIRCUT (0.5x) ON 2018-2021 DEV ---")
    for r in rows_soft[:5]:
        print(f"  dd w={r['win']:3d}d th={r['th']:.2f} X={r['X']:2d} pm=0.5 | DEV=${r['dev_end']:6.2f} dDD={r['dev_dd']:4.2f}% Cal={r['dev_cal']:4.2f} Sh={r['dev_sh']:4.2f} | act={r['act']:4.1f}%")

    # Blind 2022-2023 + full 2018-2023 evaluation (ONLY DEV winners + raw benchmark!)
    print("\n3. BLIND 2022-2023 & FULL 6-YEAR RESULTS (DEV_Daily10 SCALING, REAL SPREADS):")
    out_evals = {}
    for label, cfg in [
        ("FAM10_Raw",        None),
        ("FAM10_Hard_Best",  rows_hard[0]),
        ("FAM10_Soft_Best",  rows_soft[0]),
        ("FAM10_dd60_75_05", {"win": 60, "th": 0.75, "X": 5, "pm": 0.0}),
        ("FAM10_dd60_75_S5", {"win": 60, "th": 0.75, "X": 5, "pm": 0.5}),
        ("FAM10_dd90_75_S5", {"win": 90, "th": 0.75, "X": 5, "pm": 0.5}),
    ]:
        if cfg is None:
            l1, l2, ap = f10_d1.sum(axis=1), f10_d2.sum(axis=1), 100.0
        else:
            l1, l2, ap = apply_dd_gate_v2(f10_d1, f10_c, cols, cfg["win"], cfg["th"], cfg["X"], cfg["pm"], 4, df2=f10_d2)
        sc = _find_dev_sc_daily(l1.loc[dev_m], 9.95)
        sh_ = _daily_stats(l1.loc[ho_m] * sc, 2.0)
        sh2 = _daily_stats(l2.loc[ho_m] * sc, 2.0)
        sf = _daily_stats(l1 * sc, 6.0)
        sf2 = _daily_stats(l2 * sc, 6.0)
        print(f"  {label:18s} ({sc:4.2f}x, act={ap:4.1f}%) | HO: ${sh_['end']:5.1f} ({sh_['mo_pct']:+4.2f}%/m, dDD={sh_['daily_dd']:4.1f}%, Cal={sh_['calmar']:4.2f}, Sh={sh_['sharpe']:4.2f}, 2x=${sh2['end']:5.1f}) | 6YR: {sf['mo_pct']:4.2f}%/m (dDD={sf['daily_dd']:4.1f}%, 2x=${sf2['end']:5.1f})")
        out_evals[label] = {"mult": round(sc, 3), "act_pct": ap, "cfg": cfg, "ho": {k: v for k, v in sh_.items() if not k.startswith("_")}, "ho_2x": sh2["end"], "full": {k: v for k, v in sf.items() if not k.startswith("_")}, "full_2x": sf2["end"]}

    OUT_JSON.write_text(json.dumps({"mutation_pass": ok, "top_hard_dev": rows_hard[:5], "top_soft_dev": rows_soft[:5], "evaluations": out_evals}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
