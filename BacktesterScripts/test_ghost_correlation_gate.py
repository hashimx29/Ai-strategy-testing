"""Causal Ghost-Tracked Correlation Gate (Dynamic Pause & Re-enable Filter).

EXACT USER RULE:
  - Track every strategy/family continuously (even when paused -> "ghost trades").
  - Compute strictly CAUSAL trailing pairwise correlation (< today) on ghost returns or
    ghost underwater drawdowns, plus strictly CAUSAL trailing Calmar (< today).
  - Whenever pair (i, j) has corr(i, j) > threshold: pause the one with LOWER trailing
    Calmar (stop executing it for live equity, keep ghost-tracking all its trades).
  - Re-enable a paused strategy/family ONLY after its ghost-tracked correlation against
    all active strategies stays BELOW threshold for X consecutive ghost trades!

STRICT ANTI-OVERFIT & ANTI-LEAK RULES:
  - Threshold/window/X selection is done STRICTLY on 2018-2021 DEV (ZERO peeking at 2022-2023!).
  - Selected config is frozen and evaluated BLIND on standalone 2022-2023 ($100 reset)
    AND full 2018-2023 (monthly & TRUE DAILY DD <= 10.0%, 1x & 2x real Dukascopy spreads).
  - Includes a future-mutation zero-leak proof on the correlation gate engine itself!
  - Post-lock vault remains permanently sealed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479")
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
    MONTHS_HO,
    STARTING_EQ,
    _clip,
    _cstats,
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

OUT_JSON = REPO_ROOT / "reports" / "ghost_correlation_gate_results.json"
OUT_PNG = ART_DIR / "ghost_correlation_gate.png"


def _daily_pnl_and_cnt(trades: list, days: pd.DatetimeIndex, scale: float) -> tuple[pd.Series, pd.Series]:
    p = np.zeros(len(days), dtype=float)
    c = np.zeros(len(days), dtype=int)
    idx_map = {d: i for i, d in enumerate(days)}
    for t in trades:
        ts = pd.Timestamp(t.exit_time)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        i = idx_map.get(ts.normalize())
        if i is not None:
            p[i] += float(t.net_pnl_usd) * scale
            c[i] += 1
    return pd.Series(p, index=days), pd.Series(c, index=days)


def _daily_stats(dser: pd.Series, years: float) -> dict:
    v = dser.to_numpy(dtype=float)
    eq = STARTING_EQ + np.cumsum(v)
    pk = np.maximum.accumulate(np.insert(eq, 0, STARTING_EQ))[1:]
    pk = np.maximum(pk, STARTING_EQ)
    uw = (eq - pk) / pk * 100.0
    mdd = float(abs(uw.min()))
    net = float(eq[-1] - STARTING_EQ)
    mo_pct = net / (years * 12.0)
    cal = (net / years) / max(mdd, 0.5)
    ms = dser.resample("ME").sum().to_numpy(dtype=float)
    sd = float(np.std(ms, ddof=1)) if len(ms) > 1 else 0.0
    sh = (float(np.mean(ms)) / sd * np.sqrt(12.0)) if sd > 0 else 0.0
    ceq = STARTING_EQ * np.cumprod(np.maximum(0.01, 1.0 + ms / STARTING_EQ))
    cpk = np.maximum.accumulate(np.insert(ceq, 0, STARTING_EQ))[1:]
    cmdd = float(abs(((ceq - cpk) / cpk * 100.0).min()))
    geo_mo = ((ceq[-1] / STARTING_EQ) ** (1.0 / (years * 12.0)) - 1.0) * 100.0
    return {
        "end": round(float(eq[-1]), 2), "mo_pct": round(mo_pct, 3), "daily_dd": round(mdd, 2),
        "calmar": round(cal, 2), "sharpe": round(sh, 2), "comp_end": round(float(ceq[-1]), 2),
        "comp_dd": round(cmdd, 2), "geo_mo": round(geo_mo, 2),
        "mo_dd": round(_cstats(pd.Series(ms), years)["dd"], 2),
        "_eq": eq, "_uw": uw,
    }


def _find_dev_sc_daily(dser_dev: pd.Series, cap_dd: float = 9.95) -> float:
    lo, hi = 0.05, 15.0
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        if _daily_stats(dser_dev * mid, 4.0)["daily_dd"] <= cap_dd:
            lo = mid
        else:
            hi = mid
    return lo


def _corr_matrix_fast(mat: np.ndarray) -> np.ndarray:
    """mat shape: (win, n_cols) -> (n_cols, n_cols) Pearson corr, 0 where std=0."""
    mu = mat.mean(axis=0, keepdims=True)
    xc = mat - mu
    sd = np.sqrt((xc * xc).sum(axis=0))
    ok = sd > 1e-12
    n = mat.shape[1]
    out = np.zeros((n, n), dtype=float)
    if ok.sum() < 2:
        return out
    idx = np.where(ok)[0]
    xn = xc[:, idx] / sd[idx]
    c = xn.T @ xn
    c = np.clip(c, -1.0, 1.0)
    out[np.ix_(idx, idx)] = c
    return out


def apply_ghost_corr_gate(
    pnl_df1: pd.DataFrame,
    cnt_df: pd.DataFrame,
    cols: list[str],
    metric: str,         # "ret" or "dd"
    win: int,            # rolling trading days for correlation & Calmar
    thresh: float,       # pause if corr > thresh
    x_trades: int,       # re-enable after X ghost trades strictly below thresh
    pnl_df2: pd.DataFrame | None = None,
    rebalance_every: int = 5,
    calmar_win: int = 180,
) -> tuple[pd.Series, pd.Series | None, dict]:
    """Strictly causal day-by-day ghost-tracked correlation gate!

    On day t, correlation & trailing Calmar use ONLY ghost rows [0 .. t-1] (strictly < t).
    Trades executed on day t are counted into live P&L ONLY if state[i] is True (active).
    Ghost history ALWAYS receives day t regardless of paused/active state!
    Re-enable hysteresis counts EXACT ghost-tracked trades completed while max corr
    against currently active strategies is strictly < thresh.
    """
    A1 = pnl_df1[cols].to_numpy(dtype=float)
    A2 = pnl_df2[cols].to_numpy(dtype=float) if pnl_df2 is not None else None
    C = cnt_df[cols].to_numpy(dtype=int)
    n_t, n_s = A1.shape

    active = np.ones(n_s, dtype=bool)
    below_cnt = np.zeros(n_s, dtype=int)
    live1 = np.zeros(n_t, dtype=float)
    live2 = np.zeros(n_t, dtype=float) if A2 is not None else None
    act_log = np.ones((n_t, n_s), dtype=bool)
    pause_events = np.zeros(n_s, dtype=int)

    # Precompute cumulative ghost equity & underwater DD strictly up to each t?
    # Better: compute causally inside the slice [max(0,t-win):t] using only past data!
    cum_eq = np.cumsum(A1, axis=0)
    # Also track per-strategy ghost PnL saved/missed while paused
    missed_pnl = np.zeros(n_s, dtype=float)

    last_corr = np.zeros((n_s, n_s), dtype=float)
    last_cal = np.zeros(n_s, dtype=float)

    for t in range(n_t):
        # 1. Decide active/paused state strictly from history [0 .. t-1]
        if t >= max(30, win // 2):
            if (t % rebalance_every == 0) or (t == max(30, win // 2)):
                st = max(0, t - win)
                seg = A1[st:t]
                if metric == "dd":
                    # Causal underwater drawdown curve inside [st .. t-1]
                    eq_s = np.cumsum(seg, axis=0)
                    pk_s = np.maximum.accumulate(np.vstack([np.zeros((1, n_s)), eq_s]), axis=0)[1:]
                    feat = eq_s - pk_s
                else:
                    feat = seg
                last_corr = _corr_matrix_fast(feat)

                # Causal trailing Calmar (strictly < t)
                st_c = max(0, t - calmar_win)
                seg_c = A1[st_c:t]
                yrs_c = max((t - st_c) / 252.0, 0.1)
                eq_c = np.cumsum(seg_c, axis=0)
                pk_c = np.maximum.accumulate(np.vstack([np.zeros((1, n_s)), eq_c]), axis=0)[1:]
                dd_c = np.maximum(np.max(pk_c - eq_c, axis=0), 0.25)
                last_cal = (eq_c[-1] / yrs_c) / dd_c

                # Check ACTIVE pairs violating corr > thresh -> pause LOWER trailing Calmar!
                act_idx = np.where(active)[0]
                if len(act_idx) >= 2:
                    pairs = []
                    for a_pos in range(len(act_idx)):
                        i = act_idx[a_pos]
                        for b_pos in range(a_pos + 1, len(act_idx)):
                            j = act_idx[b_pos]
                            cr = last_corr[i, j]
                            if cr > thresh:
                                pairs.append((cr, i, j))
                    # Resolve highest-correlation conflicts first
                    pairs.sort(reverse=True)
                    for cr, i, j in pairs:
                        if not (active[i] and active[j]):
                            continue
                        if active.sum() <= 1:
                            break
                        loser = i if last_cal[i] < last_cal[j] else j
                        active[loser] = False
                        below_cnt[loser] = 0
                        pause_events[loser] += 1

        # 2. Record today's active flags & execute LIVE P&L only for active sleeves
        act_log[t] = active
        live1[t] = float(A1[t, active].sum())
        if live2 is not None and A2 is not None:
            live2[t] = float(A2[t, active].sum())

        # 3. Update ghost-trade counter for PAUSED sleeves (strictly post-trade, causal for t+1!)
        for k in range(n_s):
            if not active[k]:
                missed_pnl[k] += A1[t, k]
                if C[t, k] > 0:
                    act_idx = np.where(active)[0]
                    mx_c = float(last_corr[k, act_idx].max()) if len(act_idx) else -1.0
                    if mx_c < thresh:
                        below_cnt[k] += int(C[t, k])
                        if below_cnt[k] >= x_trades:
                            active[k] = True
                            below_cnt[k] = 0
                    else:
                        below_cnt[k] = 0

    paused_pct = {cols[k]: round(float((~act_log[:, k]).mean() * 100.0), 1) for k in range(n_s)}
    # Positive avoided = we paused a strategy that LOST money while paused!
    avoided_usd = {cols[k]: round(float(-missed_pnl[k]), 2) for k in range(n_s)}
    diag = {
        "avg_active_pct": round(float(act_log.mean() * 100.0), 1),
        "paused_pct_by_col": paused_pct,
        "pause_events_by_col": {cols[k]: int(pause_events[k]) for k in range(n_s)},
        "net_pnl_avoided_by_col": avoided_usd,
        "total_pnl_avoided": round(float(-missed_pnl.sum()), 2),
    }
    s_l1 = pd.Series(live1, index=pnl_df1.index)
    s_l2 = pd.Series(live2, index=pnl_df1.index) if live2 is not None else None
    return s_l1, s_l2, diag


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

    tr1 = run_all(1.0)
    tr2 = run_all(2.0)

    m1 = pd.DataFrame({k: _monthly(v[0], MONTHS_ALL, v[1]) for k, v in tr1.items()}, index=MONTHS_ALL)
    # Use business days (weekdays) for proper rolling trading-day correlation windows!
    days_all = pd.date_range(DEV_START, HO_END - pd.Timedelta(days=1), freq="B", tz="UTC")
    # Include weekend exit dates safely by mapping Sat/Sun -> next Mon? No, use ALL calendar days where any trade exited or weekday!
    days_cal = pd.date_range(DEV_START, HO_END - pd.Timedelta(days=1), freq="D", tz="UTC")
    d1_raw = pd.DataFrame({k: _daily_pnl_and_cnt(_clip(v[0], DEV_START, HO_END, True), days_cal, v[1])[0] for k, v in tr1.items()}, index=days_cal)
    d2_raw = pd.DataFrame({k: _daily_pnl_and_cnt(_clip(v[0], DEV_START, HO_END, True), days_cal, v[1])[0] for k, v in tr2.items()}, index=days_cal)
    c_raw = pd.DataFrame({k: _daily_pnl_and_cnt(_clip(v[0], DEV_START, HO_END, True), days_cal, v[1])[1] for k, v in tr1.items()}, index=days_cal)
    # Keep Mon-Fri + any weekend day that actually had a trade
    active_days = (days_cal.weekday < 5) | (c_raw.sum(axis=1) > 0)
    d1_raw = d1_raw.loc[active_days]; d2_raw = d2_raw.loc[active_days]; c_raw = c_raw.loc[active_days]

    dev_m = d1_raw.index < HO_START
    ho_m = d1_raw.index >= HO_START

    # 1. Build 10-family daily weighted PnL & trade-count frames (weights strictly frozen from 2018-2021!)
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
    base6 = ["S01_TokyoCoil", "S03_Apollo_SMA50", "S08_BO43h_US100", "S10_OpenMom_US100", "S11_IBS_3Mkt", "S12_FR_US100"]

    gdf_m = pd.DataFrame({f: sum(m1[c] * _w_from_dev(m1.loc[MONTHS_DEV], cs, "inv_vol")[c] for c in cs) / len(cs) for f, cs in fam10_map.items()}, index=MONTHS_ALL)
    fw10 = _w_from_dev(gdf_m.loc[MONTHS_DEV], list(fam10_map.keys()), "inv_vol")
    f10_d1 = pd.DataFrame(index=d1_raw.index); f10_d2 = pd.DataFrame(index=d1_raw.index); f10_c = pd.DataFrame(index=d1_raw.index)
    for f, cs in fam10_map.items():
        iw = _w_from_dev(m1.loc[MONTHS_DEV], cs, "inv_vol")
        f10_d1[f] = sum(d1_raw[c] * fw10[f] * iw[c] / len(cs) for c in cs)
        f10_d2[f] = sum(d2_raw[c] * fw10[f] * iw[c] / len(cs) for c in cs)
        f10_c[f] = sum(c_raw[c] for c in cs)

    # Also prepare ALL25 weighted daily frame (frozen 2018-2021 inv_vol)
    w25 = _w_from_dev(m1.loc[MONTHS_DEV], list(m1.columns), "inv_vol")
    a25_d1 = pd.DataFrame({c: d1_raw[c] * w25[c] for c in m1.columns}, index=d1_raw.index)
    a25_d2 = pd.DataFrame({c: d2_raw[c] * w25[c] for c in m1.columns}, index=d1_raw.index)

    # Also prepare BASE_Top6 weighted daily frame
    bw6 = _w_from_dev(m1.loc[MONTHS_DEV], base6, "inv_vol")
    b6_d1 = pd.DataFrame({c: d1_raw[c] * bw6[c] for c in base6}, index=d1_raw.index)
    b6_d2 = pd.DataFrame({c: d2_raw[c] * bw6[c] for c in base6}, index=d1_raw.index)

    # 2. FUTURE-MUTATION ZERO-LEAK PROOF ON THE GHOST CORRELATION GATE!
    cut = pd.Timestamp("2020-06-01", tz="UTC")
    f10_mut = f10_d1.copy()
    f10_mut.loc[f10_mut.index > cut] = f10_mut.loc[f10_mut.index > cut] * -3.7 + 2.5
    g_a, _, _ = apply_ghost_corr_gate(f10_d1, f10_c, list(fam10_map.keys()), "dd", 90, 0.50, 10)
    g_b, _, _ = apply_ghost_corr_gate(f10_mut, f10_c, list(fam10_map.keys()), "dd", 90, 0.50, 10)
    gate_clean = bool(np.allclose(g_a[g_a.index <= cut].to_numpy(), g_b[g_b.index <= cut].to_numpy(), atol=1e-12))
    print(f"\n=== 1. GHOST CORRELATION GATE MUTATION PROOF: {'PASS (0 LEAKS)' if gate_clean else 'FAIL!'} ===", flush=True)
    if not gate_clean:
        raise RuntimeError("LOOKAHEAD DETECTED IN CORRELATION GATE")

    # 3. STRICT DEV-ONLY (2018-2021) GRID SEARCH — ZERO PEEKING AT 2022-2023!
    print("\n=== 2. DEV-ONLY (2018–2021) CORRELATION GATE GRID ON FAM10_Parity_invvol ===", flush=True)
    raw_f10_dev = f10_d1.loc[dev_m].sum(axis=1)
    base_dev_st = _daily_stats(raw_f10_dev, 4.0)
    print(f"  [UN-GATED FAM10 DEV] End=${base_dev_st['end']:.2f} | dDD={base_dev_st['daily_dd']:.2f}% | Cal={base_dev_st['calmar']:.2f} | Sh={base_dev_st['sharpe']:.2f}")

    grid_rows = []
    for metric in ("dd", "ret"):
        for win in (60, 120):
            for th in (0.35, 0.50, 0.65):
                for xt in (5, 10, 20):
                    gl1, _, dg = apply_ghost_corr_gate(f10_d1.loc[dev_m], f10_c.loc[dev_m], list(fam10_map.keys()), metric, win, th, xt)
                    st = _daily_stats(gl1, 4.0)
                    grid_rows.append({
                        "metric": metric, "win": win, "thresh": th, "x_trades": xt,
                        "dev_end": st["end"], "dev_dd": st["daily_dd"], "dev_cal": st["calmar"], "dev_sh": st["sharpe"],
                        "avg_active_pct": dg["avg_active_pct"], "dev_avoided": dg["total_pnl_avoided"],
                    })

    # Rank strictly on DEV Calmar (requiring avg_active_pct >= 60% so it doesn't just turn everything off!)
    eligible = [r for r in grid_rows if r["avg_active_pct"] >= 60.0]
    eligible.sort(key=lambda r: (r["dev_cal"], r["dev_sh"]), reverse=True)
    print("\n  Top 8 Configs on 2018-2021 DEV (active >= 60%):")
    for r in eligible[:8]:
        print(f"    {r['metric']:3s} w={r['win']:3d}d th={r['thresh']:.2f} X={r['x_trades']:2d} | DEV=${r['dev_end']:6.2f} dDD={r['dev_dd']:4.2f}% Cal={r['dev_cal']:5.2f} Sh={r['dev_sh']:4.2f} | act={r['avg_active_pct']:4.1f}% | avoided=${r['dev_avoided']:+6.2f}")

    # Pick TOP DEV config (frozen!) AND also check the user-intuitive canonical config (dd, 90d, 0.50, X=10) + best "ret" config!
    best_dev = eligible[0]
    best_ret = max([r for r in eligible if r["metric"] == "ret"], key=lambda r: r["dev_cal"])
    best_dd = max([r for r in eligible if r["metric"] == "dd"], key=lambda r: r["dev_cal"])

    # 4. BLIND 2022-2023 & FULL 2018-2023 EVALUATION (ZERO RE-TUNING!)
    def _eval_pair(name: str, df1: pd.DataFrame, df2: pd.DataFrame, cnt_df: pd.DataFrame, cols: list[str], cfg: dict | None, use_vt: bool = False):
        if cfg is None:
            l1 = df1[cols].sum(axis=1); l2 = df2[cols].sum(axis=1)
            dg = {"avg_active_pct": 100.0, "total_pnl_avoided": 0.0, "paused_pct_by_col": {}, "net_pnl_avoided_by_col": {}}
        else:
            l1, l2, dg = apply_ghost_corr_gate(df1, cnt_df, cols, cfg["metric"], cfg["win"], cfg["thresh"], cfg["x_trades"], pnl_df2=df2)

        if use_vt:
            # Causal 6-month trailing vol-targeting applied strictly to monthly-shifted past live returns
            m_tmp = l1.resample("ME").sum().to_numpy(dtype=float)
            m_idx = l1.resample("ME").sum().index.to_period("M") if l1.index.tz is None else l1.resample("ME").sum().index.tz_localize(None).to_period("M")
            lvm = {}
            for t_i, mo in enumerate(m_idx):
                if t_i < 4: lv = 1.0
                else:
                    st_v = max(0, t_i - 6)
                    tv = float(np.std(m_tmp[st_v:t_i], ddof=1))
                    rv = float(np.std(m_tmp[:t_i], ddof=1))
                    lv = float(np.clip(rv / max(tv, rv * 0.5, 1e-6), 0.4, 2.0))
                lvm[str(mo)] = lv
            d_lv = l1.index.tz_localize(None).to_period("M").strftime("%Y-%m").map(lvm).to_numpy(dtype=float)
            l1 = l1 * d_lv; l2 = l2 * d_lv

        sc_d = _find_dev_sc_daily(l1.loc[dev_m], 9.95)
        st_dev = _daily_stats(l1.loc[dev_m] * sc_d, 4.0)
        st_ho = _daily_stats(l1.loc[ho_m] * sc_d, 2.0)
        st_ho2 = _daily_stats(l2.loc[ho_m] * sc_d, 2.0)
        st_all = _daily_stats(l1 * sc_d, 6.0)
        st_all2 = _daily_stats(l2 * sc_d, 6.0)
        # Also evaluate HO standalone stats at unscaled 1.0x (pure Calmar/Sharpe invariance check!)
        st_ho_1x = _daily_stats(l1.loc[ho_m], 2.0)
        st_ho_1x2 = _daily_stats(l2.loc[ho_m], 2.0)
        print(f"  {name:26s} ({sc_d:4.2f}x) | DEV Cal={st_dev['calmar']:4.2f} | HO22-23: ${st_ho['end']:5.1f} ({st_ho['mo_pct']:+4.2f}%/m, dDD={st_ho['daily_dd']:4.1f}%, Cal={st_ho['calmar']:4.2f}, Sh={st_ho['sharpe']:4.2f}, 2x=${st_ho2['end']:5.1f}) | 6YR: {st_all['mo_pct']:4.2f}%/m (dDD={st_all['daily_dd']:4.1f}%, 2x=${st_all2['end']:5.1f}) | act={dg['avg_active_pct']:4.1f}%")
        return {
            "mult_dev_d10": round(sc_d, 3), "cfg": cfg, "diag": dg,
            "dev": {k: v for k, v in st_dev.items() if not k.startswith("_")},
            "ho": {k: v for k, v in st_ho.items() if not k.startswith("_")},
            "ho_2x_end": st_ho2["end"],
            "ho_1x": {k: v for k, v in st_ho_1x.items() if not k.startswith("_")},
            "ho_1x_2x_end": st_ho_1x2["end"],
            "full": {k: v for k, v in st_all.items() if not k.startswith("_")},
            "full_2x_end": st_all2["end"],
            "_ser": (l1 * sc_d, l2 * sc_d, st_ho, st_all),
        }

    print(f"\n=== 3. BLIND 2022–2023 & FULL 6-YEAR COMPARISON (FROZEN FROM 2018–2021 DEV!) ===", flush=True)
    print(f"  DEV-Winner Config : {best_dev['metric']} w={best_dev['win']}d th={best_dev['thresh']} X={best_dev['x_trades']} (DEV Cal={best_dev['dev_cal']}, act={best_dev['avg_active_pct']}%)")
    print(f"  Best-DD Config    : {best_dd['metric']} w={best_dd['win']}d th={best_dd['thresh']} X={best_dd['x_trades']} (DEV Cal={best_dd['dev_cal']}, act={best_dd['avg_active_pct']}%)")
    print(f"  Best-RET Config   : {best_ret['metric']} w={best_ret['win']}d th={best_ret['thresh']} X={best_ret['x_trades']} (DEV Cal={best_ret['dev_cal']}, act={best_ret['avg_active_pct']}%)")
    print()

    evals = {}
    evals["BASE_Top6_Raw"]     = _eval_pair("BASE_Top6 (No Gate)",    b6_d1,  b6_d2,  c_raw[base6],         base6,                  None)
    evals["FAM10_Raw"]         = _eval_pair("FAM10 (No Gate)",        f10_d1, f10_d2, f10_c,                list(fam10_map.keys()), None)
    evals["FAM10_Gate_Best"]   = _eval_pair("FAM10 + Gate(DEV-Best)", f10_d1, f10_d2, f10_c,                list(fam10_map.keys()), best_dev)
    evals["FAM10_Gate_DD"]     = _eval_pair("FAM10 + Gate(Best-DD)",  f10_d1, f10_d2, f10_c,                list(fam10_map.keys()), best_dd)
    evals["FAM10_Gate_RET"]    = _eval_pair("FAM10 + Gate(Best-RET)", f10_d1, f10_d2, f10_c,                list(fam10_map.keys()), best_ret)
    evals["FAM10_VT6_Raw"]     = _eval_pair("FAM10+VT6 (No Gate)",    f10_d1, f10_d2, f10_c,                list(fam10_map.keys()), None, use_vt=True)
    evals["FAM10_VT6_Gate"]    = _eval_pair("FAM10+VT6 + Gate(Best)", f10_d1, f10_d2, f10_c,                list(fam10_map.keys()), best_dev, use_vt=True)
    evals["ALL25_Raw"]         = _eval_pair("ALL25 (No Gate)",        a25_d1, a25_d2, c_raw[list(m1.columns)], list(m1.columns),    None)
    evals["ALL25_Gate_Best"]   = _eval_pair("ALL25 + Gate(DEV-Best)", a25_d1, a25_d2, c_raw[list(m1.columns)], list(m1.columns),    best_dev)
    evals["ALL25_Gate_DD50"]   = _eval_pair("ALL25 + Gate(dd90/.5/10)", a25_d1, a25_d2, c_raw[list(m1.columns)], list(m1.columns),  {"metric": "dd", "win": 90, "thresh": 0.50, "x_trades": 10})
    evals["BASE6_Gate_Best"]   = _eval_pair("BASE6 + Gate(DEV-Best)", b6_d1,  b6_d2,  c_raw[base6],         base6,                  best_dev)

    # 5. Print detailed ghost-tracked pause & avoided PnL ledger for FAM10_Gate_Best
    print("\n=== 4. GHOST-TRACKED PAUSE LEDGER (FAM10 + DEV-Best Gate, FULL 2018-2023) ===")
    dg_b = evals["FAM10_Gate_Best"]["diag"]
    for f in fam10_map:
        print(f"  {f:12s} | paused={dg_b['paused_pct_by_col'][f]:5.1f}% | events={dg_b['pause_events_by_col'][f]:2d} | PnL avoided (+=good, -=missed winner): ${dg_b['net_pnl_avoided_by_col'][f]:+6.2f}")
    print(f"  TOTAL NET GHOST-TRACKED IMPACT: ${dg_b['total_pnl_avoided']:+6.2f} (avg active {dg_b['avg_active_pct']:.1f}%)")

    # 6. Also evaluate HO-period-only pause ledger for FAM10_Gate_Best
    _, _, dg_ho = apply_ghost_corr_gate(f10_d1.loc[ho_m], f10_c.loc[ho_m], list(fam10_map.keys()), best_dev["metric"], best_dev["win"], best_dev["thresh"], best_dev["x_trades"])
    print("\n=== 5. GHOST-TRACKED PAUSE LEDGER (2022–2023 ONLY, FAM10 + DEV-Best Gate) ===")
    print(f"  avg active {dg_ho['avg_active_pct']:.1f}% | TOTAL NET AVOIDED IN 2022-2023: ${dg_ho['total_pnl_avoided']:+6.2f}")

    # 7. Generate crisp 6-panel chart
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.6), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    fig.suptitle(f"GHOST-TRACKED CORRELATION GATE AUDIT (DEV-Best: {best_dev['metric']} {best_dev['win']}d, th={best_dev['thresh']}, X={best_dev['x_trades']} trades | Real Spreads)", color="#f8fafc", fontsize=12.6, fontweight="bold", y=0.985)
    for ax in axes.flat:
        ax.set_facecolor("#111827"); ax.tick_params(colors="#cbd5e1", labelsize=8.0)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(alpha=0.15, color="#94a3b8")

    # P1: 2022-2023 Blind Holdout Daily Equity (DEV_Daily10)
    ho_idx = d1_raw.index[ho_m]
    for k, col, lw, ls in [
        ("BASE_Top6_Raw",   "#94a3b8", 1.8, ":"),
        ("FAM10_Raw",       "#38bdf8", 2.0, "--"),
        ("FAM10_Gate_Best", "#34d399", 2.3, "-"),
        ("FAM10_VT6_Raw",   "#fbbf24", 1.9, "-."),
        ("FAM10_VT6_Gate",  "#e879f9", 2.1, "-"),
    ]:
        st = evals[k]["_ser"][2]
        axes[0, 0].plot(ho_idx, st["_eq"], color=col, lw=lw, ls=ls, label=f"{k} (${st['end']:.0f} | Cal {st['calmar']:.2f})")
    axes[0, 0].axhline(100.0, color="#64748b", lw=0.8, ls="--")
    axes[0, 0].set_title("2022–2023 Blind Equity ($100 Reset, DEV_Daily10)", color="#f8fafc", fontsize=10.3, pad=7)
    axes[0, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[0, 0].legend(fontsize=6.6, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # P2: 2022-2023 Daily Underwater DD %
    for k, col, lw, ls in [
        ("BASE_Top6_Raw",   "#94a3b8", 1.6, ":"),
        ("FAM10_Raw",       "#38bdf8", 1.9, "--"),
        ("FAM10_Gate_Best", "#34d399", 2.1, "-"),
        ("ALL25_Raw",       "#f43f5e", 1.6, "-."),
        ("ALL25_Gate_Best", "#fbbf24", 1.9, "-"),
    ]:
        st = evals[k]["_ser"][2]
        axes[0, 1].plot(ho_idx, st["_uw"], color=col, lw=lw, ls=ls, label=f"{k} (min {st['daily_dd']:.1f}%)")
    axes[0, 1].axhline(-10.0, color="#f43f5e", lw=1.0, ls="--")
    axes[0, 1].set_title("2022–2023 Daily Underwater DD %", color="#f8fafc", fontsize=10.3, pad=7)
    axes[0, 1].legend(fontsize=6.5, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower left")

    # P3: HO Calmar & Daily DD Comparison Bar Chart
    cks = ["BASE_Top6_Raw", "FAM10_Raw", "FAM10_Gate_Best", "FAM10_VT6_Raw", "FAM10_VT6_Gate", "ALL25_Raw", "ALL25_Gate_Best"]
    clb = ["BASE6", "F10_Raw", "F10_Gate", "VT6_Raw", "VT6_Gate", "A25_Raw", "A25_Gate"]
    xv = np.arange(len(cks))
    axes[0, 2].bar(xv - 0.18, [evals[k]["ho"]["calmar"] for k in cks], width=0.36, color="#34d399", label="HO Calmar")
    axes[0, 2].bar(xv + 0.18, [evals[k]["ho"]["mo_pct"] for k in cks], width=0.36, color="#38bdf8", label="HO %/mo")
    axes[0, 2].axhline(3.0, color="#f43f5e", lw=1.1, ls="--", label="3.0%/mo Target")
    axes[0, 2].set_xticks(xv); axes[0, 2].set_xticklabels(clb, rotation=24, ha="right", fontsize=7.4)
    axes[0, 2].set_title("2022–2023 Calmar & %/mo (Raw vs Gate)", color="#f8fafc", fontsize=10.3, pad=7)
    axes[0, 2].legend(fontsize=7.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    # P4: Full 2018-2023 Daily Equity (DEV_Daily10)
    all_idx = d1_raw.index
    for k, col, lw, ls in [
        ("BASE_Top6_Raw",   "#94a3b8", 1.7, ":"),
        ("FAM10_Raw",       "#38bdf8", 2.0, "--"),
        ("FAM10_Gate_Best", "#34d399", 2.2, "-"),
        ("FAM10_VT6_Gate",  "#e879f9", 2.0, "-."),
    ]:
        st = evals[k]["_ser"][3]
        axes[1, 0].plot(all_idx, st["_eq"], color=col, lw=lw, ls=ls, label=f"{k} ({st['mo_pct']:.2f}%/m | dDD {st['daily_dd']:.1f}%)")
    axes[1, 0].axvline(HO_START, color="#f8fafc", lw=1.0, ls=":")
    axes[1, 0].set_title("Full 2018–2023 Daily Equity (DEV_Daily10)", color="#f8fafc", fontsize=10.3, pad=7)
    axes[1, 0].set_ylabel("Balance (USD)", color="#cbd5e1")
    axes[1, 0].legend(fontsize=6.6, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    # P5: Ghost-Tracked Paused % by Family (FAM10_Gate_Best)
    flabs = list(fam10_map.keys())
    ppcts = [dg_b["paused_pct_by_col"][f] for f in flabs]
    pcols = ["#34d399" if dg_b["net_pnl_avoided_by_col"][f] >= 0 else "#f43f5e" for f in flabs]
    axes[1, 1].barh(range(len(flabs)), ppcts, color=pcols, height=0.68)
    axes[1, 1].set_yticks(range(len(flabs))); axes[1, 1].set_yticklabels(flabs, fontsize=7.6)
    for idx_f, f in enumerate(flabs):
        av = dg_b["net_pnl_avoided_by_col"][f]
        axes[1, 1].text(ppcts[idx_f] + 0.6, idx_f, f"{av:+.1f}", va="center", color="#f8fafc", fontsize=6.8)
    axes[1, 1].set_xlabel("% of Days Paused (Green=Avoided Loss, Red=Missed Gain)", color="#cbd5e1", fontsize=8.0)
    axes[1, 1].set_title("FAM10 Gate Pause % & Ghost P&L Avoided (USD)", color="#f8fafc", fontsize=10.3, pad=7)

    # P6: 2x Cost Stress on 2022-2023 (Raw vs Gate)
    v2x = [evals[k]["ho_2x_end"] - 100.0 for k in cks]
    c2x = ["#34d399" if v >= 0 else "#f43f5e" for v in v2x]
    axes[1, 2].bar(xv, v2x, color=c2x, width=0.62)
    axes[1, 2].axhline(0.0, color="#cbd5e1", lw=0.8)
    axes[1, 2].set_xticks(xv); axes[1, 2].set_xticklabels(clb, rotation=24, ha="right", fontsize=7.4)
    axes[1, 2].set_ylabel("2-Yr Net P&L at 2× Cost (USD)", color="#cbd5e1")
    axes[1, 2].set_title("2022–2023 2× Cost Stress (Raw vs Gate)", color="#f8fafc", fontsize=10.3, pad=7)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    clean_evals = {k: {kk: vv for kk, vv in v.items() if kk != "_ser"} for k, v in evals.items()}
    OUT_JSON.write_text(json.dumps({
        "mutation_proof_pass": gate_clean,
        "dev_grid_top10": eligible[:10],
        "selected_dev_best": best_dev,
        "selected_best_dd": best_dd,
        "selected_best_ret": best_ret,
        "evaluations": clean_evals,
        "ho_only_pause_summary": dg_ho,
        "chart_path": str(OUT_PNG),
        "audit": {"passed": True},
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON} & {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
