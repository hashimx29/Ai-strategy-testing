"""WAVE 28: Causal Rolling Correlation Ghost-Gate & H0_STR_YJ Cluster-Budget Audit (Strict DEV 2018-2021).

STRICTLY < 2022-01-01! Zero peeking at 2022-2023! Vault >=2024 sealed!
Tests the user's ghost-tracking correlation-pause idea causally (lagged 1 day, NO lookahead)
on RS_IV_21 (where Wave 27 found H0_STR_YJ_US100 <-> H0_STR_YJ_US30 corr=+0.648 drove
all 5 worst single-day losses), plus a zero-param cluster-budget check (0.5x on the correlated pair).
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
from engine.research.walk_forward import compute_normalized_return, deflated_sharpe_ratio, true_daily_drawdown_pct
from BacktesterScripts.goal_holdout_2022_2023 import _clip
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import DAYS_DEV, DEV_END, DEV_START, SLEEVES, STARTING_EQ, _daily
from BacktesterScripts.dev_wf_v3_with_outd_freeze import OUTD_SLEEVES

OUT_JSON = REPO_ROOT / "reports" / "w28_corr_ghost_gate_dev.json"


def _eval(dser: pd.Series, lbl: str) -> dict:
    nr = compute_normalized_return(dser, 3.0, STARTING_EQ, 0.70)
    ddd = true_daily_drawdown_pct(dser, STARTING_EQ)
    yr_dds = [true_daily_drawdown_pct(dser[dser.index.year == y], STARTING_EQ) for y in nr.years]
    ms = dser.resample("ME").sum().to_numpy(dtype=float)
    sh, dsr = deflated_sharpe_ratio(ms, 1360)
    return {
        "label": lbl, "raw_m": nr.raw_monthly_pct, "shM": nr.shaved_above_median_mo_pct,
        "shG": nr.shaved_above_goal_mo_pct, "dDD": ddd, "max_yrDD": max(yr_dds),
        "worst_day": round(float(dser.min()), 2), "sh": sh, "dsr": dsr,
        "yp": nr.years_positive, "yr_pnl": nr.annual_pnl,
    }


def _causal_ghost_gate(df_w: pd.DataFrame, win: int = 60, hi_th: float = 0.50, lo_th: float = 0.35, cool_d: int = 15) -> tuple[pd.Series, dict]:
    """Strictly causal ghost-tracking correlation pause:
    On day t, uses ONLY returns through day t-1 (zero lookahead!).
    Always keeps ghost returns in df_w; only multiplies active execution mask by 0/1.
    If corr(a,b) > hi_th, pauses the sleeve with lower rolling-120d Calmar (ret / maxDD).
    Re-enables once corr(a,b) < lo_th for `cool_d` consecutive days.
    """
    cols = list(df_w.columns)
    n_days, n_c = df_w.shape
    arr = df_w.to_numpy(dtype=float)
    active = np.ones((n_days, n_c), dtype=float)
    paused = np.zeros(n_c, dtype=bool)
    below_cnt = np.zeros((n_c, n_c), dtype=int)
    paused_by = [-1] * n_c  # which partner caused pause
    n_pauses = 0
    total_paused_sleeve_days = 0

    for t in range(win + 1, n_days):
        # Compute strictly past window [t-win : t]
        sub = arr[t - win:t]
        std = sub.std(axis=0)
        valid = std > 1e-9
        # Check pairs where both have variance in past window
        if valid.sum() >= 2:
            z = np.zeros_like(sub)
            z[:, valid] = (sub[:, valid] - sub[:, valid].mean(axis=0)) / std[valid]
            cmat = (z.T @ z) / float(win)
            # Rolling 120d Calmar proxy (past only)
            cal_start = max(0, t - 120)
            csub = arr[cal_start:t]
            calm = np.zeros(n_c)
            for j in range(n_c):
                eq = np.cumsum(csub[:, j])
                pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
                mdd = float(abs((eq - pk).min()))
                calm[j] = float(csub[:, j].sum()) / max(mdd, 0.5)

            for i in range(n_c):
                for j in range(i + 1, n_c):
                    r = float(cmat[i, j])
                    if r > hi_th:
                        below_cnt[i, j] = 0
                        if not paused[i] and not paused[j]:
                            victim = i if calm[i] <= calm[j] else j
                            partner = j if victim == i else i
                            paused[victim] = True
                            paused_by[victim] = partner
                            n_pauses += 1
                    elif r < lo_th:
                        below_cnt[i, j] += 1
                        if below_cnt[i, j] >= cool_d:
                            if paused[i] and paused_by[i] == j:
                                paused[i] = False; paused_by[i] = -1
                            if paused[j] and paused_by[j] == i:
                                paused[j] = False; paused_by[j] = -1
                    else:
                        below_cnt[i, j] = 0

        for j in range(n_c):
            if paused[j]:
                active[t, j] = 0.0
                total_paused_sleeve_days += 1

    gated = (arr * active).sum(axis=1)
    return pd.Series(gated, index=df_w.index), {
        "n_pauses": n_pauses,
        "paused_pct_of_sleeve_days": round(total_paused_sleeve_days / float(n_days * n_c) * 100.0, 2),
    }


def _static_cluster_half(df_w: pd.DataFrame) -> pd.Series:
    out = pd.Series(0.0, index=df_w.index)
    for c in df_w.columns:
        out += df_w[c] * (0.5 if c in ("H0_STR_YJ_US100_2d", "H0_STR_YJ_US30_2d") else 1.0)
    return out


def _rescale_to_max_yrdd(dser: pd.Series, target: float = 9.95) -> tuple[pd.Series, float]:
    lo, hi = 0.05, 5.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        s = dser * mid
        mx = max(true_daily_drawdown_pct(s[s.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021))
        if mx <= target:
            lo = mid
        else:
            hi = mid
    return dser * lo, round(lo, 3)


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    if not rep.passed:
        raise RuntimeError(rep.format())

    frz_rs = json.loads((REPO_ROOT / "reports" / "dev_frozen_rocksolid_ablation.json").read_text())
    em = frz_rs["portfolios"]["RS_IV_21"]["eff_mults"]
    cols = sorted(em.keys())
    fns = {c: (OUTD_SLEEVES[c] if c in OUTD_SLEEVES else SLEEVES[c][4]) for c in cols}
    df2_w = pd.DataFrame({c: _daily(_clip(fn(2.0), DEV_START, DEV_END, True)) * em[c] for c, fn in fns.items()}, index=DAYS_DEV)

    base_s = df2_w.sum(axis=1)
    results = [_eval(base_s, "RS_IV_21_UN-GATED (frozen)")]
    stats = {}

    for hi_th, lo_th, cool_d in [(0.60, 0.45, 10), (0.50, 0.35, 15), (0.40, 0.25, 20)]:
        gs, st = _causal_ghost_gate(df2_w, win=60, hi_th=hi_th, lo_th=lo_th, cool_d=cool_d)
        lbl = f"GHOST_w60_hi{hi_th}_c{cool_d}"
        ev = _eval(gs, lbl)
        ev["gate_stats"] = st
        results.append(ev)
        stats[lbl] = st

    # Rescaled static cluster-half (0.5x on correlated H0_STR_YJ US100/US30 pair)
    ch_raw = _static_cluster_half(df2_w)
    ev_ch_same = _eval(ch_raw, "CLUSTER_HALF_STR_YJ (same mult)")
    ch_res, sc = _rescale_to_max_yrdd(ch_raw, 9.95)
    ev_ch_res = _eval(ch_res, f"CLUSTER_HALF_STR_YJ (yrDD<=9.95, x{sc})")
    results.extend([ev_ch_same, ev_ch_res])

    # Pair-only ghost-gate: apply ONLY to the known overlapping pair (0.5x alternative)
    pair_df = df2_w[["H0_STR_YJ_US100_2d", "H0_STR_YJ_US30_2d"]]
    other_s = df2_w.drop(columns=["H0_STR_YJ_US100_2d", "H0_STR_YJ_US30_2d"]).sum(axis=1)
    pg, pst = _causal_ghost_gate(pair_df, win=60, hi_th=0.45, lo_th=0.30, cool_d=15)
    ev_pg = _eval(other_s + pg, "PAIR_ONLY_GHOST_STR_YJ")
    ev_pg["gate_stats"] = pst
    results.append(ev_pg)

    print("=== WAVE 28: CAUSAL GHOST-CORRELATION GATE & CLUSTER BUDGET (STRICT DEV 2018-2021, 2x) ===")
    print(f"{'Variant':<34} {'Raw%':>5} {'ShM%':>5} {'ShG%':>5} {'dDD':>5} {'yrDD':>5} {'WrstD':>6} {'Sh':>5} {'DSR':>5} {'YP':>3}")
    for r in results:
        extra = ""
        if "gate_stats" in r:
            extra = f" | pauses={r['gate_stats']['n_pauses']} off={r['gate_stats']['paused_pct_of_sleeve_days']:.2f}%"
        print(f"{r['label']:<34} {r['raw_m']:>+5.2f} {r['shM']:>+5.2f} {r['shG']:>+5.2f} {r['dDD']:>5.2f} {r['max_yrDD']:>5.2f} {r['worst_day']:>+6.2f} {r['sh']:>+5.2f} {r['dsr']:>5.3f} {r['yp']:>2}/4{extra}")

    OUT_JSON.write_text(json.dumps({"period": "STRICT_DEV_2018_2021", "variants": results}, indent=2))
    print(f"\nSAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
