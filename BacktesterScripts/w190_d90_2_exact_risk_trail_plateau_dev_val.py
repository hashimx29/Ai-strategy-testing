"""W190: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
Fixes the w188 risk-sizing mismatch (run_d90_2_trades uses risk=0.006, not 0.01).
  1) Verify exact $0.0000 parity of _run_d90_2_managed(..., default) vs run_d90_2_trades.
  2) Test causal ATR chandelier trail plateau (2.5A, 3.0A, 3.5A, 4.0A) & BE (1.0R, 1.5R)
     on EXACT D90_2_Yen_BO (sl=2.5*ATR, max_b=36, risk=0.006) inside CHAMPION_V5 (1x & 2x).
  3) Also test exact risk-parity matched D90_2_TR3.5A + H4_BE2.0R (both zero-lookahead).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from engine.core_engine.champion_v5_book import (
    apply_champion_v5_engine,
    build_champion_v5_trades,
)
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w186_bb_exits_and_swap_stress_dev_val import _run_bb_managed

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w190_d90_2_exact_risk_trail_plateau_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")


def _run_d90_2_managed(
    uj_h2: pd.DataFrame,
    cm: float = 1.0,
    be_r: float | None = None,
    trail_atr: float | None = None,
    risk_pct: float = 0.006,
) -> list:
    """Exact replica of run_d90_2_trades (sl=2.5*ATR, max_b=36, risk=0.006)
    with strictly causal post-close BE / chandelier trailing stop update.
    """
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO190", 8, "backtester", BASE), eng)
    a = _atr(uj_h2, 20).shift(1).to_numpy()
    mid = uj_h2["close"].rolling(20).mean().shift(1).to_numpy()
    sd = uj_h2["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + 3.6 * sd
    o = uj_h2["open"].to_numpy()
    h = uj_h2["high"].to_numpy()
    l = uj_h2["low"].to_numpy()
    c = uj_h2["close"].to_numpy()
    sp = uj_h2["spread"].to_numpy() if "spread" in uj_h2.columns else None
    idxs = uj_h2.index
    i, n = 30, len(uj_h2)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            entry = float(o[i + 1])
            init_r = 2.5 * ai
            sl = entry - init_r
            cur_sl = sl
            hi_close = entry
            x_idx = min(i + 36, n - 1)
            x_px, rsn = float(c[x_idx]), "time_36h"
            for j in range(i + 1, min(i + 37, n)):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), cur_sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    if cur_sl > sl and rsn == "sl":
                        rsn = "trail_sl" if trail_atr is not None else "be_sl"
                    break
                cj = float(c[j])
                if cj > hi_close:
                    hi_close = cj
                if be_r is not None and cj >= entry + be_r * init_r:
                    cur_sl = max(cur_sl, entry)
                if trail_atr is not None:
                    cur_sl = max(cur_sl, hi_close - trail_atr * ai)
            ts_in = idxs[i + 1]
            if pm.request_signal_slot("USDJPY", ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, risk_pct)
                sp_v = float(sp[i + 1]) if (sp is not None and np.isfinite(sp[i + 1]) and sp[i + 1] > 0) else None
                res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, cur_sl, None, sp_v, risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    cd = consistency_metrics(s.loc[s.index <= DEV_END])
    cv = consistency_metrics(s.loc[s.index >= VAL_START])
    print(
        f"  {name:<26} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} "
        f"CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% "
        f"| D:{cd['raw_cal']:4.2f}({cd['ret_pct']:+4.1f}/{cd['dd_pct']:3.1f}) V:{cv['raw_cal']:4.2f}({cv['ret_pct']:+4.1f}/{cv['dd_pct']:3.1f})"
    )
    return {"all": c, "dev": cd, "val": cv}


def main():
    _unlock()
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    uj_h2 = _resamp(uj, 120)
    nq_h4 = _resamp(nq, 240)

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)

    t_orig = m1["D90_2_Yen_BO"][0]
    t_def = _run_d90_2_managed(uj_h2, 1.0)
    d_pnl = abs(sum(t.net_pnl_usd for t in t_orig) - sum(t.net_pnl_usd for t in t_def))
    print(f"=== PARITY CHECK: orig vs _run_d90_2_managed(default): n={len(t_orig)}/{len(t_def)} diff=${d_pnl:.4f} ===")
    assert d_pnl < 1e-6, f"Parity mismatch: {d_pnl}"

    # Quick mutation proof on _run_d90_2_managed(trail_atr=3.5)
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    uj_m = uj_h2.copy()
    for col in ("open", "high", "low", "close"):
        uj_m.loc[uj_m.index >= t_sh, col] *= 1.40
    tb = [t for t in _run_d90_2_managed(uj_h2, 1.0, trail_atr=3.5) if pd.Timestamp(t.exit_time) < t_sh]
    tm = [t for t in _run_d90_2_managed(uj_m, 1.0, trail_atr=3.5) if pd.Timestamp(t.exit_time) < t_sh]
    md = max((abs(a.net_pnl_usd - b.net_pnl_usd) for a, b in zip(tb, tm)), default=0.0)
    assert len(tb) == len(tm) and md == 0.0
    print(f"=== MUTATION PROOF (_run_d90_2_managed TR3.5): {len(tb)} trades, max |diff|={md:.12f} ===\n")

    s1, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)
    res = {"parity_diff": d_pnl, "mutation_diff": md, "v5_1x": {}, "v5_2x": {}}
    res["v5_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s1)
    res["v5_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s2)

    d2_sc = m1["D90_2_Yen_BO"][1]
    h4_sc = m1["BB_H4_US100"][1]

    variants = [
        ("D2_BE1.0R",     dict(be_r=1.0),       None),
        ("D2_BE1.5R",     dict(be_r=1.5),       None),
        ("D2_TR2.5A",     dict(trail_atr=2.5),  None),
        ("D2_TR3.0A",     dict(trail_atr=3.0),  None),
        ("D2_TR3.5A",     dict(trail_atr=3.5),  None),
        ("D2_TR4.0A",     dict(trail_atr=4.0),  None),
        ("D2_TR3.0+H4B2", dict(trail_atr=3.0),  dict(sl_atr=1.5, max_b=72, be_r=2.0)),
        ("D2_TR3.5+H4B2", dict(trail_atr=3.5),  dict(sl_atr=1.5, max_b=72, be_r=2.0)),
    ]
    print()
    for lbl, kw_d2, kw_h4 in variants:
        mm1, mm2 = dict(m1), dict(m2)
        mm1["D90_2_Yen_BO"] = (_run_d90_2_managed(uj_h2, 1.0, **kw_d2), d2_sc)
        mm2["D90_2_Yen_BO"] = (_run_d90_2_managed(uj_h2, 2.0, **kw_d2), d2_sc)
        if kw_h4 is not None:
            mm1["BB_H4_US100"] = (_run_bb_managed(nq_h4, "US100", 1.0, **kw_h4), h4_sc)
            mm2["BB_H4_US100"] = (_run_bb_managed(nq_h4, "US100", 2.0, **kw_h4), h4_sc)
        ss1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        ss2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        res["v5_1x"][lbl] = _row(f"{lbl} (1x)", ss1)
        res["v5_2x"][lbl] = _row(f"{lbl} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
