"""W187: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
  1) Verify standalone engine/core_engine/champion_v5_book.py parity on DEV+VAL (1x & 2x).
  2) Test strictly causal exit/trade-management upgrades on D90_1_Gold_BO_H14 (H4):
     - Shorter time cap (42b=7d, 56b=9.3d, 72b=12d vs base 84b=14d) to cut swap drag
     - Causal breakeven stop after bar close >= entry + k*R (1.5R, 2.0R)
     - Causal chandelier trailing stop max(SL, highest_close - m*ATR20) (2.5A, 3.0A, 3.5A)
     Evaluate BOTH standalone AND inside CHAMPION_V5 (RawCal + ShavCal20 + YrCV + MinYr).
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
from w76_combined_11_book_2018_2026 import _resamp, _sp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w187_gold_bo_exits_and_v5_parity_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _run_gold_bo_h4_managed(
    au_m5: pd.DataFrame,
    cm: float = 1.0,
    max_b: int = 84,
    be_r: float | None = None,
    trail_atr: float | None = None,
):
    """Strictly causal H4 Gold breakout (matches run_gold_bo(tfs=(240,)) when default)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBOM", 7, "backtester", BASE, max_trades_per_day_per_pair=6), eng)
    df = _resamp(au_m5, 240)
    a = _atr(df, 20).shift(1).to_numpy()
    mid = df["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + 3.2 * sd
    ema = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 205, len(df)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ema[i]) and c[i] > float(ema[i]) and np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            ts_in = idxs[i + 1]
            ds = ts_in.strftime("%Y-%m-%d")
            sp_in = _sp(sp, i + 1)
            entry = float(o[i + 1])
            init_r = 1.6 * ai
            sl = entry - init_r
            cur_sl = sl
            hi_close = entry
            x_idx = min(i + max_b, n - 1)
            x_px, rsn = float(c[x_idx]), f"time_{max_b}b"
            for j in range(i + 1, min(i + max_b + 1, n)):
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
            if pm.request_signal_slot("XAUUSD_240", ds):
                lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, sp_in, risk_usd_override=ru)
                pm.log_trade_from_execution("XAUUSD_240", ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(
        f"  {name:<26} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} "
        f"CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Gr={c['grmo_pct']:4.1f}% PF={c['pf']:4.2f}"
    )
    return c


def _st_stats(trades, label: str) -> dict:
    ts = [t for t in trades if START <= pd.Timestamp(t.exit_time) <= END]
    pnl = np.array([t.net_pnl_usd for t in ts], dtype=float)
    eq = np.cumsum(pnl)
    dd = float((np.maximum.accumulate(eq) - eq).max()) if len(eq) else 0.0
    sw = float(sum(t.swap_cost_usd for t in ts))
    fees = float(sum(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd for t in ts))
    out = {"n": len(pnl), "net": round(float(pnl.sum()), 1), "dd": round(dd, 1), "pf": _pf(pnl), "swap": round(sw, 1), "fees": round(fees, 1)}
    print(f"    {label:<18} | n={out['n']:>3} net=${out['net']:>+8.1f} dd=${out['dd']:>6.1f} PF={out['pf']:4.2f} swap=${out['swap']:>6.1f} fees=${out['fees']:>6.1f}")
    return out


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

    print("=== 1. STANDALONE champion_v5_book.py PARITY (DEV+VAL) ===")
    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)
    res = {"parity_1x": _row("V5_BOOK (1x)", s1), "parity_2x": _row("V5_BOOK (2x)", s2), "gold_standalone": {}, "v5_1x": {}, "v5_2x": {}}

    # Sanity-check our default managed runner matches original run_gold_bo(tfs=(240,))
    t_orig = m1["D90_1_Gold_BO_H14"][0]
    t_def = _run_gold_bo_h4_managed(au, 1.0, max_b=84)
    pnl_orig = sum(t.net_pnl_usd for t in t_orig)
    pnl_def = sum(t.net_pnl_usd for t in t_def)
    print(f"  Gold H4 parity check: orig=${pnl_orig:+.2f} ({len(t_orig)}) vs managed_def=${pnl_def:+.2f} ({len(t_def)}) diff=${abs(pnl_orig-pnl_def):.4f}")

    variants = [
        ("BASE_84b", dict(max_b=84)),
        ("CAP_72b",  dict(max_b=72)),
        ("CAP_56b",  dict(max_b=56)),
        ("CAP_42b",  dict(max_b=42)),
        ("BE_1.5R",  dict(max_b=84, be_r=1.5)),
        ("BE_2.0R",  dict(max_b=84, be_r=2.0)),
        ("TR_2.5A",  dict(max_b=84, trail_atr=2.5)),
        ("TR_3.0A",  dict(max_b=84, trail_atr=3.0)),
        ("TR_3.5A",  dict(max_b=84, trail_atr=3.5)),
    ]

    print("\n=== 2. GOLD H4 BREAKOUT STANDALONE EXITS (1x, DEV+VAL) ===")
    for lbl, kw in variants:
        res["gold_standalone"][lbl] = _st_stats(_run_gold_bo_h4_managed(au, 1.0, **kw), lbl)

    print("\n=== 3. CHAMPION_V5 + GOLD H4 EXIT VARIANTS (DEV+VAL) ===")
    gold_sc = m1["D90_1_Gold_BO_H14"][1]
    for lbl, kw in variants[1:]:
        mm1 = dict(m1)
        mm1["D90_1_Gold_BO_H14"] = (_run_gold_bo_h4_managed(au, 1.0, **kw), gold_sc)
        ss1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        res["v5_1x"][lbl] = _row(f"V5+{lbl} (1x)", ss1)

        mm2 = dict(m2)
        mm2["D90_1_Gold_BO_H14"] = (_run_gold_bo_h4_managed(au, 2.0, **kw), gold_sc)
        ss2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        res["v5_2x"][lbl] = _row(f"V5+{lbl} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
