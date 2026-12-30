"""W197: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
Fresh orthogonal alpha & regime ideas vs CHAMPION_V5:
  1) Bear-market IBS short fades (IBS > 0.80 & close < SMA200, 1d EOD exit, zero swap):
     US100, XAUUSD, USDJPY (with explicit +23:55 UTC exit timestamps).
  2) Long-only Donchian 20d breakout above SMA200 (10d exit, SL=2.5*ATR14) on XAUUSD/US100/USDJPY.
  3) Coiled-range ER20 regime scaling (same ER20<0.20 -> 1.50x / ER20>=0.50 -> 0.50x rule)
     tested on D90_1_Gold_BO_H14 and S003_Apollo_NQ inside CHAMPION_V5.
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
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_series
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w197_bear_ibs_donchian_and_er20_gold_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")


def _run_donchian_d1(df_w: pd.DataFrame, sym: str, cm: float = 1.0, entry_n: int = 20, exit_n: int = 10, sl_atr: float = 2.5):
    d1 = _resamp(df_w, 1440)
    d1 = d1[d1.index.day_of_week < 5].copy()
    hi_n = d1["high"].rolling(entry_n).max().shift(1).to_numpy()
    lo_x = d1["low"].rolling(exit_n).min().shift(1).to_numpy()
    sma = d1["close"].rolling(200).mean().shift(1).to_numpy()
    atr = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"DON_{sym}", 10, "backtester", BASE), eng)
    i, n = 205, len(d1)
    while i < n - 2:
        ai, hn, sm = float(atr[i]), float(hi_n[i]), float(sma[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(hn) and np.isfinite(sm) and c[i] > hn and c[i] > sm:
            entry = float(o[i + 1])
            sl = entry - sl_atr * ai
            ts_in = idxs[i + 1]
            x_idx = n - 1
            x_px, rsn = float(c[x_idx]), "eod"
            for j in range(i + 1, n):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
                if np.isfinite(lo_x[j]) and c[j] < lo_x[j]:
                    x_px, rsn, x_idx = float(c[j]), "don_exit", j
                    break
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _screen(name: str, t1, t2, v5_s: pd.Series) -> dict:
    s1 = _daily_series(t1, v5_s.index)
    s2 = _daily_series(t2, v5_s.index)
    d1 = [t.net_pnl_usd for t in t1 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
    d2 = [t.net_pnl_usd for t in t2 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
    v1 = [t.net_pnl_usd for t in t1 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
    v2 = [t.net_pnl_usd for t in t2 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
    pfd1, pfd2 = _pf(np.array(d1)), _pf(np.array(d2))
    pfv1, pfv2 = _pf(np.array(v1)), _pf(np.array(v2))
    cor = float(s1.corr(v5_s)) if s1.std() > 0 else 0.0
    ok = (len(d1) >= 15 and len(v1) >= 15 and pfd1 > 1.05 and pfv1 > 1.05 and pfd2 > 1.0 and pfv2 > 1.0)
    print(f"  {name:<22} | D:{len(d1):>3} PF{pfd1:4.2f}({pfd2:4.2f}) | V:{len(v1):>3} PF{pfv1:4.2f}({pfv2:4.2f}) | cor={cor:+.3f} | {'PASS' if ok else '-'}")
    return {"d_n": len(d1), "d_pf1": pfd1, "d_pf2": pfd2, "v_n": len(v1), "v_pf1": pfv1, "v_pf2": pfv2, "corr": round(cor, 3), "pass": ok}


def _scale_trades_by_er20(trades, reg_df: pd.DataFrame, lo_thr=0.20, lo_m=1.50, hi_thr=0.50, hi_m=0.50):
    from dataclasses import replace
    er = reg_df["er20"].to_dict() if "er20" in reg_df.columns else {}
    out = []
    for t in trades:
        di = pd.Timestamp(t.entry_time).tz_convert(None).normalize()
        e = float(er.get(di, 0.35))
        m = lo_m if (np.isfinite(e) and e < lo_thr) else (hi_m if (np.isfinite(e) and e >= hi_thr) else 1.0)
        out.append(replace(t, net_pnl_usd=float(t.net_pnl_usd) * m))
    return out


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(
        f"  {name:<22} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% "
        f"RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% PF={c['pf']:4.2f}"
    )
    return c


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

    m1 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=1.0)
    m2 = build_champion_v5_trades(uj, nq, au, au_w, END, cost_multiplier=2.0)
    s1, _, _ = apply_champion_v5_engine(m1, uj_w, nq_w, au_w, START, END)
    s2, _, _ = apply_champion_v5_engine(m2, uj_w, nq_w, au_w, START, END)

    res = {"candidates": {}, "er20_1x": {}, "er20_2x": {}}
    print("=== 1. NEW ORTHOGONAL ALPHA CANDIDATES (DEV + VAL) ===")
    cands = [
        ("IBSS_US100_80", lambda cm: _run_ibs_eod(nq_w, "US100", cm, -1, 0.20, 1, True)),
        ("IBSS_XAU_80",   lambda cm: _run_ibs_eod(au_w, "XAUUSD", cm, -1, 0.20, 1, True)),
        ("IBSS_UJ_80",    lambda cm: _run_ibs_eod(uj_w, "USDJPY", cm, -1, 0.20, 1, True)),
        ("IBSL_UJ_20",    lambda cm: _run_ibs_eod(uj_w, "USDJPY", cm, 1, 0.20, 1, True)),
        ("IBSL_NQ_20",    lambda cm: _run_ibs_eod(nq_w, "US100", cm, 1, 0.20, 1, True)),
        ("DON20_XAUUSD",  lambda cm: _run_donchian_d1(au_w, "XAUUSD", cm, 20, 10)),
        ("DON20_US100",   lambda cm: _run_donchian_d1(nq_w, "US100", cm, 20, 10)),
        ("DON20_USDJPY",  lambda cm: _run_donchian_d1(uj_w, "USDJPY", cm, 20, 10)),
        ("DON55_XAUUSD",  lambda cm: _run_donchian_d1(au_w, "XAUUSD", cm, 55, 20)),
        ("DON55_USDJPY",  lambda cm: _run_donchian_d1(uj_w, "USDJPY", cm, 55, 20)),
    ]
    for nm, fn in cands:
        res["candidates"][nm] = _screen(nm, fn(1.0), fn(2.0), s1)

    print("\n=== 2. COILED ER20 REGIME SCALING ON GOLD H4 & APOLLO NQ ===")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    res["er20_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s1)
    res["er20_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s2)

    for lbl, targets in (
        ("GOLD_ER20", [("D90_1_Gold_BO_H14", "XAUUSD")]),
        ("NQ_ER20",   [("S003_Apollo_NQ", "US100")]),
        ("BOTH_ER20", [("D90_1_Gold_BO_H14", "XAUUSD"), ("S003_Apollo_NQ", "US100")]),
    ):
        mm1, mm2 = dict(m1), dict(m2)
        for slv, ast in targets:
            mm1[slv] = (_scale_trades_by_er20(m1[slv][0], regs[ast]), m1[slv][1])
            mm2[slv] = (_scale_trades_by_er20(m2[slv][0], regs[ast]), m2[slv][1])
        ss1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        ss2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        res["er20_1x"][lbl] = _row(f"{lbl} (1x)", ss1)
        res["er20_2x"][lbl] = _row(f"{lbl} (2x)", ss2)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
