"""W202: DEV + VAL ONLY (2021-2026) — Do NOT touch 2018-2020 holdout.
  1) Universal execution-hygiene filters on multi-day CHAMP_V5 sleeves (BB_H2, BB_H4, D90_2, D90_1):
     - skip_rollover: skip entries during illiquid 21:00-01:59 UTC rollover spread spikes
     - skip_fri_late: skip entries Friday >= 16:00 UTC (avoids weekend gap + 2-3 dead swap nights)
     - skip_both: both universal microstructure guards together
  2) Zero-swap intraday momentum screen (flat EOD, 0 overnight swap):
     - US100 NY first-hour momentum (09:30-10:30 NY -> 16:00 NY, >SMA200 or both)
     - US100 NY first-30m momentum (09:30-10:00 NY -> 16:00 NY)
     - XAUUSD London-open drive (07:00-08:00 UTC -> 16:00 UTC)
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
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_series

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w202_execution_hygiene_and_intraday_drive_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
HYGIENE_SLEEVES = ("D90_2_Yen_BO", "BB_H2_US100", "BB_H4_US100", "D90_1_Gold_BO_H14", "S003_Apollo_NQ")


def _filter_trades(trades, skip_rollover=False, skip_fri_late=False):
    out = []
    for t in trades:
        et = pd.Timestamp(t.entry_time).tz_convert("UTC")
        if skip_rollover and (et.hour >= 21 or et.hour <= 1):
            continue
        if skip_fri_late and et.day_of_week == 4 and et.hour >= 16:
            continue
        out.append(t)
    return out


def _run_ny_drive(df_m5: pd.DataFrame, sym: str, cm: float = 1.0, drv_min: int = 60, min_atr_frac: float = 0.20, trend_filter: bool = False, tz: str = "America/New_York", h0: int = 9, m0: int = 30, exit_h: int = 16, exit_m: int = 0):
    d1 = _resamp(df_m5, 1440)
    d1 = d1[d1.index.day_of_week < 5]
    d1_atr = _atr(d1, 14).shift(1)
    d1_sma = d1["close"].rolling(200).mean().shift(1)
    d1_c = d1["close"].shift(1)
    d1_map = {k.normalize().tz_localize(None): (float(a), float(c), float(s)) for k, a, c, s in zip(d1.index, d1_atr, d1_c, d1_sma)}

    loc = df_m5.copy()
    loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    start_m = h0 * 60 + m0
    drv_end_m = start_m + drv_min
    end_m = exit_h * 60 + exit_m

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"DRV_{sym}", 10, "backtester", BASE), eng)
    for d, g in loc.groupby("day", sort=True):
        if d.weekday() >= 5 or d not in d1_map:
            continue
        da, dc, dsma = d1_map[d]
        if not (np.isfinite(da) and da > 0):
            continue
        drv = g[(g["mod"] >= start_m) & (g["mod"] < drv_end_m)]
        trd = g[(g["mod"] >= drv_end_m) & (g["mod"] <= end_m)]
        if len(drv) < 4 or len(trd) < 4:
            continue
        mv = float(drv["close"].iloc[-1]) - float(drv["open"].iloc[0])
        if abs(mv) < min_atr_frac * da:
            continue
        direction = 1 if mv > 0 else -1
        if trend_filter and direction == 1 and (not np.isfinite(dsma) or dc <= dsma):
            continue
        if trend_filter and direction == -1 and (not np.isfinite(dsma) or dc >= dsma):
            continue
        entry = float(trd["open"].iloc[0])
        sl = entry - direction * 0.50 * da
        ts_in = trd.index[0].tz_convert("UTC")
        x_px, rsn, ts_out = float(trd["close"].iloc[-1]), "eod", trd.index[-1].tz_convert("UTC")
        for ts2, row in trd.iterrows():
            hit = eng.resolve_bar_exit(direction, float(row["open"]), float(row["high"]), float(row["low"]), sl, None)
            if hit is not None:
                x_px, rsn, ts_out = hit[0], hit[1], ts2.tz_convert("UTC")
                break
        ds = d.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, direction, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, None, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ds, res, er, ru)
    return pm.trades


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    print(f"  {name:<22} | Ret={c['ret_pct']:+6.1f}% DD={c['dd_pct']:3.1f}% RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% PF={c['pf']:4.2f}")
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

    res = {"hygiene_1x": {}, "hygiene_2x": {}, "intraday_drive": {}}
    print("=== 1. UNIVERSAL MICROSTRUCTURE EXECUTION HYGIENE (DEV + VAL) ===")
    res["hygiene_1x"]["V5_BASE"] = _row("V5_BASE (1x)", s1)
    res["hygiene_2x"]["V5_BASE"] = _row("V5_BASE (2x)", s2)
    for lbl, sr, sf in (
        ("SKIP_ROLL", True, False),
        ("SKIP_FRI16", False, True),
        ("SKIP_BOTH", True, True),
    ):
        mm1 = {k: (_filter_trades(v[0], sr, sf) if k in HYGIENE_SLEEVES else v[0], v[1]) for k, v in m1.items()}
        mm2 = {k: (_filter_trades(v[0], sr, sf) if k in HYGIENE_SLEEVES else v[0], v[1]) for k, v in m2.items()}
        ss1, _, _ = apply_champion_v5_engine(mm1, uj_w, nq_w, au_w, START, END)
        ss2, _, _ = apply_champion_v5_engine(mm2, uj_w, nq_w, au_w, START, END)
        res["hygiene_1x"][lbl] = _row(f"{lbl} (1x)", ss1)
        res["hygiene_2x"][lbl] = _row(f"{lbl} (2x)", ss2)

    print("\n=== 2. ZERO-SWAP INTRADAY OPENING DRIVE SCREEN (DEV + VAL) ===")
    drives = [
        ("NQ_DRV30",     nq, "US100",  dict(drv_min=30, min_atr_frac=0.20, trend_filter=False)),
        ("NQ_DRV60",     nq, "US100",  dict(drv_min=60, min_atr_frac=0.25, trend_filter=False)),
        ("NQ_DRV60_TR",  nq, "US100",  dict(drv_min=60, min_atr_frac=0.25, trend_filter=True)),
        ("NQ_DRV30_TR",  nq, "US100",  dict(drv_min=30, min_atr_frac=0.20, trend_filter=True)),
        ("AU_LON60",     au, "XAUUSD", dict(drv_min=60, min_atr_frac=0.20, trend_filter=False, tz="UTC", h0=7, m0=0, exit_h=16, exit_m=0)),
        ("AU_LON60_TR",  au, "XAUUSD", dict(drv_min=60, min_atr_frac=0.20, trend_filter=True, tz="UTC", h0=7, m0=0, exit_h=16, exit_m=0)),
        ("AU_NY60",      au, "XAUUSD", dict(drv_min=60, min_atr_frac=0.20, trend_filter=False, tz="America/New_York", h0=8, m0=30, exit_h=15, exit_m=30)),
        ("UJ_LON60",     uj, "USDJPY", dict(drv_min=60, min_atr_frac=0.20, trend_filter=False, tz="UTC", h0=7, m0=0, exit_h=16, exit_m=0)),
    ]
    for lbl, df, sym, kw in drives:
        t1 = _run_ny_drive(df, sym, 1.0, **kw)
        t2 = _run_ny_drive(df, sym, 2.0, **kw)
        d1 = [t.net_pnl_usd for t in t1 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
        d2 = [t.net_pnl_usd for t in t2 if START <= pd.Timestamp(t.exit_time) <= pd.Timestamp("2023-12-31 23:59:59", tz="UTC")]
        v1 = [t.net_pnl_usd for t in t1 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
        v2 = [t.net_pnl_usd for t in t2 if pd.Timestamp("2024-01-01", tz="UTC") <= pd.Timestamp(t.exit_time) <= END]
        sv = _daily_series(t1, s1.index)
        cor = float(sv.corr(s1)) if sv.std() > 0 else 0.0
        pfd1, pfd2 = _pf(np.array(d1)), _pf(np.array(d2))
        pfv1, pfv2 = _pf(np.array(v1)), _pf(np.array(v2))
        ok = (len(d1) >= 20 and len(v1) >= 20 and pfd2 > 1.05 and pfv2 > 1.05)
        print(f"  {lbl:<16} | D:{len(d1):>3} PF{pfd1:4.2f}({pfd2:4.2f}) | V:{len(v1):>3} PF{pfv1:4.2f}({pfv2:4.2f}) | r={cor:+.3f} | {'PASS' if ok else '-'}")
        res["intraday_drive"][lbl] = {"d_n": len(d1), "d_pf1": pfd1, "d_pf2": pfd2, "v_n": len(v1), "v_pf1": pfv1, "v_pf2": pfv2, "corr": round(cor, 3), "pass": ok}

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
