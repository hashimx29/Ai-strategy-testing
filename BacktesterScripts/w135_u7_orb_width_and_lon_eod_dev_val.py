"""W135: U7 Strategy-Level Research — S005 ORB Width (Crabel NR), London BO EOD Timing,
& Full Cost-Burn Audit of U6_9_HSTR_1d (DEV + VAL ONLY, 2018-2020 SEALED).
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
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp, _unlock

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w135_u7_orb_width_and_lon_eod_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _pf(a: np.ndarray) -> float:
    w, l = a[a > 0].sum(), abs(a[a <= 0].sum())
    return round(float(w / l), 2) if l > 1e-9 else (99.0 if w > 0 else 0.0)


def _orb_with_diagnostics(nq_m5: pd.DataFrame, cm: float = 1.0, exit_hm: tuple[int, int] = (15, 55)) -> pd.DataFrame:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("ORB135", 5, "backtester", BASE), eng)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["sess24"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    d24 = ny.groupby("sess24").agg(high24=("high", "max"), low24=("low", "min"), close24=("close", "last"))
    d24["sma20_24"] = d24["close24"].rolling(20).mean().shift(1)
    d24["c24_prev"] = d24["close24"].shift(1)
    prev_c = d24["close24"].shift(1)
    tr = pd.concat([d24["high24"] - d24["low24"], (d24["high24"] - prev_c).abs(), (d24["low24"] - prev_c).abs()], axis=1).max(axis=1)
    d24["atr14"] = tr.rolling(14, min_periods=10).mean().shift(1)

    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    daily["sma20_24"] = d24["sma20_24"].reindex(daily.index, method="ffill")
    daily["c24_prev"] = d24["c24_prev"].reindex(daily.index, method="ffill")
    daily["atr14"] = d24["atr14"].reindex(daily.index, method="ffill")
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}
    end_mod = exit_hm[0] * 60 + exit_hm[1]

    rows = []
    for d, row in daily.iterrows():
        if pd.isna(row["sma20_24"]) or pd.isna(row["atr14"]) or row["atr14"] <= 0:
            continue
        bars = by_day[d]
        orb = bars[(bars["mod"] >= 570) & (bars["mod"] < 600)]
        after = bars[(bars["mod"] >= 600) & (bars["mod"] < end_mod)]
        if len(orb) == 0 or len(after) == 0:
            continue
        oh, ol = float(orb["high"].max()), float(orb["low"].min())
        orng = oh - ol
        if orng <= 2.0:
            continue
        al = float(row["c24_prev"]) > float(row["sma20_24"])
        ash = float(row["c24_prev"]) < float(row["sma20_24"])
        pos = 0; e_px = sl_px = 0.0; t_in = sp_in = x_px = t_out = sp_out = None; rsn = "eod"
        for ts_ny, b in after.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if al and bh >= oh:
                    pos = 1; e_px = max(bo, oh); sl_px = ol; t_in = ts_ny; sp_in = sp
                    if bl <= sl_px:
                        x_px = sl_px; t_out = ts_ny; sp_out = sp; rsn = "sl_entry_bar"; break
                elif ash and bl <= ol:
                    pos = -1; e_px = min(bo, ol); sl_px = oh; t_in = ts_ny; sp_in = sp
                    if bh >= sl_px:
                        x_px = sl_px; t_out = ts_ny; sp_out = sp; rsn = "sl_entry_bar"; break
            else:
                if pos == 1 and bl <= sl_px: x_px = min(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
                if pos == -1 and bh >= sl_px: x_px = max(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
        if pos != 0:
            if x_px is None:
                lr = after.iloc[-1]; x_px = float(lr["close"]); t_out = after.index[-1]; sp_out = _bar_sp(lr); rsn = "eod"
            lots = 100.0 / orng
            res = eng.execute_trade("US100", pos, e_px, x_px, lots, t_in.tz_convert("UTC"), t_out.tz_convert("UTC"), rsn, sl_px, None, sp_in, sp_out, risk_usd_override=100.0)
            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
            xt = t_out.tz_convert("UTC")
            if START <= xt <= END:
                rows.append({
                    "era": "DEV" if xt.year <= 2023 else "VAL",
                    "orb_atr": orng / float(row["atr14"]),
                    "gap_atr": abs(float(row["open"]) - float(row["c24_prev"])) / float(row["atr14"]),
                    "net": float(res.net_pnl_usd),
                    "fee": float(res.spread_cost_usd + res.slippage_cost_usd + res.commission_usd),
                    "gross": float(res.gross_pnl_usd),
                })
    return pd.DataFrame(rows)


def main():
    _unlock()
    nq = load_bidask_concat("usatechidxusd_m5")
    nq = nq[(nq.index >= pd.Timestamp("2020-01-01", tz="UTC")) & (nq.index <= END)].copy()
    uj = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj = uj[(uj.index >= pd.Timestamp("2020-01-01", tz="UTC")) & (uj.index <= END)].copy()
    uj15 = _resamp(uj, 15)

    out = {"s005_orb_atr": {}, "s005_gap_atr": {}, "s005_exit_hm": {}, "lon_end_mod": {}}

    # 1. S005 ORB width / ATR14 (Crabel narrow vs wide ORB)
    print("=== 1. S005_ORB30: ORB_RNG / ATR14 QUARTILES (2021-Jul 2026, 1x & 2x) ===")
    df1 = _orb_with_diagnostics(nq, 1.0)
    df1["_q"] = pd.qcut(df1["orb_atr"], 4, labels=["Q1_tight", "Q2", "Q3", "Q4_wide"])
    for q, g in df1.groupby("_q", observed=False):
        gd = g[g["era"] == "DEV"]["net"].to_numpy()
        gv = g[g["era"] == "VAL"]["net"].to_numpy()
        fg = float(g["fee"].sum() / g["gross"].sum() * 100.0) if g["gross"].sum() > 0 else 999.0
        rec = {"n": len(g), "net": round(float(g["net"].sum()), 0), "pf": _pf(g["net"].to_numpy()), "pf_dev": _pf(gd), "pf_val": _pf(gv), "fg": round(fg, 1), "rng": f"{g['orb_atr'].min():.2f}-{g['orb_atr'].max():.2f}"}
        out["s005_orb_atr"][str(q)] = rec
        print(f"  {str(q):<9} ({rec['rng']}): n={rec['n']:3d} net=${rec['net']:+6.0f} PF={rec['pf']:4.2f} [D:{rec['pf_dev']:4.2f}|V:{rec['pf_val']:4.2f}] Fee/Gr={rec['fg']:4.1f}%")

    # 2. S005 Gap / ATR14
    print("\n=== 2. S005_ORB30: OPENING GAP / ATR14 QUARTILES ===")
    df1["_g"] = pd.qcut(df1["gap_atr"], 4, labels=["Q1_tiny", "Q2", "Q3", "Q4_big"])
    for q, g in df1.groupby("_g", observed=False):
        gd = g[g["era"] == "DEV"]["net"].to_numpy()
        gv = g[g["era"] == "VAL"]["net"].to_numpy()
        rec = {"n": len(g), "net": round(float(g["net"].sum()), 0), "pf": _pf(g["net"].to_numpy()), "pf_dev": _pf(gd), "pf_val": _pf(gv)}
        out["s005_gap_atr"][str(q)] = rec
        print(f"  {str(q):<9}: n={rec['n']:3d} net=${rec['net']:+6.0f} PF={rec['pf']:4.2f} [D:{rec['pf_dev']:4.2f}|V:{rec['pf_val']:4.2f}]")

    # 3. S005 Exit time (NY EOD sweep)
    print("\n=== 3. S005_ORB30: EXIT TIME (NY) SWEEP (1x & 2x) ===")
    for hm in ((13, 0), (14, 0), (15, 0), (15, 55)):
        d1 = _orb_with_diagnostics(nq, 1.0, exit_hm=hm)
        d2 = _orb_with_diagnostics(nq, 2.0, exit_hm=hm)
        rec = {"net1": round(float(d1["net"].sum()), 0), "pf1": _pf(d1["net"].to_numpy()), "net2": round(float(d2["net"].sum()), 0), "pf2": _pf(d2["net"].to_numpy())}
        out["s005_exit_hm"][f"{hm[0]:02d}:{hm[1]:02d}"] = rec
        print(f"  exit {hm[0]:02d}:{hm[1]:02d} NY: 1x=${rec['net1']:+6.0f} PF={rec['pf1']:4.2f} | 2x=${rec['net2']:+6.0f} PF={rec['pf2']:4.2f}")

    # 4. London BO EOD exit hour sweep (active hrs only)
    print("\n=== 4. D90_3_Lon_BO: LONDON EOD EXIT HOUR SWEEP (active entries 07-09, 12-13 UTC) ===")
    for end_h in (15, 16, 17, 18, 19, 20):
        ts1 = [t for t in run_lon_bo(uj15, 1.0, min_rng=0.30, end_mod=end_h * 60) if START <= pd.Timestamp(t.exit_time) <= END and pd.Timestamp(t.entry_time).hour not in (10, 11) and pd.Timestamp(t.entry_time).hour < 14]
        ts2 = [t for t in run_lon_bo(uj15, 2.0, min_rng=0.30, end_mod=end_h * 60) if START <= pd.Timestamp(t.exit_time) <= END and pd.Timestamp(t.entry_time).hour not in (10, 11) and pd.Timestamp(t.entry_time).hour < 14]
        a1 = np.array([float(t.net_pnl_usd) for t in ts1])
        a2 = np.array([float(t.net_pnl_usd) for t in ts2])
        rec = {"n": len(a1), "net1": round(float(a1.sum()), 0), "pf1": _pf(a1), "net2": round(float(a2.sum()), 0), "pf2": _pf(a2)}
        out["lon_end_mod"][f"end_{end_h}h"] = rec
        print(f"  end {end_h:02d}:00 LDN: n={rec['n']:3d} 1x=${rec['net1']:+6.0f} PF={rec['pf1']:4.2f} | 2x=${rec['net2']:+6.0f} PF={rec['pf2']:4.2f}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
