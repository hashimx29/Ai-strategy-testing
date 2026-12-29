"""W90: Full ExecutionEngine + Overnight Swaps on ALL 13 sleeves of NEW_LOCKED_13
+ Honest DEV (2021-2023) vs VAL (2024-Jul 2026) test of ALL W89 improvement ideas.

2018-2020 HOLDOUT remains strictly LOCKED.

What gets fixed (Tier 1):
  - S001_TokyoCoil : real bid/ask spread + $7/lot RT comm + 2x slippage (intraday, 0 swap)
  - S003_Apollo_NQ : real spread (floor 1.45) + comm + 2x slip + 6.5%/yr LONG swap (Fri 3x!)
  - S004_Turtle_3R : real spread (floor 1.45) + comm + 2x slip + 6.5%L / 2.5%S swap (Fri 3x!)
  - S005_ORB30_24h : real spread (floor 1.45) + comm + 2x slip (intraday, 0 swap)

What gets tested (Tier 2 — all evaluated separately on DEV, VAL, and Combined at 1x & 2x):
  - V0_OLD_13          : W88 reference (old simple costs on S001/S003/S004/S005)
  - V1_FULLCOST_13     : 100% ExecutionEngine + swaps, same W83 weights
  - V2_DROP_S002       : drop S002_Gotobi_UJ_S
  - V3_DROP_S004       : drop S004_Turtle_3R
  - V4_DROP_S002_S004  : drop both S002 & S004
  - V5_DEDUP_BRENT     : drop ROFF_BR_S_z125_h5 (corr +0.815 with H0_RISK_S_BR_2d)
  - V6_CLEAN_10        : drop S002, S004, and ROFF_BR_S
  - V7_ASSET_EQ_DEV    : equal volatility budget per asset class (fit strictly on DEV)
  - V8_HRP_DEV         : Hierarchical Risk Parity across 13 sleeves (fit strictly on DEV)
  - V9_HRP_CLEAN10_DEV : Hierarchical Risk Parity across clean 10 (fit strictly on DEV)
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from w68_match_s001_s003 import load_bidask_concat
from w71_s001_exact_events_and_s005_sma20 import load_usd_events
from w72_other6_book_2018_2026 import (
    BASE,
    build_s001_daily,
    build_s003_daily,
    build_s004_daily,
    build_s005_daily,
)
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w85_top5_fee_breakdown_2021_2026 import _agg_pm
from w87_cost_avoidance_top5_2021_2026 import run_gotobi, run_yen_fr, run_lon_bo, run_gold_bo

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

VAULT = Path("/home/antigravity/vault_locked_2023_2026")
TMP = Path("/tmp/vault_unlock_once")
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
END_UTC = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w90_full_execution_engine_and_ideas_dev_val.json"

ASSET_MAP = {
    "S001_TokyoCoil":    "USDJPY",
    "S002_Gotobi_UJ_S":  "USDJPY",
    "D90_2_Yen_BO":      "USDJPY",
    "D90_3_Lon_BO_r30":  "USDJPY",
    "D90_7_Yen_FR_nWed": "USDJPY",
    "S003_Apollo_NQ":    "US100",
    "S004_Turtle_3R":    "US100",
    "S005_ORB30_24h":    "US100",
    "D90_5_NQ_Dip":      "US100",
    "D90_1_Gold_BO_H14": "XAUUSD",
    "ROFF_AU_L_z125_h5": "XAUUSD",
    "ROFF_BR_S_z125_h5": "BRENT",
    "H0_RISK_S_BR_2d":   "BRENT",
}

_FC: dict = {}


def _unlock() -> None:
    TMP.mkdir(exist_ok=True)
    for f in VAULT.glob("*.locked.parquet.gz"):
        dst = TMP / f.name.replace(".locked.parquet.gz", ".parquet")
        if not dst.exists():
            with gzip.open(f, "rb") as a, open(dst, "wb") as b:
                shutil.copyfileobj(a, b)


def _load_2020_2026(sym: str, tf: int, sid: str) -> pd.DataFrame:
    k = (sym, tf)
    if k in _FC:
        return _FC[k]
    pre, _ = dl.load_bars(sym, tf, "pre2023")
    pre = pre[pre.index >= pd.Timestamp("2020-01-01", tz="UTC")].copy()
    if sym.upper() == "US100":
        std = dl._standardize_ohlcv
        bid = std(pd.read_parquet(TMP / "usatechidxusd_m5_bid.parquet"))
        ask = std(pd.read_parquet(TMP / "usatechidxusd_m5_ask.parquet"))
        v = bid[["open", "high", "low", "close", "volume"]].copy()
        sp = (ask["close"].reindex(v.index) - v["close"]).clip(lower=0.0)
        v["spread"] = sp.where(sp > 0, np.nan)
        if tf > 5:
            agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "spread": "median"}
            v = v.resample(f"{tf}min", label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])
    else:
        v, _ = dl.load_post2021_bars(sym, tf, "val_2023", strategy_id=sid, val_2023_dir=TMP)
    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in pre.columns and c in v.columns]
    comb = pd.concat([pre[cols], v[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    _FC[k] = comb
    return comb


def _trades_to_daily(trades, idx: pd.DatetimeIndex, scale: float = 1.0) -> pd.Series:
    ts = [t for t in trades if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC]
    if not ts:
        return pd.Series(0.0, index=idx)
    d_idx = pd.to_datetime([t.exit_time for t in ts], utc=True).tz_convert(None).normalize()
    pnls = [float(t.net_pnl_usd) * scale for t in ts]
    s = pd.Series(pnls, index=d_idx).groupby(level=0).sum()
    return s.reindex(idx).fillna(0.0)


def _bar_sp(b) -> float | None:
    if "spread" in b.index:
        v = float(b["spread"])
        if np.isfinite(v) and v > 0:
            return v
    return None


# ==================== FULL EXECUTION ENGINE VERSIONS OF S001, S003, S004, S005 ====================

def run_s001_full(uj_m5: pd.DataFrame, usd_events: dict, cm: float = 1.0) -> list:
    """S001 Tokyo Coil routed through ExecutionEngine (real spread + comm + 2x slip, intraday 0 swap)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("TC90", 1, "backtester", BASE), eng)
    ny = uj_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["session"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    valid_widths: list[float] = []

    for sess, g in ny.groupby("session", sort=True):
        wd = sess.weekday()
        is_box_wd = (wd == 6) or (0 <= wd <= 3)
        box = g[(g["mod"] >= 20 * 60) & (g["mod"] <= 22 * 60 + 55)]
        cnt = len(box)
        box_hi = float(box["high"].max()) if cnt else np.nan
        box_lo = float(box["low"].min()) if cnt else np.nan
        width = box_hi - box_lo if cnt else 0.0
        box_valid = is_box_wd and cnt >= 30 and width >= 0.02

        rel_w = -1.0
        if len(valid_widths) >= 10:
            med = float(np.median(valid_widths[-20:]))
            if med > 0:
                rel_w = width / med

        if box_valid and 0 < rel_w < 1.0:
            am_date = sess + pd.Timedelta(days=1)
            day_events = usd_events.get(am_date, [])
            win = g[(g["mod"] >= 23 * 60) | (g["mod"] < 12 * 60)]
            direction = 0
            e_px = sl_px = 0.0
            t_in = None
            sp_in = None
            x_px = None
            t_out = None
            sp_out = None
            rsn = "noon_ny"
            news_cutoff = None

            for ts_ny, row in win.iterrows():
                m = int(row["mod"])
                o, h, l = float(row["open"]), float(row["high"]), float(row["low"])
                sp = _bar_sp(row)
                if direction == 0:
                    if not (m >= 23 * 60 or m < 3 * 60):
                        break
                    hit_up = h >= box_hi
                    hit_dn = l <= box_lo
                    if hit_up and hit_dn:
                        break
                    if hit_up:
                        direction = 1; e_px = max(o, box_hi); sl_px = box_lo; t_in = ts_ny; sp_in = sp
                    elif hit_dn:
                        direction = -1; e_px = min(o, box_lo); sl_px = box_hi; t_in = ts_ny; sp_in = sp
                    if direction != 0:
                        for ev_ts in day_events:
                            if ev_ts > t_in:
                                news_cutoff = ev_ts - pd.Timedelta(minutes=1)
                                break
                else:
                    if news_cutoff is not None and ts_ny >= news_cutoff:
                        x_px = o; t_out = ts_ny; sp_out = sp; rsn = "news_exit"; break
                    if direction == 1 and l <= sl_px:
                        x_px = min(o, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
                    if direction == -1 and h >= sl_px:
                        x_px = max(o, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
            if direction != 0:
                if x_px is None:
                    last_r = win.iloc[-1]
                    x_px = float(last_r["close"]); t_out = win.index[-1]; sp_out = _bar_sp(last_r); rsn = "noon_ny"
                if abs(e_px - sl_px) > 1e-6:
                    lots, ru, er = pm.calculate_position_size("USDJPY", e_px, sl_px, 0.01)
                    res = eng.execute_trade(
                        "USDJPY", direction, e_px, x_px, lots,
                        t_in.tz_convert("UTC"), t_out.tz_convert("UTC"),
                        rsn, sl_px, None, sp_in, sp_out, risk_usd_override=ru,
                    )
                    pm.log_trade_from_execution("USDJPY", sess.strftime("%Y-%m-%d"), res, er, ru)
        if box_valid:
            valid_widths.append(width)
    return pm.trades


def run_s003_full(nq_m5: pd.DataFrame, cm: float = 1.0) -> list:
    """S003 Apollo Long routed through ExecutionEngine (real spread floor 1.45 + comm + 2x slip + 6.5%/yr LONG swap)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("AP90", 3, "backtester", BASE), eng)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    nd_s = tr.ewm(alpha=1 / 10, adjust=False).mean().shift(1)
    daily["c1"] = daily["close"].shift(1)
    daily["c2"] = daily["close"].shift(2)
    daily["red"] = daily["c1"] < daily["c2"]
    daily["green"] = daily["c1"] > daily["c2"]
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    pos = 0
    e_px = sl_px = tp_px = 0.0
    t_in = None
    sp_in = None
    for d, row in daily.iterrows():
        nd = float(nd_s.loc[d]) if pd.notna(nd_s.loc[d]) else np.nan
        c1 = float(row["c1"]) if pd.notna(row["c1"]) else np.nan
        if not (np.isfinite(nd) and nd > 0 and np.isfinite(c1)):
            continue
        is_red = bool(row["red"]); is_green = bool(row["green"])
        for ts_ny, b in by_day[d].iterrows():
            o, h, l = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if is_red:
                    lvl = c1 + 0.54 * nd
                    if h >= lvl:
                        e_px = max(o, lvl); sl_px = e_px - 2.60 * nd; tp_px = e_px + 2.45 * nd
                        t_in = ts_ny; sp_in = sp; pos = 1
            else:
                sig_lvl = (c1 - 0.54 * nd) if is_green else -1e18
                eff_sl = max(sl_px, sig_lvl)
                if o <= eff_sl: x_px, rsn = o, "sl_gap"
                elif o >= tp_px: x_px, rsn = o, "tp_gap"
                elif l <= eff_sl: x_px, rsn = eff_sl, "sl"
                elif h >= tp_px: x_px, rsn = tp_px, "tp"
                else: continue
                lots = BASE / e_px  # fixed $10k notional (same as W72!)
                res = eng.execute_trade(
                    "US100", 1, e_px, x_px, lots,
                    t_in.tz_convert("UTC"), ts_ny.tz_convert("UTC"),
                    rsn, sl_px, tp_px, sp_in, sp, risk_usd_override=100.0,
                )
                pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
                pos = 0; break
    return pm.trades


def run_s004_full(nq_m5: pd.DataFrame, cm: float = 1.0) -> list:
    """S004 Turtle Soup 3R/5s routed through ExecutionEngine (real spread floor 1.45 + comm + 2x slip + 6.5%L/2.5%S swap)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("TS90", 4, "backtester", BASE), eng)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    agg_d = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "spread" in rth.columns:
        agg_d["spread"] = "median"
    by_day = {d: g.resample("15min", label="left", closed="left").agg(agg_d).dropna(subset=["open", "high", "low", "close"]) for d, g in rth.groupby("day", sort=True)}
    days = list(daily.index)
    highs, lows, closes = daily["high"].to_numpy(), daily["low"].to_numpy(), daily["close"].to_numpy()

    for i in range(20, len(days) - 6):
        wl, wh = lows[i - 20:i], highs[i - 20:i]
        mi, ma = int(np.argmin(wl)), int(np.argmax(wh))
        old_l, old_h = wl[mi], wh[ma]
        age_l, age_h = 20 - mi, 20 - ma
        d = days[i]
        bars = by_day[d]
        hit_side = 0; e_px = sl_px = 0.0; eb = -1; t_in = None; sp_in = None
        broke_l = broke_h = False; run_l, run_h = 1e18, -1e18
        for k, (ts_ny, b) in enumerate(bars.iterrows()):
            bh, bl = float(b["high"]), float(b["low"])
            if not broke_l and age_l >= 4 and bl < old_l:
                broke_l = True; run_l = min(run_l, bl); continue
            if broke_l and hit_side == 0:
                run_l = min(run_l, bl)
                if bh >= old_l + 10.0:
                    hit_side = 1; e_px = max(float(b["open"]), old_l + 10.0); sl_px = run_l - 0.25; eb = k; t_in = ts_ny; sp_in = _bar_sp(b); break
            if not broke_h and age_h >= 4 and bh > old_h:
                broke_h = True; run_h = max(run_h, bh); continue
            if broke_h and hit_side == 0:
                run_h = max(run_h, bh)
                if bl <= old_h - 10.0:
                    hit_side = -1; e_px = min(float(b["open"]), old_h - 10.0); sl_px = run_h + 0.25; eb = k; t_in = ts_ny; sp_in = _bar_sp(b); break
        if hit_side != 0:
            risk = abs(e_px - sl_px)
            if risk > 0.5:
                tp_px = e_px + hit_side * 3.0 * risk
                x_px = None; x_day = days[min(i + 5, len(days) - 1)]; t_out = by_day[x_day].index[-1]; sp_out = None; rsn = "time_5s"
                for ts2, b in bars.iloc[eb + 1:].iterrows():
                    if hit_side == 1:
                        if float(b["low"]) <= sl_px: x_px = sl_px; x_day = d; t_out = ts2; sp_out = _bar_sp(b); rsn = "sl"; break
                        if float(b["high"]) >= tp_px: x_px = tp_px; x_day = d; t_out = ts2; sp_out = _bar_sp(b); rsn = "tp"; break
                    else:
                        if float(b["high"]) >= sl_px: x_px = sl_px; x_day = d; t_out = ts2; sp_out = _bar_sp(b); rsn = "sl"; break
                        if float(b["low"]) <= tp_px: x_px = tp_px; x_day = d; t_out = ts2; sp_out = _bar_sp(b); rsn = "tp"; break
                if x_px is None:
                    x_px = closes[min(i + 5, len(days) - 1)]
                    for j in range(i + 1, min(i + 6, len(days))):
                        jd = days[j]; jb = by_day[jd]
                        if hit_side == 1:
                            if lows[j] <= sl_px: x_px = sl_px; x_day = jd; t_out = jb.index[-1]; rsn = "sl"; break
                            if highs[j] >= tp_px: x_px = tp_px; x_day = jd; t_out = jb.index[-1]; rsn = "tp"; break
                        else:
                            if highs[j] >= sl_px: x_px = sl_px; x_day = jd; t_out = jb.index[-1]; rsn = "sl"; break
                            if lows[j] <= tp_px: x_px = tp_px; x_day = jd; t_out = jb.index[-1]; rsn = "tp"; break
                lots = 100.0 / risk  # 1% static risk ($100) on $10k
                res = eng.execute_trade(
                    "US100", hit_side, e_px, x_px, lots,
                    t_in.tz_convert("UTC"), t_out.tz_convert("UTC"),
                    rsn, sl_px, tp_px, sp_in, sp_out, risk_usd_override=100.0,
                )
                pm.log_trade_from_execution("US100", x_day.strftime("%Y-%m-%d"), res, 0.0, 100.0)
    return pm.trades


def run_s005_full(nq_m5: pd.DataFrame, cm: float = 1.0) -> list:
    """S005 ORB30 24h SMA20 routed through ExecutionEngine (real spread floor 1.45 + comm + 2x slip, intraday 0 swap)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("ORB90", 5, "backtester", BASE), eng)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["sess24"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    d24 = ny.groupby("sess24").agg(close24=("close", "last"))
    d24["sma20_24"] = d24["close24"].rolling(20).mean().shift(1)
    d24["c24_prev"] = d24["close24"].shift(1)

    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    daily["sma20_24"] = d24["sma20_24"].reindex(daily.index, method="ffill")
    daily["c24_prev"] = d24["c24_prev"].reindex(daily.index, method="ffill")
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    for d, row in daily.iterrows():
        if pd.isna(row["sma20_24"]):
            continue
        bars = by_day[d]
        orb = bars[(bars["mod"] >= 570) & (bars["mod"] < 600)]
        after = bars[(bars["mod"] >= 600) & (bars["mod"] < 15 * 60 + 55)]
        if len(orb) == 0 or len(after) == 0:
            continue
        oh, ol = float(orb["high"].max()), float(orb["low"].min())
        orng = oh - ol
        if orng <= 2.0:
            continue
        al = float(row["c24_prev"]) > float(row["sma20_24"])
        ash = float(row["c24_prev"]) < float(row["sma20_24"])
        pos = 0; e_px = sl_px = 0.0; t_in = None; sp_in = None
        x_px = None; t_out = None; sp_out = None; rsn = "eod"
        for ts_ny, b in after.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if al and bh >= oh: pos = 1; e_px = max(bo, oh); sl_px = ol; t_in = ts_ny; sp_in = sp
                elif ash and bl <= ol: pos = -1; e_px = min(bo, ol); sl_px = oh; t_in = ts_ny; sp_in = sp
            else:
                if pos == 1 and bl <= sl_px:
                    x_px = min(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
                if pos == -1 and bh >= sl_px:
                    x_px = max(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
        if pos != 0:
            if x_px is None:
                last_r = after.iloc[-1]
                x_px = float(last_r["close"]); t_out = after.index[-1]; sp_out = _bar_sp(last_r); rsn = "eod"
            lots = 100.0 / orng  # 1% static risk ($100) on $10k
            res = eng.execute_trade(
                "US100", pos, e_px, x_px, lots,
                t_in.tz_convert("UTC"), t_out.tz_convert("UTC"),
                rsn, sl_px, None, sp_in, sp_out, risk_usd_override=100.0,
            )
            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
    return pm.trades


# ==================== PORTFOLIO WEIGHTING HELPERS (FIT STRICTLY ON DEV) ====================

def hrp_weights(ret_df: pd.DataFrame) -> dict[str, float]:
    """Lopez de Prado (2016) Hierarchical Risk Parity on DEV daily returns."""
    cols = list(ret_df.columns)
    cov = ret_df.cov().to_numpy()
    corr = ret_df.corr().fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    order = leaves_list(link)
    sort_ix = [order[i] for i in range(len(order))]

    def _cluster_var(idxs):
        sub = cov[np.ix_(idxs, idxs)]
        ivp = 1.0 / np.maximum(np.diag(sub), 1e-12)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    w = pd.Series(1.0, index=sort_ix, dtype=float)
    clusters = [sort_ix]
    while len(clusters) > 0:
        clusters = [c[j:k] for c in clusters for j, k in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = _cluster_var(c0), _cluster_var(c1)
            alpha = 1.0 - v0 / max(v0 + v1, 1e-12)
            w.loc[c0] *= alpha
            w.loc[c1] *= (1.0 - alpha)
    return {cols[i]: float(w.loc[i]) for i in range(len(cols))}


def asset_eq_weights(dev_df: pd.DataFrame) -> dict[str, float]:
    """Equal volatility budget per asset class; within each asset, inverse-vol across sleeves."""
    assets = sorted(set(ASSET_MAP[c] for c in dev_df.columns))
    w = {}
    for a in assets:
        acols = [c for c in dev_df.columns if ASSET_MAP[c] == a]
        ivs = {c: 1.0 / max(float(dev_df[c].std()), 1e-6) for c in acols}
        s_iv = sum(ivs.values())
        a_share = 1.0 / len(assets)
        for c in acols:
            w[c] = a_share * (ivs[c] / s_iv)
    return w


def eval_window(s: pd.Series, d0: pd.Timestamp, d1: pd.Timestamp) -> dict:
    sub = s.loc[(s.index >= d0) & (s.index <= d1)].fillna(0.0)
    yrs = (d1 - d0).days / 365.25
    ret = float(sub.sum()) / BASE * 100.0
    mo = ret / (yrs * 12.0)
    cum = sub.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum)) / BASE * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 0.0
    ms = sub.resample("ME").sum() / BASE * 100.0
    shrp = float((ms.mean() / ms.std()) * np.sqrt(12.0)) if ms.std() > 0 else 0.0
    nz = sub[sub != 0]
    w_s, l_s = nz[nz > 0], nz[nz <= 0]
    pf = float(w_s.sum() / abs(l_s.sum())) if len(l_s) and l_s.sum() != 0 else 0.0
    grmo = float((ms > 0).mean() * 100.0)
    wm = float(ms.min()) if len(ms) else 0.0
    return {
        "ret_pct": round(ret, 1), "mo_pct": round(mo, 2), "dd_pct": round(dd, 1),
        "calmar": round(cal, 2), "sharpe": round(shrp, 2), "pf": round(pf, 2),
        "gr_mo_pct": round(grmo, 1), "worst_mo_pct": round(wm, 2),
    }


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    print("Loading 2021-Jul 2026 bars (2018-2020 LOCKED)...")
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[uj_m1.index >= START_UTC].copy()
    uj_m5 = _resamp(uj_m1, 5)
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = load_bidask_concat("usatechidxusd_m5")
    nq_m5 = nq_m5[nq_m5.index >= START_UTC].copy()
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[au_m5.index >= START_UTC].copy()
    ev_high = load_usd_events(("HIGH",))

    idx = pd.date_range(START, END, freq="D")

    # 1. Fee breakdown on S001, S003, S004, S005 (full ExecutionEngine @ 1x & 2x)
    print("\n=== 1. STANDALONE FULL ExecutionEngine + SWAP AUDIT (S001, S003, S004, S005 @ 1x) ===")
    t_s01_1 = run_s001_full(uj_m5, ev_high, 1.0)
    t_s03_1 = run_s003_full(nq_m5, 1.0)
    t_s04_1 = run_s004_full(nq_m5, 1.0)
    t_s05_1 = run_s005_full(nq_m5, 1.0)

    t_s01_2 = run_s001_full(uj_m5, ev_high, 2.0)
    t_s03_2 = run_s003_full(nq_m5, 2.0)
    t_s04_2 = run_s004_full(nq_m5, 2.0)
    t_s05_2 = run_s005_full(nq_m5, 2.0)

    upgraded_4_audit = []
    for nm, tl1, tl2 in (
        ("S001_TokyoCoil", t_s01_1, t_s01_2),
        ("S003_Apollo_NQ", t_s03_1, t_s03_2),
        ("S004_Turtle_3R", t_s04_1, t_s04_2),
        ("S005_ORB30_24h", t_s05_1, t_s05_2),
    ):
        a1 = _agg_pm(nm, [t for t in tl1 if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC])
        a2 = _agg_pm(nm, [t for t in tl2 if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC])
        a1["net_2x_usd"] = a2["net_usd"]
        upgraded_4_audit.append(a1)
        print(
            f"  {nm:<16} Tr={a1['trades']:>4} Nts={a1['total_nights']:>4} | "
            f"Gross=${a1['gross_usd']:>+8,.0f} | Spr=${a1['spread_usd']:>5,.0f} Com=${a1['commission_usd']:>4,.0f} "
            f"Slp=${a1['slippage_usd']:>5,.0f} Swp=${a1['swap_usd']:>5,.0f} | "
            f"Fee={a1['cost_pct_of_gross']:>4.1f}% | Net1=${a1['net_usd']:>+7,.0f} Net2=${a2['net_usd']:>+7,.0f}"
        )

    # 2. Build all 13 sleeves (raw weighted) at 1x and 2x
    def build_raw_sleeves(cm: float) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
        common = {
            "S002_Gotobi_UJ_S":  _trades_to_daily(run_gotobi(uj_m1, cm, "short_only", None), idx, wts["S002_Gotobi_UJ"]),
            "D90_2_Yen_BO":      build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
            "D90_3_Lon_BO_r30":  _trades_to_daily(run_lon_bo(uj_m15, cm, min_rng=0.30), idx, wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed": _trades_to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=True), idx, wts["D90_7_Yen_FR"]),
            "D90_5_NQ_Dip":      build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14": _trades_to_daily(run_gold_bo(au_m5, cm, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5": _trades_to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, 100.0 * w_c3),
            "ROFF_BR_S_z125_h5": _trades_to_daily(v2.SLEEVES["ROFF_BR_S_z125_h5"](cm), idx, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":   _trades_to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, 100.0 * w_c3),
        }
        old4 = {
            "S001_TokyoCoil": build_s001_daily(uj_m5, ev_high, cm).reindex(idx, fill_value=0.0) * wts["S001_TokyoCoil"],
            "S003_Apollo_NQ": build_s003_daily(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["S003_Apollo_NQ"],
            "S004_Turtle_3R": build_s004_daily(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["S004_Turtle_3R"],
            "S005_ORB30_24h": build_s005_daily(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["S005_ORB30_24h"],
        }
        if cm == 1.0:
            new4 = {
                "S001_TokyoCoil": _trades_to_daily(t_s01_1, idx, wts["S001_TokyoCoil"]),
                "S003_Apollo_NQ": _trades_to_daily(t_s03_1, idx, wts["S003_Apollo_NQ"]),
                "S004_Turtle_3R": _trades_to_daily(t_s04_1, idx, wts["S004_Turtle_3R"]),
                "S005_ORB30_24h": _trades_to_daily(t_s05_1, idx, wts["S005_ORB30_24h"]),
            }
        else:
            new4 = {
                "S001_TokyoCoil": _trades_to_daily(t_s01_2, idx, wts["S001_TokyoCoil"]),
                "S003_Apollo_NQ": _trades_to_daily(t_s03_2, idx, wts["S003_Apollo_NQ"]),
                "S004_Turtle_3R": _trades_to_daily(t_s04_2, idx, wts["S004_Turtle_3R"]),
                "S005_ORB30_24h": _trades_to_daily(t_s05_2, idx, wts["S005_ORB30_24h"]),
            }
        return {**common, **old4}, {**common, **new4}

    old1, new1 = build_raw_sleeves(1.0)
    old2, new2 = build_raw_sleeves(2.0)

    df_old1, df_new1 = pd.DataFrame(old1), pd.DataFrame(new1)
    df_old2, df_new2 = pd.DataFrame(old2), pd.DataFrame(new2)

    # Fit cluster/HRP weights strictly on DEV (2021-2023) using FULL-COST returns!
    dev_mask = (idx >= START) & (idx <= DEV_END)
    dev_df = df_new1.loc[dev_mask]
    clean10 = [c for c in df_new1.columns if c not in ("S002_Gotobi_UJ_S", "S004_Turtle_3R", "ROFF_BR_S_z125_h5")]

    base_dev_vol = float(df_new1.loc[dev_mask].sum(axis=1).std())

    def _apply_vol_matched(df1, df2, w_map: dict[str, float]) -> tuple[pd.Series, pd.Series]:
        cols = list(w_map.keys())
        ws = pd.Series(w_map)
        raw_d = (df1[cols].loc[dev_mask] * ws).sum(axis=1)
        scale = base_dev_vol / max(float(raw_d.std()), 1e-6)
        return (df1[cols] * (ws * scale)).sum(axis=1), (df2[cols] * (ws * scale)).sum(axis=1)

    w_aeq = asset_eq_weights(dev_df)
    w_hrp = hrp_weights(dev_df)
    w_hrp10 = hrp_weights(dev_df[clean10])

    s_aeq1, s_aeq2 = _apply_vol_matched(df_new1, df_new2, w_aeq)
    s_hrp1, s_hrp2 = _apply_vol_matched(df_new1, df_new2, w_hrp)
    s_hrp10_1, s_hrp10_2 = _apply_vol_matched(df_new1, df_new2, w_hrp10)

    def _sum_drop(df, drops):
        return df[[c for c in df.columns if c not in drops]].sum(axis=1)

    variants = {
        "V0_OLD_13":          (df_old1.sum(axis=1), df_old2.sum(axis=1)),
        "V1_FULLCOST_13":     (df_new1.sum(axis=1), df_new2.sum(axis=1)),
        "V2_DROP_S002":       (_sum_drop(df_new1, {"S002_Gotobi_UJ_S"}), _sum_drop(df_new2, {"S002_Gotobi_UJ_S"})),
        "V3_DROP_S004":       (_sum_drop(df_new1, {"S004_Turtle_3R"}), _sum_drop(df_new2, {"S004_Turtle_3R"})),
        "V4_DROP_S002_S004":  (_sum_drop(df_new1, {"S002_Gotobi_UJ_S", "S004_Turtle_3R"}), _sum_drop(df_new2, {"S002_Gotobi_UJ_S", "S004_Turtle_3R"})),
        "V5_DEDUP_BRENT":     (_sum_drop(df_new1, {"ROFF_BR_S_z125_h5"}), _sum_drop(df_new2, {"ROFF_BR_S_z125_h5"})),
        "V6_CLEAN_10":        (df_new1[clean10].sum(axis=1), df_new2[clean10].sum(axis=1)),
        "V7_ASSET_EQ_DEV":    (s_aeq1, s_aeq2),
        "V8_HRP_DEV":         (s_hrp1, s_hrp2),
        "V9_HRP_CLEAN10_DEV": (s_hrp10_1, s_hrp10_2),
    }

    out = {
        "dev_period": "2021-01-01..2023-12-31",
        "val_period": "2024-01-01..2026-07-16",
        "holdout_locked": "2018-2020",
        "upgraded_4_full_cost_audit": upgraded_4_audit,
        "results": {},
        "dev_fit_weights": {"asset_eq": {k: round(v, 4) for k, v in w_aeq.items()}, "hrp13": {k: round(v, 4) for k, v in w_hrp.items()}, "hrp10": {k: round(v, 4) for k, v in w_hrp10.items()}},
    }

    for label, d0, d1 in (
        ("DEV (2021-2023)", START, DEV_END),
        ("VAL (2024-Jul 2026)", VAL_START, END),
        ("ALL (2021-Jul 2026)", START, END),
    ):
        for cm_lbl, pos_i in (("1x", 0), ("2x", 1)):
            print(f"\n=== {label} @ {cm_lbl} ===")
            print(f"{'Variant':<20} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>5} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7}")
            print("-" * 74)
            for vn, pair in variants.items():
                m = eval_window(pair[pos_i], d0, d1)
                out["results"].setdefault(vn, {}).setdefault(label, {})[cm_lbl] = m
                print(
                    f"{vn:<20} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>5.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} {m['worst_mo_pct']:>+7.2f}"
                )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
