"""Exact-detail strategy test suite (S001 Tokyo Coil, S002 Gotobi Fix, S003 Apollo,
S004 Turtle Soup family, S005 30-min ORB + SMA20).

ALL runs enforce:
- Starting balance: $100.00 USD (fixed base sizing, 1% max risk = $1.00/trade)
- Permanent 2023-2026 vault lock via engine.data_feeder.data_loader
- Full positive ExecutionEngine costs (spread + dual commission + 2x slippage + swap)
- 2x cost stress test + swap-free diagnostic comparison
- Top-3-trade removal check + Deflated Sharpe Ratio (DSR) + Prop-firm $100 DD sim
- Immutable SQLite/JSON/CSV/TXT logging via ResearchLogger
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.logger import ResearchLogger
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars, load_daily_session, assert_vault_locked
from engine.validation.statistical_rigor import (
    deflated_sharpe_ratio,
    neutral_invalidator_report,
    prop_firm_challenge_sim,
    random_entry_coin_flip,
    top_n_removal_check,
)

REPO = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
REPORTS = REPO / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
STARTING_EQ = 100.0

# Japanese bank holidays 2010-2022 (official holiday law + Banking Act Dec 31 - Jan 3)
# Strict pre-2023 table so zero >=2023 dates appear in strategy code.
JP_HOLIDAYS_PRE2023 = {
    # 2010
    20100101,20100102,20100103,20100111,20100211,20100322,20100429,20100503,20100504,20100505,
    20100719,20100920,20100923,20101011,20101103,20101123,20101223,20101231,
    # 2011
    20110101,20110102,20110103,20110110,20110211,20110321,20110429,20110503,20110504,20110505,
    20110718,20110919,20110923,20111010,20111103,20111123,20111223,20111231,
    # 2012
    20120101,20120102,20120103,20120109,20120211,20120320,20120429,20120430,20120503,20120504,
    20120505,20120716,20120917,20120922,20121008,20121103,20121123,20121223,20121224,20121231,
    # 2013
    20130101,20130102,20130103,20130114,20130211,20130320,20130429,20130503,20130504,20130505,
    20130506,20130715,20130916,20130923,20131014,20131103,20131104,20131123,20131223,20131231,
    # 2014
    20140101,20140102,20140103,20140113,20140211,20140321,20140429,20140503,20140504,20140505,
    20140506,20140721,20140915,20140923,20141013,20141103,20141123,20141124,20141223,20141231,
    # 2015
    20150101,20150102,20150103,20150112,20150211,20150321,20150429,20150503,20150504,20150505,
    20150506,20150720,20150921,20150922,20150923,20151012,20151103,20151123,20151223,20151231,
    # 2016
    20160101,20160102,20160103,20160111,20160211,20160320,20160321,20160429,20160503,20160504,
    20160505,20160718,20160811,20160919,20160922,20161010,20161103,20161123,20161223,20161231,
    # 2017
    20170101,20170102,20170103,20170109,20170211,20170320,20170429,20170503,20170504,20170505,
    20170717,20170811,20170918,20170923,20171009,20171103,20171123,20171223,20171231,
    # 2018
    20180101,20180102,20180103,20180108,20180211,20180212,20180321,20180429,20180430,20180503,
    20180504,20180505,20180716,20180811,20180917,20180923,20180924,20181008,20181103,20181123,
    20181223,20181224,20181231,
    # 2019 (abdication/enthronement special holidays included!)
    20190101,20190102,20190103,20190114,20190211,20190321,20190429,20190430,20190501,20190502,
    20190503,20190504,20190505,20190506,20190715,20190811,20190812,20190916,20190923,20191014,
    20191022,20191103,20191104,20191123,20191231,
    # 2020 (Olympics shifted holidays)
    20200101,20200102,20200103,20200113,20200211,20200223,20200224,20200320,20200429,20200503,
    20200504,20200505,20200506,20200723,20200724,20200810,20200921,20200922,20201103,20201123,
    20201231,
    # 2021 (Olympics shifted holidays)
    20210101,20210102,20210103,20210111,20210211,20210223,20210320,20210429,20210503,20210504,
    20210505,20210722,20210723,20210808,20210809,20210920,20210923,20211103,20211123,20211231,
    # 2022
    20220101,20220102,20220103,20220110,20220211,20220223,20220321,20220429,20220503,20220504,
    20220505,20220718,20220811,20220919,20220923,20221010,20221103,20221123,20221231,
}


def jp_is_bank_day(d: dt.date) -> bool:
    if d.weekday() >= 5:
        return False
    ymd = d.year * 10000 + d.month * 100 + d.day
    return ymd not in JP_HOLIDAYS_PRE2023


def gotobi_dates_for_range(start_year: int, end_year: int) -> set[dt.date]:
    import calendar
    out: set[dt.date] = set()
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            for dom in (5, 10, 15, 20, 25, last):
                d = dt.date(y, m, dom)
                while not jp_is_bank_day(d):
                    d -= dt.timedelta(days=1)
                if start_year <= d.year <= end_year:
                    out.add(d)
    return out


def _verdict(summary) -> str:
    if summary.total_trades == 0:
        return "NO_TRADES"
    if summary.average_monthly_return_pct > 3.0 and summary.max_drawdown_pct <= 30.0:
        return "FULL_PASS"
    if summary.average_monthly_return_pct > 1.5 and summary.max_drawdown_pct <= 50.0:
        return "PARTIAL_PASS"
    if summary.total_net_pnl_usd > 0 and summary.profit_factor >= 1.15:
        return "POSITIVE_MODEST"
    if summary.total_net_pnl_usd > 0:
        return "POSITIVE_THIN"
    return "FAIL"


def _pack_eval(
    logger: ResearchLogger,
    summary,
    trades,
    split: str,
    stress_2x_pf: Optional[float] = None,
    no_swap_net: Optional[float] = None,
    rand_info: Optional[dict] = None,
    coarser_tf_warning: bool = False,
    extra_meta: Optional[dict] = None,
) -> dict:
    trials = logger.record_trial(summary.strategy_name, split)
    top3 = top_n_removal_check(trades, 3)
    rs = np.array([t.r_multiple for t in trades], dtype=float)
    dsr = deflated_sharpe_ratio(rs, n_trials=trials, ann_factor=max(12.0, summary.trades_per_year))
    prop_fix = prop_firm_challenge_sim(rs, account_size=STARTING_EQ, target_pct=10.0, max_loss_pct=10.0, risk_pct_per_r=1.0, trailing=False)
    prop_trl = prop_firm_challenge_sim(rs, account_size=STARTING_EQ, target_pct=10.0, max_loss_pct=10.0, risk_pct_per_r=1.0, trailing=True)
    rand_p = rand_info.get("same_year_p") if rand_info else None
    inv = neutral_invalidator_report(summary.strategy_name, summary.to_dict(), top3, dsr, stress_2x_pf, rand_p, coarser_tf_warning)
    verdict = _verdict(summary)
    extra = {
        "top3": top3,
        "dsr": dsr,
        "stress_2x_pf": stress_2x_pf,
        "no_swap_net_usd": no_swap_net,
        "prop_fixed_10pct": prop_fix,
        "prop_trailing_10pct": prop_trl,
        "random_null": rand_info,
        "invalidator": inv,
        "no_top3_r": top3["no_top_n_r"],
        "random_p": rand_p if rand_p is not None else -1.0,
    }
    if extra_meta:
        extra.update(extra_meta)
    log_meta = logger.log_run(summary, trades, split, verdict, extra=extra, write_trade_csv=True)
    return {
        "strategy_number": summary.strategy_number,
        "strategy_name": summary.strategy_name,
        "split": split,
        "verdict": verdict,
        "summary": summary.to_dict(),
        "extra": extra,
        "log": log_meta,
    }


# =====================================================================
# S001: TOKYO COIL (C1) + C3 Reference (USDJPY M5, real M1->M5 bid/ask)
# =====================================================================
def run_s001_tokyo_coil(split: str, logger: ResearchLogger, cost_mult: float = 1.0, include_swap: bool = True, sleeve: str = "C1"):
    df, meta = load_bars("USDJPY", tf_minutes=5, split="pre2023")
    df = assert_vault_locked(df, "s001")
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    # Session date D: 17:00 NY on D .. 16:55 NY on D+1
    sess_dates = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    ny["session"] = sess_dates
    ny["mod"] = ny.index.hour * 60 + ny.index.minute

    # Daily bars for C3 ATR(14) & PDH/PDL
    d1 = ny.groupby("session").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr14"] = tr.rolling(14).mean().shift(1)
    d1["pdh"] = d1["high"].shift(1)
    d1["pdl"] = d1["low"].shift(1)

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=include_swap)
    pm = PositionManager(
        PositionManagerConfig(
            strategy_name=f"S001_TokyoCoil_{sleeve}",
            strategy_number=1 if sleeve == "C1" else 101,
            mode="backtester",
            starting_equity=STARTING_EQ,
            use_equity_brake=True,
            brake_n=20,
            brake_floor_r=-4.0,
        ),
        eng,
    )

    valid_widths: list[float] = []
    sessions = sorted(ny["session"].unique())
    by_sess = {s: g for s, g in ny.groupby("session", sort=True)}

    start_cut = pd.Timestamp("2020-01-01") if split == "validation" else pd.Timestamp("2010-01-01")
    end_cut = pd.Timestamp("2019-12-31") if split == "dev" else pd.Timestamp("2022-12-31")

    for sess in sessions:
        g = by_sess[sess]
        wd = sess.weekday()  # Mon=0 .. Sun=6; Sun=6 or Mon..Thu=0..3
        is_box_wd = wd == 6 or (0 <= wd <= 3)
        box = g[(g["mod"] >= 20 * 60) & (g["mod"] <= 22 * 60 + 55)]
        cnt = len(box)
        box_hi = float(box["high"].max()) if cnt else np.nan
        box_lo = float(box["low"].min()) if cnt else np.nan
        width = box_hi - box_lo if cnt else 0.0
        box_valid = is_box_wd and cnt >= 30 and width >= 0.02

        # Compute relative width strictly from PREVIOUS 20 valid boxes (NO lookahead!)
        rel_w = -1.0
        if len(valid_widths) >= 10:
            med = float(np.median(valid_widths[-20:]))
            if med > 0:
                rel_w = width / med

        if box_valid and start_cut <= sess <= end_cut:
            trade_day = sess.strftime("%Y-%m-%d")
            if sleeve == "C1" and 0 < rel_w < 1.0:
                win = g[(g["mod"] >= 23 * 60) | (g["mod"] < 12 * 60)]
                entry_win = win[(win["mod"] >= 23 * 60) | (win["mod"] < 3 * 60)]
                direction = 0
                entry_ts = None
                entry_px = 0.0
                stop_px = 0.0
                entry_sp = None
                entry_pos_in_win = -1
                for pos_k, (ts_ny, row) in enumerate(win.iterrows()):
                    mod_k = int(row["mod"])
                    if direction == 0:
                        if not (mod_k >= 23 * 60 or mod_k < 3 * 60):
                            break
                        hit_up = row["high"] >= box_hi + 0.001
                        hit_dn = row["low"] <= box_lo - 0.001
                        if hit_up and hit_dn:
                            break  # conservative skip matching PDF Python spec
                        if hit_up:
                            direction = 1
                            entry_px = max(float(row["open"]), box_hi + 0.001)
                            stop_px = box_lo
                        elif hit_dn:
                            direction = -1
                            entry_px = min(float(row["open"]), box_lo - 0.001)
                            stop_px = box_hi
                        if direction != 0:
                            entry_ts = ts_ny.tz_convert("UTC")
                            entry_sp = float(row["spread"]) if "spread" in row else None
                            entry_pos_in_win = pos_k
                            # Check stop on entry bar conservatively (matching PDF note)
                            hit_sl = eng.resolve_bar_exit(direction, float(row["open"]), float(row["high"]), float(row["low"]), stop_px, None)
                            if hit_sl is not None and pos_k > 0:
                                exit_px, reason = hit_sl
                                exit_ts = entry_ts
                                exit_sp = entry_sp
                                lots, risk_usd, eff_r = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                                if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                                    res = eng.execute_trade("USDJPY", direction, entry_px, exit_px, lots, entry_ts, exit_ts, reason, stop_px, None, entry_sp, exit_sp, risk_usd_override=risk_usd)
                                    pm.log_trade_from_execution("USDJPY", trade_day, res, eff_r, risk_usd)
                                direction = 99
                                break
                    else:
                        hit = eng.resolve_bar_exit(direction, float(row["open"]), float(row["high"]), float(row["low"]), stop_px, None)
                        if hit is not None:
                            exit_px, reason = hit
                            exit_ts = ts_ny.tz_convert("UTC")
                            exit_sp = float(row["spread"]) if "spread" in row else None
                            lots, risk_usd, eff_r = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                            if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                                res = eng.execute_trade("USDJPY", direction, entry_px, exit_px, lots, entry_ts, exit_ts, reason, stop_px, None, entry_sp, exit_sp, risk_usd_override=risk_usd)
                                pm.log_trade_from_execution("USDJPY", trade_day, res, eff_r, risk_usd)
                            direction = 99
                            break

                if direction in (1, -1):
                    # Time exit at 12:00 NY (last bar before noon / first bar >= 12:00)
                    noon_bars = g[(g["mod"] >= 12 * 60) & (g["mod"] < 17 * 60)]
                    if len(noon_bars):
                        x_ts = noon_bars.index[0].tz_convert("UTC")
                        x_px = float(noon_bars["open"].iloc[0])
                        x_sp = float(noon_bars["spread"].iloc[0]) if "spread" in noon_bars.columns else None
                    else:
                        x_ts = win.index[-1].tz_convert("UTC")
                        x_px = float(win["close"].iloc[-1])
                        x_sp = float(win["spread"].iloc[-1]) if "spread" in win.columns else None
                    lots, risk_usd, eff_r = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                    if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                        res = eng.execute_trade("USDJPY", direction, entry_px, x_px, lots, entry_ts, x_ts, "time_noon", stop_px, None, entry_sp, x_sp, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution("USDJPY", trade_day, res, eff_r, risk_usd)

            elif sleeve == "C3" and sess in d1.index:
                pdh = float(d1.loc[sess, "pdh"]) if pd.notna(d1.loc[sess, "pdh"]) else np.nan
                pdl = float(d1.loc[sess, "pdl"]) if pd.notna(d1.loc[sess, "pdl"]) else np.nan
                atr = float(d1.loc[sess, "atr14"]) if pd.notna(d1.loc[sess, "atr14"]) else np.nan
                if np.isfinite(atr) and atr > 0 and np.isfinite(pdh) and np.isfinite(pdl):
                    c_last = float(box["close"].iloc[-1])
                    up = box_hi > pdh and c_last < pdh
                    dn = box_lo < pdl and c_last > pdl
                    if up != dn:
                        depth = (box_hi - pdh if up else pdl - box_lo) / atr
                        if 0.05 <= depth < 0.15:
                            d_dir = -1 if up else 1
                            after = g[(g["mod"] >= 23 * 60) | (g["mod"] < 12 * 60)]
                            if len(after):
                                entry_ts = after.index[0].tz_convert("UTC")
                                entry_px = float(after["open"].iloc[0])
                                stop_px = box_hi + 0.010 if d_dir == -1 else box_lo
                                if (d_dir == 1 and stop_px < entry_px - 0.01) or (d_dir == -1 and stop_px > entry_px + 0.01):
                                    entry_sp = float(after["spread"].iloc[0]) if "spread" in after.columns else None
                                    x_px, x_ts, x_sp, reason = float(after["close"].iloc[-1]), after.index[-1].tz_convert("UTC"), None, "time_noon"
                                    for ts_ny, row in after.iterrows():
                                        hit = eng.resolve_bar_exit(d_dir, float(row["open"]), float(row["high"]), float(row["low"]), stop_px, None)
                                        if hit is not None:
                                            x_px, reason = hit
                                            x_ts = ts_ny.tz_convert("UTC")
                                            x_sp = float(row["spread"]) if "spread" in row else None
                                            break
                                    else:
                                        nb = g[(g["mod"] >= 12 * 60) & (g["mod"] < 17 * 60)]
                                        if len(nb):
                                            x_px = float(nb["open"].iloc[0])
                                            x_ts = nb.index[0].tz_convert("UTC")
                                    lots, risk_usd, eff_r = pm.calculate_position_size("USDJPY", entry_px, stop_px, 0.01)
                                    if lots > 0 and pm.request_signal_slot("USDJPY", trade_day):
                                        res = eng.execute_trade("USDJPY", d_dir, entry_px, x_px, lots, entry_ts, x_ts, reason, stop_px, None, entry_sp, x_sp, risk_usd_override=risk_usd)
                                        pm.log_trade_from_execution("USDJPY", trade_day, res, eff_r, risk_usd)

        # Append AFTER today's decision (zero lookahead!)
        if box_valid:
            valid_widths.append(width)

    return pm.finalize(), pm.trades, meta


# =====================================================================
# S002: GOTOBI FIX (USDJPY M1 real bid/ask, EURJPY M5 bid/ask, GBPJPY M15)
# =====================================================================
def run_s002_gotobi(split: str, logger: ResearchLogger, cost_mult: float = 1.0, ordinary_days: bool = False, fix_minute: int = 9 * 60 + 55, symbol_list=None):
    if symbol_list is None:
        symbol_list = [("USDJPY", 1), ("EURJPY", 5), ("GBPJPY", 15)]
    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=True)
    tag = "ORDINARY" if ordinary_days else f"FIX{fix_minute // 60:02d}{fix_minute % 60:02d}"
    pm = PositionManager(
        PositionManagerConfig(
            strategy_name=f"S002_Gotobi_{tag}",
            strategy_number=2 if not ordinary_days else 201,
            mode="backtester",
            starting_equity=STARTING_EQ,
            max_trades_per_day_per_pair=2,  # Leg 1 long + Leg 2 short on same day!
        ),
        eng,
    )
    fixed_lot = 0.001  # $100 account scaled 1,000x from PDF's 1.0 lot on $100,000!
    pair_stats = {}
    metas = {}

    for sym, req_tf in symbol_list:
        df, meta = load_bars(sym, tf_minutes=req_tf, split=split)
        metas[sym] = meta
        if len(df) == 0:
            pair_stats[sym] = {"trades": 0, "avg_pips_day": 0.0}
            continue
        tk = df.copy()
        tk.index = tk.index.tz_convert("Asia/Tokyo")
        tk["jdate"] = tk.index.date
        tk["mod"] = tk.index.hour * 60 + tk.index.minute
        gdays = gotobi_dates_for_range(int(tk.index.year.min()), int(tk.index.year.max()))
        pair_pips = []
        long_pips = []
        short_pips = []
        day_count = 0

        for jdate, g in tk.groupby("jdate", sort=True):
            is_g = jdate in gdays
            if ordinary_days:
                if is_g or not jp_is_bank_day(jdate):
                    continue
            else:
                if not is_g:
                    continue
            if len(g) < 10:
                continue

            # Leg 1: 03:00 JST -> fix_minute JST
            l_in = g[(g["mod"] >= 180) & (g["mod"] < fix_minute)]
            l_out = g[g["mod"] >= fix_minute]
            s_out = g[g["mod"] >= fix_minute + 35]
            if len(l_in) == 0 or len(l_out) == 0 or len(s_out) == 0:
                continue

            day_count += 1
            d_str = jdate.isoformat()
            # Leg 1 Long
            t1_in = l_in.index[0].tz_convert("UTC")
            p1_in = float(l_in["open"].iloc[0])
            sp1_in = float(l_in["spread"].iloc[0]) if "spread" in l_in.columns else None
            t1_out = l_out.index[0].tz_convert("UTC")
            p1_out = float(l_out["open"].iloc[0])
            sp1_out = float(l_out["spread"].iloc[0]) if "spread" in l_out.columns else None

            res1 = eng.execute_trade(sym, 1, p1_in, p1_out, fixed_lot, t1_in, t1_out, "gotobi_fix_exit", observed_entry_spread=sp1_in, observed_exit_spread=sp1_out, risk_usd_override=1.0)
            pm.log_trade_from_execution(sym, d_str, res1, 0.0, 1.0)
            long_pips.append(res1.pips)

            # Leg 2 Short (35 min)
            t2_in = t1_out
            p2_in = p1_out
            sp2_in = sp1_out
            t2_out = s_out.index[0].tz_convert("UTC")
            p2_out = float(s_out["open"].iloc[0])
            sp2_out = float(s_out["spread"].iloc[0]) if "spread" in s_out.columns else None
            res2 = eng.execute_trade(sym, -1, p2_in, p2_out, fixed_lot, t2_in, t2_out, "gotobi_flat_1030", observed_entry_spread=sp2_in, observed_exit_spread=sp2_out, risk_usd_override=1.0)
            pm.log_trade_from_execution(sym, d_str, res2, 0.0, 1.0)
            short_pips.append(res2.pips)
            pair_pips.append(res1.pips + res2.pips)

        pair_stats[sym] = {
            "days": day_count,
            "avg_pips_day": round(float(np.mean(pair_pips)), 3) if pair_pips else 0.0,
            "long_avg_pips": round(float(np.mean(long_pips)), 3) if long_pips else 0.0,
            "short_avg_pips": round(float(np.mean(short_pips)), 3) if short_pips else 0.0,
            "tf_min": meta["effective_tf_min"],
            "range": f"{meta['start_utc']}..{meta['end_utc']}",
        }

    return pm.finalize(), pm.trades, {"pair_stats": pair_stats, "metas": metas}


# =====================================================================
# S003: APOLLO BUY-ONLY (+ Sell diagnostic & 0.30..0.75 ensemble)
# =====================================================================
def run_s003_apollo(
    split: str,
    cost_mult: float = 1.0,
    include_swap: bool = True,
    price_norm: bool = False,
    k_entry: float = 0.54,
    side: int = 1,
    flip_color: bool = False,
    name_suffix: str = "Long",
):
    df, meta = load_bars("US100", tf_minutes=5, split="pre2023")
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), nbars=("close", "count"))
    daily = daily[daily["nbars"] >= 60].copy()  # ~300 min+ valid RTH sessions
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    daily["nd"] = tr.rolling(10).mean().shift(1)
    daily["c1"] = daily["close"].shift(1)
    daily["c2"] = daily["close"].shift(2)
    daily["red"] = daily["c1"] < daily["c2"]
    daily["green"] = daily["c1"] > daily["c2"]
    if flip_color:
        daily["red"], daily["green"] = daily["green"].copy(), daily["red"].copy()

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=include_swap, price_normalized_spread=price_norm)
    pm = PositionManager(
        PositionManagerConfig(strategy_name=f"S003_Apollo_{name_suffix}", strategy_number=3, mode="backtester", starting_equity=STARTING_EQ),
        eng,
    )

    start_cut = pd.Timestamp("2020-01-01") if split == "validation" else pd.Timestamp("2010-01-01")
    end_cut = pd.Timestamp("2019-12-31") if split == "dev" else pd.Timestamp("2022-12-31")

    by_day = {d: g for d, g in rth.groupby("day", sort=True)}
    pos = 0
    entry_px = stop_px = tp_px = 0.0
    entry_ts = None
    entry_sp = None
    entry_day_str = ""
    nd_at_entry = 0.0
    lots = risk_usd = eff_r = 0.0

    for d, row in daily.iterrows():
        if d < start_cut or d > end_cut:
            continue
        nd = float(row["nd"]) if pd.notna(row["nd"]) else np.nan
        c1 = float(row["c1"]) if pd.notna(row["c1"]) else np.nan
        if not (np.isfinite(nd) and nd > 0 and np.isfinite(c1)):
            continue
        bars = by_day[d]
        is_red = bool(row["red"])
        is_green = bool(row["green"])

        # Track intrabar minute-by-5m bar by bar
        for ts_ny, b in bars.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            bsp = float(b["spread"]) if "spread" in b else None
            if pos == 0:
                if side == 1 and is_red:
                    lvl = c1 + k_entry * nd
                    if bh >= lvl:
                        entry_px = max(bo, lvl)
                        stop_px = entry_px - 2.60 * nd
                        tp_px = entry_px + 2.45 * nd
                        pos = 1
                        entry_ts = ts_ny.tz_convert("UTC")
                        entry_sp = bsp
                        entry_day_str = d.strftime("%Y-%m-%d")
                        nd_at_entry = nd
                        lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry_px, stop_px, 0.01)
                elif side == -1 and is_green:
                    lvl = c1 - k_entry * nd
                    if bl <= lvl:
                        entry_px = min(bo, lvl)
                        stop_px = entry_px + 2.60 * nd
                        tp_px = entry_px - 2.45 * nd
                        pos = -1
                        entry_ts = ts_ny.tz_convert("UTC")
                        entry_sp = bsp
                        entry_day_str = d.strftime("%Y-%m-%d")
                        nd_at_entry = nd
                        lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry_px, stop_px, 0.01)
            else:
                # Active exit check: target, stop, or opposite color signal stop
                dyn_stop = stop_px
                dyn_reason_tag = "stop"
                if pos == 1 and is_green:
                    sig_lvl = c1 - k_entry * nd
                    if sig_lvl > dyn_stop:
                        dyn_stop = sig_lvl
                        dyn_reason_tag = "sell_signal"
                elif pos == -1 and is_red:
                    sig_lvl = c1 + k_entry * nd
                    if sig_lvl < dyn_stop:
                        dyn_stop = sig_lvl
                        dyn_reason_tag = "buy_signal"
                hit = eng.resolve_bar_exit(pos, bo, bh, bl, dyn_stop, tp_px)
                if hit is not None:
                    x_px, rsn = hit
                    if "stop" in rsn and dyn_reason_tag != "stop":
                        rsn = dyn_reason_tag
                    x_ts = ts_ny.tz_convert("UTC")
                    if lots > 0:
                        res = eng.execute_trade("US100", pos, entry_px, x_px, lots, entry_ts, x_ts, rsn, stop_px, tp_px, entry_sp, bsp, risk_usd_override=risk_usd)
                        pm.log_trade_from_execution("US100", entry_day_str, res, eff_r, risk_usd)
                    pos = 0
                    break  # max 1 trade/day exit-only check on same bar

    return pm.finalize(), pm.trades, meta


# =====================================================================
# S004: TURTLE SOUP FAMILY (Literal fixed vs ATR, Plus One, D1 Desc, P2.08)
# =====================================================================
def run_s004_turtle_soup(
    variant: str,
    split: str,
    cost_mult: float = 1.0,
    include_swap: bool = True,
    price_norm: bool = True,
):
    df, meta = load_bars("US100", tf_minutes=5, split="pre2023")
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), nbars=("close", "count"))
    daily = daily[daily["nbars"] >= 60].copy()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    daily["atr14"] = tr.rolling(14).mean().shift(1)
    daily["atr20"] = tr.rolling(20).mean().shift(1)
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=include_swap, price_normalized_spread=price_norm)
    pm = PositionManager(
        PositionManagerConfig(strategy_name=f"S004_TurtleSoup_{variant}", strategy_number=4, mode="backtester", starting_equity=STARTING_EQ),
        eng,
    )

    start_cut = pd.Timestamp("2020-01-01") if split == "validation" else pd.Timestamp("2010-01-01")
    end_cut = pd.Timestamp("2019-12-31") if split == "dev" else pd.Timestamp("2022-12-31")

    days = list(daily.index)
    highs = daily["high"].to_numpy()
    lows = daily["low"].to_numpy()
    opens = daily["open"].to_numpy()
    closes = daily["close"].to_numpy()
    atr14 = daily["atr14"].to_numpy()
    atr20 = daily["atr20"].to_numpy()

    rand_outcomes = []
    rand_mask = []
    rand_years = []

    if variant in ("D1_Descendant", "P208_Runner"):
        # Compute every-day outcome for Turtle Soup Ch. 15.2 random-entry coin-flip control!
        hold = 10
        for s in range(20, len(days) - 22):
            d = days[s]
            if d < start_cut or d > end_cut:
                continue
            a = atr14[s]
            if not np.isfinite(a) or a <= 0:
                continue
            prior10_low = float(np.min(lows[s - 10:s]))
            is_sig = (prior10_low - lows[s]) / a >= 0.05

            j = s + 1
            entry_px = float(opens[j])
            risk_dist = max(closes[s] - lows[s] + 0.5 * a, entry_px * 0.002)
            sl_px = entry_px - risk_dist
            # Outcome for leg 1 (10 sessions)
            x_i = j + hold
            x_px = float(closes[x_i])
            reason = "time_10d"
            for k in range(j, j + hold + 1):
                if lows[k] <= sl_px:
                    x_px = min(float(opens[k]), sl_px) if opens[k] <= sl_px else sl_px
                    x_i = k
                    reason = "stop"
                    break
            # Compute random-control R (net of simple spread/swap approx via eng)
            lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry_px, sl_px, 0.01)
            t_in = by_day[days[j]].index[0].tz_convert("UTC")
            t_out = by_day[days[x_i]].index[-1].tz_convert("UTC")
            if variant == "P208_Runner":
                # Half closes at day 10, half runs up to day 20 with SL moved to entry!
                r1 = eng.execute_trade("US100", 1, entry_px, x_px, lots * 0.5, t_in, t_out, reason, sl_px, None, risk_usd_override=risk_usd * 0.5)
                if reason == "stop":
                    tot_r = r1.r_multiple
                else:
                    x2_i = j + 20
                    x2_px = float(closes[x2_i])
                    rsn2 = "time_20d"
                    for k in range(j + hold + 1, j + 21):
                        if lows[k] <= entry_px:
                            x2_px = min(float(opens[k]), entry_px) if opens[k] <= entry_px else entry_px
                            x2_i = k
                            rsn2 = "runner_be"
                            break
                    t2_out = by_day[days[x2_i]].index[-1].tz_convert("UTC")
                    r2 = eng.execute_trade("US100", 1, entry_px, x2_px, lots * 0.5, t_in, t2_out, rsn2, sl_px, None, risk_usd_override=risk_usd * 0.5)
                    tot_r = 0.5 * r1.r_multiple + 0.5 * r2.r_multiple
            else:
                r1 = eng.execute_trade("US100", 1, entry_px, x_px, lots, t_in, t_out, reason, sl_px, None, risk_usd_override=risk_usd)
                tot_r = r1.r_multiple

            rand_outcomes.append(tot_r)
            rand_mask.append(bool(is_sig))
            rand_years.append(d.year)

            if is_sig and lots > 0 and pm.request_signal_slot("US100", days[j].strftime("%Y-%m-%d")):
                if variant == "P208_Runner":
                    pm.log_trade_from_execution("US100", days[j].strftime("%Y-%m-%d"), r1, eff_r * 0.5, risk_usd * 0.5)
                    if reason != "stop":
                        pm.log_trade_from_execution("US100", days[j].strftime("%Y-%m-%d") + "R", r2, eff_r * 0.5, risk_usd * 0.5)
                else:
                    pm.log_trade_from_execution("US100", days[j].strftime("%Y-%m-%d"), r1, eff_r, risk_usd)

        rand_info = random_entry_coin_flip(np.array(rand_outcomes), np.array(rand_mask), np.array(rand_years), n_trials=2000)
        return pm.finalize(), pm.trades, {"meta": meta, "random_null": rand_info}

    elif variant == "PlusOne_D1":
        for s in range(25, len(days) - 6):
            d = days[s]
            if d < start_cut or d > end_cut:
                continue
            prev_l = lows[s - 20:s]
            old_lo = float(prev_l.min())
            last_idx = int(np.where(prev_l == old_lo)[0][-1])
            age = 20 - last_idx
            if age < 3 or lows[s] >= old_lo or closes[s] > old_lo:
                continue
            j = s + 1
            if highs[j] < old_lo:
                continue
            entry_px = max(float(opens[j]), old_lo)
            sl_px = min(float(lows[s]), float(lows[j])) - 0.02 * float(atr14[s]) if np.isfinite(atr14[s]) else min(float(lows[s]), float(lows[j])) - 1.0
            if entry_px <= sl_px:
                continue
            x_i = min(len(days) - 1, j + 4)
            x_px = float(closes[x_i])
            reason = "time_5d"
            for k in range(j, x_i + 1):
                if lows[k] <= sl_px:
                    x_px = min(float(opens[k]), sl_px) if opens[k] <= sl_px else sl_px
                    x_i = k
                    reason = "stop"
                    break
            lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry_px, sl_px, 0.01)
            if lots > 0 and pm.request_signal_slot("US100", days[j].strftime("%Y-%m-%d")):
                t_in = by_day[days[j]].index[0].tz_convert("UTC")
                t_out = by_day[days[x_i]].index[-1].tz_convert("UTC")
                res = eng.execute_trade("US100", 1, entry_px, x_px, lots, t_in, t_out, reason, sl_px, None, risk_usd_override=risk_usd)
                pm.log_trade_from_execution("US100", days[j].strftime("%Y-%m-%d"), res, eff_r, risk_usd)
        return pm.finalize(), pm.trades, {"meta": meta, "random_null": None}

    else:
        # Literal 20-day sweep (fixed 10pt or ATR-scaled 0.05*ATR) on M5 conservative later-bar reclaim
        use_scaled = "ATR" in variant
        for s in range(25, len(days) - 3):
            d = days[s]
            if d < start_cut or d > end_cut:
                continue
            a = float(atr20[s]) if np.isfinite(atr20[s]) else 0.0
            offset = (0.05 * a) if (use_scaled and a > 0) else 10.0
            buf = (0.01 * a) if (use_scaled and a > 0) else 1.0
            bars = by_day[d]
            # Check long & short setups
            for direction in (1, -1):
                prev_ext = lows[s - 20:s] if direction == 1 else highs[s - 20:s]
                old_lvl = float(prev_ext.min() if direction == 1 else prev_ext.max())
                last_idx = int(np.where(prev_ext == old_lvl)[0][-1])
                if (20 - last_idx) < 4:
                    continue
                breached = False
                seen_ext = old_lvl
                for ts_ny, b in bars.iterrows():
                    bh, bl, bo = float(b["high"]), float(b["low"]), float(b["open"])
                    if not breached:
                        if direction == 1 and bl < old_lvl:
                            breached = True
                            seen_ext = bl
                        elif direction == -1 and bh > old_lvl:
                            breached = True
                            seen_ext = bh
                    else:
                        # Conservative later-bar reclaim fill!
                        trig = old_lvl + offset if direction == 1 else old_lvl - offset
                        if (direction == 1 and bh >= trig) or (direction == -1 and bl <= trig):
                            entry_px = max(bo, trig) if direction == 1 else min(bo, trig)
                            sl_px = seen_ext - buf if direction == 1 else seen_ext + buf
                            if (direction == 1 and entry_px <= sl_px) or (direction == -1 and entry_px >= sl_px):
                                break
                            # 2-session close probe with stop check
                            x_i = min(len(days) - 1, s + 2)
                            x_px = float(closes[x_i])
                            rsn = "time_2d"
                            for k in range(s, x_i + 1):
                                if k == s:
                                    # rest of day
                                    continue
                                hit = eng.resolve_bar_exit(direction, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, None)
                                if hit is not None:
                                    x_px, rsn = hit
                                    x_i = k
                                    break
                            lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry_px, sl_px, 0.01)
                            if lots > 0 and pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                                t_in = ts_ny.tz_convert("UTC")
                                t_out = by_day[days[x_i]].index[-1].tz_convert("UTC")
                                res = eng.execute_trade("US100", direction, entry_px, x_px, lots, t_in, t_out, rsn, sl_px, None, risk_usd_override=risk_usd)
                                pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, eff_r, risk_usd)
                            break
                        seen_ext = min(seen_ext, bl) if direction == 1 else max(seen_ext, bh)
        return pm.finalize(), pm.trades, {"meta": meta, "random_null": None}


# =====================================================================
# S005: 30-MIN ORB + SMA20 (exact 7 inline rules + Vid 07 multi-market port)
# =====================================================================
def run_s005_orb(
    symbol: str,
    tz: str,
    or_start: str,
    flat_time: str,
    split: str,
    req_tf: int = 1,
    range_stat: str = "median",
    cost_mult: float = 1.0,
    max_range_mult: float = 1.3,
    target_r: float = 4.0,
):
    df, meta = load_bars(symbol, tf_minutes=req_tf, split="pre2023")
    loc = df.copy()
    loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    # Use full cash session for daily SMA20
    sh, sm = map(int, or_start.split(":"))
    fh, fm = map(int, flat_time.split(":"))
    or_start_min = sh * 60 + sm
    or_end_min = or_start_min + 30
    flat_min = fh * 60 + fm
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    sess = loc[(loc["mod"] >= or_start_min) & (loc["mod"] <= flat_min)].copy()
    daily = sess.groupby("day").agg(close=("close", "last"))
    daily["sma20"] = daily["close"].rolling(20).mean().shift(1)
    daily["prev_c"] = daily["close"].shift(1)

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)  # flat intraday
    pm = PositionManager(
        PositionManagerConfig(strategy_name=f"S005_ORB30_{symbol}", strategy_number=5, mode="backtester", starting_equity=STARTING_EQ),
        eng,
    )

    start_cut = pd.Timestamp("2020-01-01") if split == "validation" else pd.Timestamp("2010-01-01")
    end_cut = pd.Timestamp("2019-12-31") if split == "dev" else pd.Timestamp("2022-12-31")

    hist_ranges: list[float] = []
    for d, g in sess.groupby("day", sort=True):
        or_bars = g[(g["mod"] >= or_start_min) & (g["mod"] < or_end_min)]
        after = g[g["mod"] >= or_end_min]
        if len(or_bars) < 2 or len(after) < 2:
            continue
        r_hi = float(or_bars["high"].max())
        r_lo = float(or_bars["low"].min())
        rng = r_hi - r_lo
        if rng <= 0:
            continue

        typ = (np.median(hist_ranges[-20:]) if range_stat == "median" else np.mean(hist_ranges[-20:])) if len(hist_ranges) >= 10 else np.nan

        if start_cut <= d <= end_cut and d in daily.index:
            sma20 = float(daily.loc[d, "sma20"]) if pd.notna(daily.loc[d, "sma20"]) else np.nan
            prev_c = float(daily.loc[d, "prev_c"]) if pd.notna(daily.loc[d, "prev_c"]) else np.nan
            if np.isfinite(sma20) and np.isfinite(prev_c) and np.isfinite(typ) and rng <= max_range_mult * typ:
                allow_dir = 1 if prev_c > sma20 else (-1 if prev_c < sma20 else 0)
                if allow_dir != 0:
                    # Wait for bar CLOSE outside range in allowed direction, enter next bar OPEN
                    closes = after["close"].to_numpy()
                    opens = after["open"].to_numpy()
                    highs = after["high"].to_numpy()
                    lows = after["low"].to_numpy()
                    spreads = after["spread"].to_numpy() if "spread" in after.columns else None
                    idxs = after.index
                    for k in range(len(after) - 1):
                        brk = (allow_dir == 1 and closes[k] > r_hi) or (allow_dir == -1 and closes[k] < r_lo)
                        if brk:
                            entry_i = k + 1
                            entry_px = float(opens[entry_i])
                            entry_ts = idxs[entry_i].tz_convert("UTC")
                            entry_sp = float(spreads[entry_i]) if spreads is not None else None
                            sl_px = r_lo if allow_dir == 1 else r_hi
                            risk_dist = allow_dir * (entry_px - sl_px)
                            if risk_dist <= 0:
                                break
                            tp_px = entry_px + allow_dir * target_r * risk_dist
                            x_i = len(after) - 1
                            x_px = float(closes[x_i])
                            rsn = "eod_flat"
                            for m in range(entry_i, len(after)):
                                hit = eng.resolve_bar_exit(allow_dir, float(opens[m]), float(highs[m]), float(lows[m]), sl_px, tp_px)
                                if hit is not None:
                                    x_px, rsn = hit
                                    x_i = m
                                    break
                            lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry_px, sl_px, 0.01)
                            if lots > 0 and pm.request_signal_slot(symbol, d.strftime("%Y-%m-%d")):
                                res = eng.execute_trade(symbol, allow_dir, entry_px, x_px, lots, entry_ts, idxs[x_i].tz_convert("UTC"), rsn, sl_px, tp_px, entry_sp, float(spreads[x_i]) if spreads is not None else None, risk_usd_override=risk_usd)
                                pm.log_trade_from_execution(symbol, d.strftime("%Y-%m-%d"), res, eff_r, risk_usd)
                            break
        hist_ranges.append(rng)

    return pm.finalize(), pm.trades, meta


def main() -> None:
    # Step 2/5: Audit this exact script BEFORE executing!
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT HALTED EXECUTION")

    logger = ResearchLogger(REPO)
    all_results = []

    print("\n================ S001: TOKYO COIL (C1 & C3) ================", flush=True)
    for sleeve in ("C1", "C3"):
        for split in ("dev", "validation"):
            s, tr, meta = run_s001_tokyo_coil(split, logger, cost_mult=1.0, include_swap=True, sleeve=sleeve)
            s2, _, _ = run_s001_tokyo_coil(split, logger, cost_mult=2.0, include_swap=True, sleeve=sleeve)
            r = _pack_eval(logger, s, tr, split, stress_2x_pf=s2.profit_factor, extra_meta={"data_meta": meta, "note": "NO_NEWS_CALENDAR (asiancoil_usd_events.csv not supplied)"})
            all_results.append(r)
            print(f"S001_{sleeve} [{split:10s}] | n={s.total_trades:4d} | WR={s.win_rate_pct:5.1f}% | PF={s.profit_factor:.3f} (2x={s2.profit_factor:.3f}) | R={s.total_r:+6.2f} | ${s.total_net_pnl_usd:+7.2f} ({s.average_monthly_return_pct:+.2f}%/mo) | DD={s.max_drawdown_pct:.2f}% | {r['verdict']}", flush=True)

    print("\n================ S002: GOTOBI FIX (+ Placebos) ================", flush=True)
    for split in ("dev", "validation"):
        s, tr, info = run_s002_gotobi(split, logger, cost_mult=1.0, ordinary_days=False)
        s2, _, _ = run_s002_gotobi(split, logger, cost_mult=2.0, ordinary_days=False)
        s_ord, _, info_ord = run_s002_gotobi(split, logger, cost_mult=1.0, ordinary_days=True)
        r = _pack_eval(logger, s, tr, split, stress_2x_pf=s2.profit_factor, coarser_tf_warning=True, extra_meta={"pair_stats": info["pair_stats"], "ordinary_days_net_usd": s_ord.total_net_pnl_usd, "ordinary_days_pf": s_ord.profit_factor, "ordinary_pair_stats": info_ord["pair_stats"]})
        all_results.append(r)
        print(f"S002_Gotobi [{split:10s}] | n={s.total_trades:4d} | WR={s.win_rate_pct:5.1f}% | PF={s.profit_factor:.3f} (2x={s2.profit_factor:.3f}) | ${s.total_net_pnl_usd:+7.2f} | ORD=${s_ord.total_net_pnl_usd:+7.2f} (PF={s_ord.profit_factor:.3f}) | DD={s.max_drawdown_pct:.2f}% | {r['verdict']}", flush=True)
        print("   PAIR STATS:", json.dumps(info["pair_stats"]), flush=True)

    # ±5 min placebo on USDJPY real M1 (pre2023 full)
    placebo_m = {}
    for fm in (9 * 60 + 50, 9 * 60 + 55, 10 * 60 + 0):
        sp, _, pinfo = run_s002_gotobi("pre2023", logger, cost_mult=1.0, fix_minute=fm, symbol_list=[("USDJPY", 1)])
        placebo_m[f"{fm//60:02d}:{fm%60:02d}"] = pinfo["pair_stats"]["USDJPY"]
    print("   USDJPY M1 TIMING PLACEBO:", json.dumps(placebo_m), flush=True)

    print("\n================ S003: APOLLO BUY-ONLY (+ Controls) ================", flush=True)
    for split in ("dev", "validation"):
        s, tr, meta = run_s003_apollo(split, cost_mult=1.0, include_swap=True, price_norm=True, side=1, name_suffix="Long")
        s2, _, _ = run_s003_apollo(split, cost_mult=2.0, include_swap=True, price_norm=True, side=1, name_suffix="Long")
        sn, _, _ = run_s003_apollo(split, cost_mult=1.0, include_swap=False, price_norm=True, side=1, name_suffix="Long")
        r = _pack_eval(logger, s, tr, split, stress_2x_pf=s2.profit_factor, no_swap_net=sn.total_net_pnl_usd, extra_meta={"data_meta": meta})
        all_results.append(r)
        print(f"S003_Apollo_Long [{split:10s}] | n={s.total_trades:3d} | WR={s.win_rate_pct:5.1f}% | PF={s.profit_factor:.3f} (2x={s2.profit_factor:.3f}) | noSwap=${sn.total_net_pnl_usd:+6.2f} | net=${s.total_net_pnl_usd:+6.2f} | R={s.total_r:+6.2f} | swap=${s.total_swap_usd:.2f} | {r['verdict']}", flush=True)
    # Sell-only & flipped-color controls on pre2023
    for label, side, fc in [("SellOnly", -1, False), ("FlippedLong", 1, True)]:
        sc, _, _ = run_s003_apollo("pre2023", cost_mult=1.0, include_swap=True, price_norm=True, side=side, flip_color=fc, name_suffix=label)
        print(f"   Control {label:12s} [pre2023] | n={sc.total_trades:3d} | WR={sc.win_rate_pct:5.1f}% | PF={sc.profit_factor:.3f} | R={sc.total_r:+6.2f} | net=${sc.total_net_pnl_usd:+6.2f}", flush=True)

    print("\n================ S004: TURTLE SOUP FAMILY ================", flush=True)
    for var in ("Literal_Fixed10", "Literal_ATR005", "PlusOne_D1", "D1_Descendant", "P208_Runner"):
        for split in ("dev", "validation"):
            s, tr, info = run_s004_turtle_soup(var, split, cost_mult=1.0, include_swap=True, price_norm=True)
            s2, _, _ = run_s004_turtle_soup(var, split, cost_mult=2.0, include_swap=True, price_norm=True)
            sn, _, _ = run_s004_turtle_soup(var, split, cost_mult=1.0, include_swap=False, price_norm=True)
            r = _pack_eval(logger, s, tr, split, stress_2x_pf=s2.profit_factor, no_swap_net=sn.total_net_pnl_usd, rand_info=info.get("random_null"), coarser_tf_warning=("Literal" in var))
            all_results.append(r)
            rn = info.get("random_null")
            rn_s = f" | rand_p={rn['same_year_p']:.3f}/{rn['shifted_p']:.3f}" if rn else ""
            print(f"S004_{var:16s} [{split:10s}] | n={s.total_trades:3d} | WR={s.win_rate_pct:5.1f}% | PF={s.profit_factor:.3f} (2x={s2.profit_factor:.3f}) | R={s.total_r:+6.2f} | swap=${s.total_swap_usd:.2f} | noSwap=${sn.total_net_pnl_usd:+6.2f}{rn_s} | {r['verdict']}", flush=True)

    print("\n================ S005: 30-MIN ORB + SMA20 (Multi-Market) ================", flush=True)
    orb_markets = [
        ("US100", "America/New_York", "09:30", "16:00", 5, ("dev", "validation")),
        ("US30", "America/New_York", "09:30", "16:00", 1, ("dev", "validation")),
        ("DAX", "Europe/Berlin", "10:00", "17:30", 1, ("validation",)),  # Vid 07 post-fakeout anchor!
        ("XAUUSD", "America/New_York", "08:20", "16:00", 5, ("dev", "validation")),
        ("EURUSD", "America/New_York", "08:00", "16:00", 1, ("dev", "validation")),
    ]
    for sym, tz, ors, flt, rtf, splits in orb_markets:
        for split in splits:
            s, tr, meta = run_s005_orb(sym, tz, ors, flt, split, req_tf=rtf, cost_mult=1.0)
            s2, _, _ = run_s005_orb(sym, tz, ors, flt, split, req_tf=rtf, cost_mult=2.0)
            r = _pack_eval(logger, s, tr, split, stress_2x_pf=s2.profit_factor, coarser_tf_warning=meta["coarser_than_requested"], extra_meta={"data_meta": meta, "or_anchor": f"{ors} {tz}"})
            all_results.append(r)
            print(f"S005_ORB30_{sym:6s} [{split:10s}] | tf={meta['effective_tf_min']}m | n={s.total_trades:4d} | WR={s.win_rate_pct:5.1f}% | PF={s.profit_factor:.3f} (2x={s2.profit_factor:.3f}) | R={s.total_r:+7.2f} | ${s.total_net_pnl_usd:+7.2f} ({s.average_monthly_return_pct:+.2f}%/mo) | DD={s.max_drawdown_pct:.2f}% | {r['verdict']}", flush=True)

    out_path = REPORTS / "exact_s001_to_s005_results.json"
    out_path.write_text(json.dumps({"starting_equity": STARTING_EQ, "results": all_results, "gotobi_placebo_usdjpy_m1": placebo_m}, indent=2))
    print(f"\nSAVED FULL REPORT: {out_path} ({len(all_results)} runs)")


if __name__ == "__main__":
    main()
