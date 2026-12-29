"""W68: Exact PDF/Video Replication & Diagnostic for S001 (Tokyo Coil),
S002 (Gotobi Fix), and S003 (Apollo Long) across FULL available history.

Runs on FULL 2016-2026 (USDJPY) and 2018-2026 (US100) using exact rules
from TokyoCoil_(1).pdf, Video 01 (Gotobi), and Strange_Labs_Sergi_Sanchez_Apollo.pdf.
Reports EVERY metric side-by-side with the PDF/video claimed numbers.
"""

from __future__ import annotations

import calendar
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
REPORTS = REPO / "reports"
DW = Path("/home/antigravity/data_working")
DV = Path("/tmp/day90_vid_2023_2026")


def load_bidask_concat(sym_prefix: str, tf_min: int | None = None) -> pd.DataFrame:
    b1 = pd.read_parquet(DW / f"{sym_prefix}_bid.parquet")
    a1 = pd.read_parquet(DW / f"{sym_prefix}_ask.parquet")
    b2 = pd.read_parquet(DV / f"{sym_prefix}_bid.parquet")
    a2 = pd.read_parquet(DV / f"{sym_prefix}_ask.parquet")
    bid = pd.concat([b1, b2]).sort_index()
    ask = pd.concat([a1, a2]).sort_index()
    bid = bid[~bid.index.duplicated(keep="last")]
    ask = ask[~ask.index.duplicated(keep="last")]
    if bid.index.tz is None:
        bid.index = bid.index.tz_localize("UTC")
    if ask.index.tz is None:
        ask.index = ask.index.tz_localize("UTC")
    df = bid.copy()
    df["spread"] = (ask["close"].reindex(bid.index) - bid["close"]).clip(lower=0.0)
    df["ask_open"] = ask["open"].reindex(bid.index)
    df["ask_high"] = ask["high"].reindex(bid.index)
    df["ask_low"] = ask["low"].reindex(bid.index)
    df["ask_close"] = ask["close"].reindex(bid.index)
    if tf_min is not None:
        agg = {
            "open": "first", "high": "max", "low": "min", "close": "last",
            "spread": "median",
            "ask_open": "first", "ask_high": "max", "ask_low": "min", "ask_close": "last",
        }
        df = df.resample(f"{tf_min}min", label="left", closed="left").agg(agg).dropna(subset=["open", "close"])
    return df


# =====================================================================
# S001: TOKYO COIL C1 (USDJPY M5, 2016 - Aug 2026)
# =====================================================================
PDF_TC_YEARLY_R = {
    2016: 14.1, 2017: 29.1, 2018: 12.8, 2019: 7.5, 2020: 24.1,
    2021: 47.3, 2022: 9.3, 2023: 0.4, 2024: -0.5, 2025: 41.4, 2026: 5.4,
}


def run_tokyo_coil_exact(df_m5: pd.DataFrame, fixed_cost_pips: float = 1.0, use_real_bidask: bool = False):
    ny = df_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    # Session date D: 17:00 NY on D .. 16:55 NY on D+1 (exact MQ5 comment: IC midnight = 17:00 NY)
    # Wait: Sunday 20:00..22:55 NY has sess_date = Sunday; entry 23:00..03:00 is Sun night -> Mon morning
    ny["session"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute

    valid_widths: list[float] = []
    trades = []
    by_sess = {s: g for s, g in ny.groupby("session", sort=True)}

    for sess, g in by_sess.items():
        wd = sess.weekday()  # Mon=0 .. Sun=6; Sun-Thu evenings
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
            win = g[(g["mod"] >= 23 * 60) | (g["mod"] < 12 * 60)]
            direction = 0
            entry_px = stop_px = 0.0
            entry_ts = None
            exit_px = 0.0
            exit_ts = None
            reason = ""
            for ts_ny, row in win.iterrows():
                m = int(row["mod"])
                o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
                if direction == 0:
                    if not (m >= 23 * 60 or m < 3 * 60):
                        break
                    hit_up = (float(row["ask_high"]) if use_real_bidask else h) >= box_hi
                    hit_dn = l <= box_lo
                    if hit_up and hit_dn:
                        break
                    if hit_up:
                        direction = 1
                        entry_px = max(float(row["ask_open"]) if use_real_bidask else o, box_hi)
                        stop_px = box_lo
                        entry_ts = ts_ny
                    elif hit_dn:
                        direction = -1
                        entry_px = min(o, box_lo)
                        stop_px = float(row["ask_high"]) if False else box_hi
                        entry_ts = ts_ny
                    # Note: do NOT immediately check SL on exact entry bar in bid-only M5? Check both modes
                else:
                    if direction == 1:
                        if l <= stop_px:
                            exit_px = min(o, stop_px)
                            exit_ts = ts_ny
                            reason = "sl"
                            break
                    else:
                        ah = float(row["ask_high"]) if use_real_bidask else h
                        ao = float(row["ask_open"]) if use_real_bidask else o
                        if ah >= stop_px:
                            exit_px = max(ao, stop_px)
                            exit_ts = ts_ny
                            reason = "sl"
                            break

            if direction != 0:
                if exit_ts is None:
                    # Exit at 12:00 NY
                    nb = g[(g["mod"] >= 12 * 60) & (g["mod"] < 17 * 60)]
                    if len(nb):
                        exit_ts = nb.index[0]
                        exit_px = float(nb["open"].iloc[0]) if direction == 1 else (float(nb["ask_open"].iloc[0]) if use_real_bidask else float(nb["open"].iloc[0]))
                    else:
                        exit_ts = win.index[-1]
                        exit_px = float(win["close"].iloc[-1])
                    reason = "noon"

                raw_pips = direction * (exit_px - entry_px) * 100.0
                risk_pips = width * 100.0
                cost_pips = 0.70 if use_real_bidask else fixed_cost_pips  # $3.50/side = 0.7 pip on USDJPY
                net_pips = raw_pips - cost_pips
                r_mult = net_pips / risk_pips
                trades.append({
                    "year": sess.year, "date": sess.strftime("%Y-%m-%d"),
                    "dir": direction, "risk_pips": risk_pips,
                    "raw_pips": raw_pips, "net_pips": net_pips,
                    "r": r_mult, "reason": reason,
                })

        if box_valid:
            valid_widths.append(width)

    return pd.DataFrame(trades)


def summarize_r(tdf: pd.DataFrame, label: str, eq_start: float = 100000.0, risk_pct: float = 0.01):
    rs = tdf["r"].to_numpy()
    n = len(rs)
    if n == 0:
        return {}
    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    wr = len(wins) / n * 100.0
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else 999.0
    avg_w = float(wins.mean()) if len(wins) else 0.0
    avg_l = float(losses.mean()) if len(losses) else 0.0
    tot_r = float(rs.sum())
    # Compounding equity (PDF uses 1% compounding on $100k)
    eq = eq_start
    peak = eq
    max_dd = 0.0
    for r in rs:
        eq *= (1.0 + risk_pct * r)
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0
        if dd > max_dd:
            max_dd = dd
    comp_ret = (eq / eq_start - 1.0) * 100.0
    # Simple R max DD
    cum = np.cumsum(rs)
    pk_r = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd_r = float(np.max(pk_r - cum))
    print(f"[{label}] N={n} | WR={wr:.1f}% | PF={pf:.2f} | SumR={tot_r:+.1f}R | AvgW={avg_w:+.2f}R AvgL={avg_l:+.2f}R | CompRet={comp_ret:+.1f}% MaxDD={max_dd:.1f}% | MaxDD_R={max_dd_r:.1f}R")
    return {"n": n, "wr": wr, "pf": pf, "sum_r": tot_r, "avg_w": avg_w, "avg_l": avg_l, "comp_ret": comp_ret, "max_dd": max_dd, "max_dd_r": max_dd_r}


# =====================================================================
# S002: GOTOBI FIX (USDJPY M1 exact, 2018 - Aug 2026)
# =====================================================================
JP_HOLIDAYS = {
    20180101,20180102,20180103,20180108,20180211,20180212,20180321,20180429,20180430,20180503,20180504,20180505,20180716,20180811,20180917,20180923,20180924,20181008,20181103,20181123,20181223,20181224,20181231,
    20190101,20190102,20190103,20190114,20190211,20190321,20190429,20190430,20190501,20190502,20190503,20190504,20190505,20190506,20190715,20190811,20190812,20190916,20190923,20191014,20191022,20191103,20191104,20191123,20191231,
    20200101,20200102,20200103,20200113,20200211,20200223,20200224,20200320,20200429,20200503,20200504,20200505,20200506,20200723,20200724,20200810,20200921,20200922,20201103,20201123,20201231,
    20210101,20210102,20210103,20210111,20210211,20210223,20210320,20210429,20210503,20210504,20210505,20210722,20210723,20210808,20210809,20210920,20210923,20211103,20211123,20211231,
    20220101,20220102,20220103,20220110,20220211,20220223,20220321,20220429,20220503,20220504,20220505,20220718,20220811,20220919,20220923,20221010,20221103,20221123,20221231,
    20230101,20230102,20230103,20230109,20230211,20230223,20230321,20230429,20230503,20230504,20230505,20230717,20230811,20230918,20230923,20231009,20231103,20231123,20231231,
    20240101,20240102,20240103,20240108,20240211,20240212,20240223,20240320,20240429,20240503,20240504,20240505,20240506,20240715,20240811,20240812,20240916,20240922,20240923,20241014,20241103,20241104,20241123,20241231,
    20250101,20250102,20250103,20250113,20250211,20250223,20250224,20250320,20250429,20250503,20250504,20250505,20250506,20250721,20250811,20250915,20250923,20251013,20251103,20251123,20251124,20251231,
    20260101,20260102,20260103,20260112,20260211,20260223,20260320,20260429,20260503,20260504,20260505,20260506,20260720,20260811,
}


def jp_bank_day(d: dt.date) -> bool:
    return d.weekday() < 5 and (d.year * 10000 + d.month * 100 + d.day) not in JP_HOLIDAYS


def gotobi_days(y0: int, y1: int) -> set[dt.date]:
    out = set()
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            for dom in (5, 10, 15, 20, 25, last):
                d = dt.date(y, m, dom)
                while not jp_bank_day(d):
                    d -= dt.timedelta(days=1)
                if y0 <= d.year <= y1:
                    out.add(d)
    return out


def run_gotobi_usdjpy(df_m1: pd.DataFrame, start_yr: int = 2018, comm_per_lot_rt: float = 7.0):
    tk = df_m1[df_m1.index >= f"{start_yr}-01-01"].copy()
    tk.index = tk.index.tz_convert("Asia/Tokyo")
    tk["jdate"] = tk.index.date
    tk["mod"] = tk.index.hour * 60 + tk.index.minute
    gd = gotobi_days(start_yr, 2026)

    rows = []
    for d, g in tk.groupby("jdate", sort=True):
        if d not in gd:
            continue
        b_0300 = g[g["mod"] == 180]
        b_0955 = g[g["mod"] == 595]
        b_1030 = g[g["mod"] == 630]
        if len(b_0300) == 0 or len(b_0955) == 0 or len(b_1030) == 0:
            continue
        # Leg 1 Long: buy ask @03:00, sell bid @09:55
        e1 = float(b_0300["ask_open"].iloc[0])
        x1 = float(b_0955["open"].iloc[0])
        pips1 = (x1 - e1) * 100.0
        # Leg 2 Short: sell bid @09:55, buy ask @10:30
        e2 = float(b_0955["open"].iloc[0])
        x2 = float(b_1030["ask_open"].iloc[0])
        pips2 = (e2 - x2) * 100.0
        # Pip value USDJPY ~ $1000/jpy -> at 1 lot (100k USD), 1 pip = 1000 JPY / rate
        pip_usd = 1000.0 / x1
        pnl1 = pips1 * pip_usd - comm_per_lot_rt
        pnl2 = pips2 * pip_usd - comm_per_lot_rt
        rows.append({
            "date": d.isoformat(), "year": d.year,
            "pips_l": pips1, "pips_s": pips2, "pips_tot": pips1 + pips2,
            "pnl_l": pnl1, "pnl_s": pnl2, "pnl_tot": pnl1 + pnl2,
            "sp_0300": float(b_0300["spread"].iloc[0]) * 100,
            "sp_0955": float(b_0955["spread"].iloc[0]) * 100,
            "sp_1030": float(b_1030["spread"].iloc[0]) * 100,
        })
    return pd.DataFrame(rows)


# =====================================================================
# S003: APOLLO BUY-ONLY (US100 M5, 2018 - Jun 2026)
# Exact Appendix A:
#   ND = ATR(10), red = c[1] < c[2], green = c[1] > c[2]
#   flat & red: buy stop c[1] + 0.54*ND (or open if gap up)
#   long: TP = entry + 2.45*ND, SL = entry - 2.60*ND
#         if green: exit stop c[1] - 0.54*ND
#   cost = 1 NQ point per trade, session 09:30-16:15 NY
#   results: fixed size, % of price, added not compounded
# =====================================================================
PDF_APOLLO_YEARLY = {
    2018: 16.6, 2019: 21.6, 2020: 12.3, 2021: 25.5,
    2022: -6.0, 2023: 21.6, 2024: 11.3, 2025: 13.5, 2026: 7.1,
}


def run_apollo_exact(df_m5: pd.DataFrame, cost_pts: float = 1.0, k: float = 0.54, tp_m: float = 2.45, sl_m: float = 2.60):
    ny = df_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    daily["nd"] = tr.rolling(10).mean().shift(1)
    daily["c1"] = daily["close"].shift(1)
    daily["c2"] = daily["close"].shift(2)
    daily["red"] = daily["c1"] < daily["c2"]
    daily["green"] = daily["c1"] > daily["c2"]
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    trades = []
    pos = 0
    entry_px = stop_px = tp_px = 0.0
    entry_d = None

    for d, row in daily.iterrows():
        nd = float(row["nd"]) if pd.notna(row["nd"]) else np.nan
        c1 = float(row["c1"]) if pd.notna(row["c1"]) else np.nan
        if not (np.isfinite(nd) and nd > 0 and np.isfinite(c1)):
            continue
        is_red = bool(row["red"])
        is_green = bool(row["green"])
        bars = by_day[d]
        for ts, b in bars.iterrows():
            o, h, l = float(b["open"]), float(b["high"]), float(b["low"])
            if pos == 0:
                if is_red:
                    lvl = c1 + k * nd
                    if h >= lvl:
                        entry_px = max(o, lvl)
                        stop_px = entry_px - sl_m * nd
                        tp_px = entry_px + tp_m * nd
                        pos = 1
                        entry_d = d
                        # Note: check exit only on subsequent bars or same bar?
            else:
                # Exit stops checked: sell_signal, stop, target
                sig_lvl = (c1 - k * nd) if is_green else -1e18
                eff_sl = max(stop_px, sig_lvl)
                eff_rsn = "sell_signal" if sig_lvl > stop_px else "stop"
                # Check gap open first
                if o <= eff_sl:
                    x_px, rsn = o, eff_rsn
                elif o >= tp_px:
                    x_px, rsn = o, "target"
                elif l <= eff_sl:
                    x_px, rsn = eff_sl, eff_rsn
                elif h >= tp_px:
                    x_px, rsn = tp_px, "target"
                else:
                    continue
                ret_pct = ((x_px - entry_px - cost_pts) / entry_px) * 100.0
                hold_d = (d - entry_d).days
                trades.append({
                    "year": d.year, "entry_date": entry_d.strftime("%Y-%m-%d"), "exit_date": d.strftime("%Y-%m-%d"),
                    "entry_px": entry_px, "exit_px": x_px, "ret_pct": ret_pct, "reason": rsn, "hold_d": hold_d,
                })
                pos = 0
                break
    return pd.DataFrame(trades)


def main():
    print("Loading USDJPY M1 bid/ask (2016-2026)...")
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    print(f"  USDJPY M1: {len(uj_m1):,} rows  {uj_m1.index.min()} .. {uj_m1.index.max()}")
    uj_m5 = uj_m1.resample("5min", label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "spread": "median",
        "ask_open": "first", "ask_high": "max", "ask_low": "min", "ask_close": "last",
    }).dropna(subset=["open", "close"])

    print("\n================ S001: TOKYO COIL C1 (USDJPY M5) ================")
    tc_fix = run_tokyo_coil_exact(uj_m5, fixed_cost_pips=1.0, use_real_bidask=False)
    summarize_r(tc_fix, "FULL 2016-2026 fixed 1.0p")
    summarize_r(tc_fix[tc_fix["year"] >= 2024], "UNSEEN 2024-2026 fixed 1.0p")
    tc_ba = run_tokyo_coil_exact(uj_m5, use_real_bidask=True)
    summarize_r(tc_ba, "FULL 2016-2026 REAL BID/ASK+$7/lot")
    summarize_r(tc_ba[tc_ba["year"] >= 2024], "UNSEEN 2024-2026 REAL BID/ASK+$7/lot")
    print("  PDF 2024-Aug26: N=307 | WR=42.3% | PF=1.29 | CompRet=+46.7% | MaxDD=11.5% | AvgW=+1.54R AvgL=-0.87R")
    print("  PDF 2016-Sep26: N=1226 | WR=43.2% | PF=1.27 | CompRet=+435% | EqDD=28.6% | BalDD=23.8%")
    print("  Yearly R (Ours fixed1p | Ours bidask | PDF):")
    for y in range(2016, 2027):
        o1 = tc_fix[tc_fix["year"] == y]["r"].sum()
        o2 = tc_ba[tc_ba["year"] == y]["r"].sum()
        print(f"    {y}: {o1:+6.1f}R | {o2:+6.1f}R | PDF {PDF_TC_YEARLY_R[y]:+5.1f}R")

    print("\n================ S002: GOTOBI FIX (USDJPY M1 2018-2026) ================")
    gb = run_gotobi_usdjpy(uj_m1, start_yr=2018, comm_per_lot_rt=7.0)
    tot_pnl = gb["pnl_tot"].sum()
    wins = gb[gb["pnl_tot"] > 0]["pnl_tot"]
    losses = gb[gb["pnl_tot"] <= 0]["pnl_tot"]
    pf = wins.sum() / abs(losses.sum()) if len(losses) else 999
    cum = np.cumsum(gb["pnl_tot"].to_numpy())
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
    print(f"  USDJPY 1-lot only: Days={len(gb)} | Net=${tot_pnl:+,.0f} | PF={pf:.2f} | MaxDD=${dd:,.0f} | AvgWinDay=${wins.mean():+.0f} AvgLossDay=${losses.mean():+.0f}")
    print(f"    Long leg:  avg={gb['pips_l'].mean():+.2f} pips | sum=${gb['pnl_l'].sum():+,.0f} | WR={(gb['pnl_l']>0).mean()*100:.1f}%")
    print(f"    Short leg: avg={gb['pips_s'].mean():+.2f} pips | sum=${gb['pnl_s'].sum():+,.0f} | WR={(gb['pnl_s']>0).mean()*100:.1f}%")
    print(f"    Med spreads: 03:00={gb['sp_0300'].median():.2f}p | 09:55={gb['sp_0955'].median():.2f}p | 10:30={gb['sp_1030'].median():.2f}p")
    print(f"  Video (3 pairs combined, 1 lot each): Net=+$84,000 | PF=1.71 | MaxDD=~$10,000 | AvgLossDay=~$500")
    print("  Yearly USDJPY PnL:")
    for y in range(2018, 2027):
        g = gb[gb["year"] == y]
        print(f"    {y}: days={len(g):2d} | L={g['pips_l'].mean():+5.1f}p S={g['pips_s'].mean():+5.1f}p | Net=${g['pnl_tot'].sum():+8,.0f}")

    print("\n================ S003: APOLLO BUY-ONLY (US100 M5 2018-2026) ================")
    nq_m5 = load_bidask_concat("usatechidxusd_m5", tf_min=None)
    print(f"  US100 M5: {len(nq_m5):,} rows  {nq_m5.index.min()} .. {nq_m5.index.max()}")
    ap = run_apollo_exact(nq_m5, cost_pts=1.0)
    n = len(ap)
    yrs = (pd.Timestamp("2026-07-16") - pd.Timestamp("2018-01-02")).days / 365.25
    w = ap[ap["ret_pct"] > 0]["ret_pct"]
    l = ap[ap["ret_pct"] <= 0]["ret_pct"]
    pf = w.sum() / abs(l.sum()) if len(l) else 999
    cum = np.cumsum(ap["ret_pct"].to_numpy())
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
    print(f"  OURS 2018-Jul26: N={n} ({n/yrs:.1f}/yr) | WR={len(w)/n*100:.1f}% | PF={pf:.2f} | W/L={w.mean()/abs(l.mean()):.2f}x | Sum={ap['ret_pct'].sum():+.1f}% | MaxDD=-{dd:.1f}% | Hold={ap['hold_d'].mean():.1f}d")
    print(f"  PDF  2010-Jun26: N=511 (32.0/yr) | WR=47.0% | PF=1.56 | W/L=1.75x | Sum=+177% | MaxDD=-21.5% | Hold=3.2d")
    print(f"  Exit mix OURS: {ap['reason'].value_counts(normalize=True).mul(100).round(1).to_dict()}")
    print(f"  Exit mix PDF:  sell_signal 82.0%, target 15.0%, stop 3.0%")
    print("  Yearly % of price (Ours | PDF):")
    for y in range(2018, 2027):
        g = ap[ap["year"] == y]
        print(f"    {y}: N={len(g):2d} | {g['ret_pct'].sum():+6.1f}% | PDF {PDF_APOLLO_YEARLY[y]:+5.1f}%")
    print(f"  SUM 2018-2026: Ours={ap['ret_pct'].sum():+.1f}% | PDF={sum(PDF_APOLLO_YEARLY.values()):+.1f}%")

    out = {
        "s001_full_fixed1p": {"n": len(tc_fix), "sum_r": round(float(tc_fix["r"].sum()), 2), "wr": round(float((tc_fix["r"]>0).mean()*100), 2)},
        "s001_unseen_fixed1p": {"n": len(tc_fix[tc_fix["year"]>=2024]), "sum_r": round(float(tc_fix[tc_fix["year"]>=2024]["r"].sum()), 2)},
        "s002_usdjpy_net": round(float(tot_pnl), 2),
        "s002_usdjpy_pf": round(float(pf), 3),
        "s003_sum_pct": round(float(ap["ret_pct"].sum()), 2),
        "s003_pf": round(float(pf), 3),
        "s003_n": n,
    }
    (REPORTS / "w68_match_s001_s003.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
