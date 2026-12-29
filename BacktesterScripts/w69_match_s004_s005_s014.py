"""W69: Exact PDF/Video Replication & Diagnostic for S004 (Turtle Soup),
S005 (ORB30), S006 (NQ Regime Switch), S014 (AI Detective Gold), and
S015 (Day 20 Sweep) across FULL available history (2010/2018 - 2026).

Reports EVERY metric side-by-side with the PDF/video claimed numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
REPORTS = REPO / "reports"
DW = Path("/home/antigravity/data_working")
DV = Path("/tmp/day90_vid_2023_2026")


def load_bidask_concat(sym_prefix: str) -> pd.DataFrame:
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
    return df


def summarize_trades(rs: np.ndarray, label: str):
    n = len(rs)
    if n == 0:
        print(f"  [{label}] NO TRADES")
        return {}
    w = rs[rs > 0]
    l = rs[rs <= 0]
    wr = len(w) / n * 100.0
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 999.0
    cum = np.cumsum(rs)
    dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:] - cum))
    print(f"  [{label}] N={n} | WR={wr:.1f}% | PF={pf:.2f} | SumR={rs.sum():+.2f}R | MaxDD={dd:.2f}R")
    return {"n": n, "wr": round(wr, 2), "pf": round(pf, 3), "sum_r": round(float(rs.sum()), 2), "max_dd_r": round(dd, 2)}


# =====================================================================
# S004: TURTLE SOUP LITERAL (10pt offset, 15m reclaim, FTMO norm cost)
#       + D1 DESCENDANT (10d low, 0.05*ATR penetration)
# =====================================================================
def build_rth_daily(df_m5: pd.DataFrame):
    ny = df_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), n=("close", "count"),
    )
    daily = daily[daily["n"] >= 60].copy()
    tr = pd.concat([
        daily["high"] - daily["low"],
        (daily["high"] - daily["close"].shift(1)).abs(),
        (daily["low"] - daily["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    daily["atr14"] = tr.rolling(14).mean().shift(1)
    daily["atr20"] = tr.rolling(20).mean().shift(1)
    return rth, daily


def run_turtle_soup_literal(df_m5: pd.DataFrame, probe: str = "2sess", offset_pts: float = 10.0):
    """Exact Phase 1 literal Turtle Soup from TurtleSoup.pdf Ch. 6:
    - Reference: 20-day low / high; old extreme at least 4 sessions old
    - Resting buy/sell stop offset_pts inside old extreme; reclaim on a later M15 bar
    - Stop: 1 tick (0.25) beyond today's extreme
    - Probe '2sess': close at close of 2nd following session
    - Probe '3r5s': 3R target, max 5 sessions
    - Cost: FTMO normalized = 1.45 * entry / 29000
    """
    ny = df_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    by_day = {d: g.resample("15min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna() for d, g in rth.groupby("day", sort=True)}

    days = list(daily.index)
    highs = daily["high"].to_numpy()
    lows = daily["low"].to_numpy()
    closes = daily["close"].to_numpy()

    trades = []
    i = 20
    while i < len(days) - 6:
        # 20-day low & high strictly BEFORE today [i-20:i]
        win_l = lows[i - 20:i]
        win_h = highs[i - 20:i]
        min_idx = int(np.argmin(win_l))
        max_idx = int(np.argmax(win_h))
        old_l = win_l[min_idx]
        old_h = win_h[max_idx]
        age_l = 20 - min_idx  # sessions ago (must be >= 4)
        age_h = 20 - max_idx

        d = days[i]
        bars = by_day[d]
        hit_side = 0
        entry_px = stop_px = 0.0
        broke_l = False
        broke_h = False
        run_l = 1e18
        run_h = -1e18
        for _, b in bars.iterrows():
            bh, bl = float(b["high"]), float(b["low"])
            if not broke_l and age_l >= 4 and bl < old_l:
                broke_l = True
                run_l = min(run_l, bl)
                continue  # reclaim must be on a LATER M15 bar
            if broke_l and hit_side == 0:
                run_l = min(run_l, bl)
                if bh >= old_l + offset_pts:
                    hit_side = 1
                    entry_px = max(float(b["open"]), old_l + offset_pts)
                    stop_px = run_l - 0.25
                    break
            if not broke_h and age_h >= 4 and bh > old_h:
                broke_h = True
                run_h = max(run_h, bh)
                continue
            if broke_h and hit_side == 0:
                run_h = max(run_h, bh)
                if bl <= old_h - offset_pts:
                    hit_side = -1
                    entry_px = min(float(b["open"]), old_h - offset_pts)
                    stop_px = run_h + 0.25
                    break

        if hit_side != 0:
            risk = abs(entry_px - stop_px)
            if risk > 0.5:
                cost = 1.45 * entry_px / 29000.0
                max_hold = 2 if probe == "2sess" else 5
                tp_px = (entry_px + hit_side * 3.0 * risk) if probe == "3r5s" else None
                x_px = closes[min(i + max_hold, len(days) - 1)]
                for j in range(i + 1, min(i + max_hold + 1, len(days))):
                    if hit_side == 1:
                        if lows[j] <= stop_px:
                            x_px = stop_px
                            break
                        if tp_px is not None and highs[j] >= tp_px:
                            x_px = tp_px
                            break
                    else:
                        if highs[j] >= stop_px:
                            x_px = stop_px
                            break
                        if tp_px is not None and lows[j] <= tp_px:
                            x_px = tp_px
                            break
                r_net = (hit_side * (x_px - entry_px) - cost) / risk
                trades.append({"year": d.year, "side": hit_side, "r": r_net})
                i += 1
                continue
        i += 1
    return pd.DataFrame(trades)


def run_turtle_d1_descendant(df_m5: pd.DataFrame, start_yr: int = 2020, lot: float = 0.20, swap_per_night_usd: float = -8.75):
    """D1 Descendant (Parent) from TurtleSoup.pdf Table 4 & Ch. 14:
    - 10-day low penetrated by 0.05 * ATR14
    - Entry: market at next session's open (long only, up to 5 overlapping)
    - Stop: signal close - signal low + 0.5 * ATR14 below entry
    - Exit: stop or close of 10th session
    """
    _, daily = build_rth_daily(df_m5)
    days = list(daily.index)
    o = daily["open"].to_numpy()
    h = daily["high"].to_numpy()
    l = daily["low"].to_numpy()
    c = daily["close"].to_numpy()
    atr = daily["atr14"].to_numpy()

    trades = []
    open_positions = []  # (exit_idx, entry_px, stop_px, entry_day)
    for i in range(15, len(days) - 11):
        if days[i].year < start_yr:
            continue
        # clean finished positions
        open_positions = [p for p in open_positions if p[0] > i]
        prev10_low = float(np.min(l[i - 10:i]))
        if np.isfinite(atr[i]) and atr[i] > 0 and l[i] <= prev10_low - 0.05 * atr[i]:
            if len(open_positions) < 5:
                entry_px = o[i + 1]
                stop_dist = (c[i] - l[i]) + 0.5 * atr[i]
                if stop_dist > 1.0:
                    stop_px = entry_px - stop_dist
                    exit_idx = i + 10
                    x_px = c[exit_idx]
                    for j in range(i + 1, i + 11):
                        if l[j] <= stop_px:
                            exit_idx = j
                            x_px = min(o[j], stop_px)
                            break
                    hold_cal = (days[exit_idx] - days[i + 1]).days
                    gross_usd = (x_px - entry_px) * lot  # IC USTEC 1 lot = $1/pt
                    swap_usd = hold_cal * swap_per_night_usd * lot / 0.20
                    trades.append({"year": days[i + 1].year, "gross": gross_usd, "swap": swap_usd, "net": gross_usd + swap_usd, "hold_d": hold_cal})
                    open_positions.append((exit_idx, entry_px, stop_px, days[i + 1]))
    return pd.DataFrame(trades)


# =====================================================================
# S005: ORB 30-MIN (US100 M5, 2021-2026) — Day 30 Video Exact Rules
# =====================================================================
def run_orb(df_m5: pd.DataFrame, or_minutes: int = 30, use_sma20: bool = False, start_yr: int = 2021, end_yr: int = 2026):
    ny = df_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    daily["sma20"] = daily["close"].rolling(20).mean().shift(1)
    daily["prev_c"] = daily["close"].shift(1)
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    or_end = 9 * 60 + 30 + or_minutes
    trades = []
    for d, row in daily.iterrows():
        if not (start_yr <= d.year <= end_yr):
            continue
        bars = by_day[d]
        orb = bars[(bars["mod"] >= 570) & (bars["mod"] < or_end)]
        after = bars[(bars["mod"] >= or_end) & (bars["mod"] < 15 * 60 + 50)]
        if len(orb) == 0 or len(after) == 0:
            continue
        oh = float(orb["high"].max())
        ol = float(orb["low"].min())
        orng = oh - ol
        if orng <= 2.0:
            continue
        allow_long = True
        allow_short = True
        if use_sma20:
            if pd.isna(row["sma20"]):
                continue
            allow_long = float(row["prev_c"]) > float(row["sma20"])
            allow_short = float(row["prev_c"]) < float(row["sma20"])

        pos = 0
        e_px = sl_px = 0.0
        for _, b in after.iterrows():
            bo, bh, bl, bc = float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"])
            if pos == 0:
                if allow_long and bh >= oh:
                    pos = 1; e_px = max(bo, oh); sl_px = ol
                elif allow_short and bl <= ol:
                    pos = -1; e_px = min(bo, ol); sl_px = oh
            else:
                if pos == 1 and bl <= sl_px:
                    x_px = min(bo, sl_px)
                    trades.append({"year": d.year, "r": (x_px - e_px - 1.5) / orng})
                    pos = 0; break
                if pos == -1 and bh >= sl_px:
                    x_px = max(bo, sl_px)
                    trades.append({"year": d.year, "r": (e_px - x_px - 1.5) / orng})
                    pos = 0; break
        if pos != 0:
            x_px = float(after["close"].iloc[-1])
            trades.append({"year": d.year, "r": (pos * (x_px - e_px) - 1.5) / orng})
    return pd.DataFrame(trades)


# =====================================================================
# S014: AI DETECTIVE GOLD LONDON BO (XAUUSD M5 2010-2016, NO SPREAD!)
# =====================================================================
def run_s014_gold_london_bo(df_m5: pd.DataFrame, start_yr: int = 2010, end_yr: int = 2016, spread: float = 0.0, tp_mult: float = 1.8):
    # Hours 20:00-05:00 box, 05:00-18:00 BO, SL opposite, TP 1.8x range
    x = df_m5[(df_m5.index >= f"{start_yr}-01-01") & (df_m5.index <= f"{end_yr}-12-31")].copy()
    x["sess"] = (x.index - pd.Timedelta(hours=20)).normalize().tz_localize(None)
    x["hr"] = x.index.hour
    trades = []
    for sess, g in x.groupby("sess", sort=True):
        if sess.weekday() >= 5:
            continue
        box = g[(g["hr"] >= 20) | (g["hr"] < 5)]
        win = g[(g["hr"] >= 5) & (g["hr"] < 18)]
        if len(box) < 20 or len(win) < 10:
            continue
        bh = float(box["high"].max())
        bl = float(box["low"].min())
        rng = bh - bl
        if rng < 1.0:
            continue
        pos = 0
        e_px = sl_px = tp_px = 0.0
        for _, b in win.iterrows():
            bo, bhi, blo = float(b["open"]), float(b["high"]), float(b["low"])
            if pos == 0:
                if bhi >= bh:
                    pos = 1; e_px = max(bo, bh); sl_px = bl; tp_px = e_px + tp_mult * rng
                elif blo <= bl:
                    pos = -1; e_px = min(bo, bl); sl_px = bh; tp_px = e_px - tp_mult * rng
            else:
                if pos == 1:
                    if blo <= sl_px:
                        trades.append({"year": sess.year, "r": (sl_px - e_px - spread) / rng})
                        pos = 0; break
                    if bhi >= tp_px:
                        trades.append({"year": sess.year, "r": (tp_px - e_px - spread) / rng})
                        pos = 0; break
                else:
                    if bhi >= sl_px:
                        trades.append({"year": sess.year, "r": (e_px - sl_px - spread) / rng})
                        pos = 0; break
                    if blo <= tp_px:
                        trades.append({"year": sess.year, "r": (e_px - tp_px - spread) / rng})
                        pos = 0; break
        if pos != 0:
            x_px = float(win["close"].iloc[-1])
            trades.append({"year": sess.year, "r": (pos * (x_px - e_px) - spread) / rng})
    return pd.DataFrame(trades)


def main():
    print("Loading US100 M5 (2018-2026) & XAUUSD M5 (2010-2026)...")
    nq = load_bidask_concat("usatechidxusd_m5")
    au = load_bidask_concat("xauusd_m5")

    print("\n================ S004: TURTLE SOUP LITERAL (PDF Ch. 6) ================")
    for probe in ["2sess", "3r5s"]:
        ts = run_turtle_soup_literal(nq, probe=probe, offset_pts=10.0)
        e1 = ts[(ts["year"] >= 2018) & (ts["year"] <= 2020)]["r"].to_numpy()
        e3 = ts[(ts["year"] >= 2021) & (ts["year"] <= 2026)]["r"].to_numpy()
        summarize_trades(e1, f"OURS E1 2018-20 {probe}")
        summarize_trades(e3, f"OURS E3 2021-26 {probe}")
    print("  PDF E1 2018-20 2sess: N=39 | WR=10.3% | PF=0.23 | SumR=-27.77R | MaxDD=28.11R")
    print("  PDF E1 2018-20 3r5s:  N=39 | WR=15.4% | PF=0.53 | SumR=-15.88R | MaxDD=21.71R")
    print("  PDF E3 2021-26 2sess: N=81 | WR= 8.6% | PF=0.34 | SumR=-50.12R | MaxDD=59.91R")
    print("  PDF E3 2021-26 3r5s:  N=81 | WR=34.6% | PF=1.40 | SumR=+22.16R | MaxDD=12.23R")

    print("\n================ S004: D1 DESCENDANT PARENT (PDF Ch. 14, 2020-2026) ================")
    dd = run_turtle_d1_descendant(nq, start_yr=2020, lot=0.20, swap_per_night_usd=-8.75)
    print(f"  OURS 2020-Jul26: N={len(dd)} | Gross=${dd['gross'].sum():+,.0f} | Swap=${dd['swap'].sum():+,.0f} | Net=${dd['net'].sum():+,.0f} | Hold={dd['hold_d'].mean():.1f}d")
    print(f"  PDF  2020-Jul26: N=213 | Gross=+$1,775 | Swap=-$1,865 | Net=-$90 | Hold=7.1d")

    print("\n================ S005: ORB 30-MIN (Video 08 Day 30, 2021-2026) ================")
    for or_m, sma, lbl in [
        (5, False, "Raw 5m  2021-24"),
        (15, False, "Raw 15m 2021-24"),
        (30, False, "Raw 30m 2021-24"),
        (30, True, "30m+SMA20"),
    ]:
        orb = run_orb(nq, or_minutes=or_m, use_sma20=sma, start_yr=2021, end_yr=2026)
        if sma:
            summarize_trades(orb[orb["year"] <= 2024]["r"].to_numpy(), f"{lbl} IS  2021-24")
            summarize_trades(orb[orb["year"] >= 2025]["r"].to_numpy(), f"{lbl} OOS 2025-26")
        else:
            summarize_trades(orb[orb["year"] <= 2024]["r"].to_numpy(), lbl)
    # Also check 2018-2020 (Day 38 claim: loses before 2021)
    orb_pre = run_orb(nq, or_minutes=30, use_sma20=True, start_yr=2018, end_yr=2020)
    summarize_trades(orb_pre["r"].to_numpy(), "30m+SMA20 PRE 2018-20")
    print("  PDF/Vid Raw 5m:  WR=31% PF=1.15 | 15m: WR=41% | 30m: WR=47% PF=1.21")
    print("  PDF/Vid 30m+SMA20: WR=53% | IS(2021-24) PF=1.50 | OOS(2025-26) PF=1.62")

    print("\n================ S014: AI DETECTIVE GOLD LONDON BO (Vid 04, 2010-2016) ================")
    s14_0 = run_s014_gold_london_bo(au, start_yr=2010, end_yr=2016, spread=0.0, tp_mult=1.8)
    s14_sp = run_s014_gold_london_bo(au, start_yr=2010, end_yr=2016, spread=0.40, tp_mult=1.8)
    summarize_trades(s14_0["r"].to_numpy(), "OURS 2010-16 NO spread")
    summarize_trades(s14_sp["r"].to_numpy(), "OURS 2010-16 $0.40 spread")
    print("  Vid 04 (2006-2016, NO spread): €10k -> €27k (+169%)")

    out = {
        "s004_d1_desc_n": len(dd),
        "s004_d1_desc_gross": round(float(dd["gross"].sum()), 2),
        "s005_sma20_is_n": int((run_orb(nq, 30, True, 2021, 2024)["r"].count())),
        "s014_nospread_r": round(float(s14_0["r"].sum()), 2),
        "s014_spread_r": round(float(s14_sp["r"].sum()), 2),
    }
    (REPORTS / "w69_match_s004_s005_s014.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
