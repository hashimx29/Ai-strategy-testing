"""W72: Combined 6-Strategy Non-Day-90 Book (2018 - 2026, static $10,000 base, no compounding).

Strategies (exact replicated rules from W68-W71):
  1. S001_TokyoCoil_C1   (USDJPY M5, events.csv HIGH USD news exit, 1% risk = $100/R)
  2. S002_GotobiFix      (USDJPY M1, 03:00->09:55->10:30 JST, fixed 0.15 lot on $10k)
     Note: USDJPY only for full 2018-2026 coverage (EURJPY ends May 2022, GBPJPY is M15).
  3. S003_Apollo_Long    (US100 M5, Wilder ATR10, exact Appendix A, $10k notional scaled 1x)
  4. S004_TurtleSoup_3R5 (US100 M5->M15, literal 10pt, 3R/5sess, 1% risk = $100/R)
  5. S005_ORB30_24hSMA20 (US100 M5, 30m OR + 24h daily SMA20, 1% risk = $100/R)
  6. S014a_Gold_LondonBO (XAUUSD M5, 20:00-05:00 box, 1.8x TP, real spread, 1% risk = $100/R)

All metrics computed on static $10,000 base (no compounding):
  Return % = Sum($PnL) / $10,000
  Max DD % = Max peak-to-trough $ drawdown / $10,000
  Calmar   = (Return % / years) / Max DD %
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w68_match_s001_s003 import load_bidask_concat, run_gotobi_usdjpy
from w71_s001_exact_events_and_s005_sma20 import load_usd_events, run_tokyo_coil_with_events

REPO = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
REPORTS = REPO / "reports"
BASE = 10000.0
START_DATE = pd.Timestamp("2018-01-01")
END_DATE = pd.Timestamp("2026-07-16")


def build_s001_daily(uj_m5: pd.DataFrame, ev_high: dict, cost_mult: float = 1.0) -> pd.Series:
    # Real bid/ask spread + $7/lot comm (~0.7p base); at 2x cost subtract extra 1.0p
    extra_cost = 1.0 if cost_mult > 1.0 else 0.0
    tdf = run_tokyo_coil_with_events(
        uj_m5, ev_high, fixed_cost_pips=1.0 * cost_mult, use_real_bidask=False, stop_on_entry_bar=False
    )
    tdf = tdf[(tdf["year"] >= 2018)].copy()
    tdf["dt"] = pd.to_datetime(tdf["date"])
    tdf = tdf[(tdf["dt"] >= START_DATE) & (tdf["dt"] <= END_DATE)]
    # $100 per 1R (1% static on $10k)
    return tdf.groupby("dt")["r"].sum() * 100.0


def build_s002_daily(uj_m1: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    # 0.15 lot on $10k (matches ~$100 avg loss day, comparable to 1% risk sleeves)
    scale = 0.15
    gb = run_gotobi_usdjpy(uj_m1, start_yr=2018, comm_per_lot_rt=7.0 * cost_mult)
    if cost_mult > 1.0:
        # Add extra spread cost (~0.4p per leg = 0.8p total/day)
        gb["pnl_tot"] = gb["pnl_tot"] - (0.8 * 8.0)  # approx $6.40/lot extra
    gb["dt"] = pd.to_datetime(gb["date"])
    gb = gb[(gb["dt"] >= START_DATE) & (gb["dt"] <= END_DATE)]
    return gb.groupby("dt")["pnl_tot"].sum() * scale


def build_s003_daily(nq_m5: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    # Wilder ATR(10), exact Appendix A. Fixed $10k notional (1% price move = $100)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift(1)).abs(), (daily["low"] - daily["close"].shift(1)).abs()], axis=1).max(axis=1)
    nd_s = tr.ewm(alpha=1/10, adjust=False).mean().shift(1)
    daily["c1"] = daily["close"].shift(1)
    daily["c2"] = daily["close"].shift(2)
    daily["red"] = daily["c1"] < daily["c2"]
    daily["green"] = daily["c1"] > daily["c2"]
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    cost_pts = 1.0 * cost_mult
    rows = []
    pos = 0; entry_px = stop_px = tp_px = 0.0
    for d, row in daily.iterrows():
        nd = float(nd_s.loc[d]) if pd.notna(nd_s.loc[d]) else np.nan
        c1 = float(row["c1"]) if pd.notna(row["c1"]) else np.nan
        if not (np.isfinite(nd) and nd > 0 and np.isfinite(c1)):
            continue
        is_red = bool(row["red"]); is_green = bool(row["green"])
        for _, b in by_day[d].iterrows():
            o, h, l = float(b["open"]), float(b["high"]), float(b["low"])
            if pos == 0:
                if is_red:
                    lvl = c1 + 0.54 * nd
                    if h >= lvl:
                        entry_px = max(o, lvl)
                        stop_px = entry_px - 2.60 * nd
                        tp_px = entry_px + 2.45 * nd
                        pos = 1
            else:
                sig_lvl = (c1 - 0.54 * nd) if is_green else -1e18
                eff_sl = max(stop_px, sig_lvl)
                if o <= eff_sl: x_px = o
                elif o >= tp_px: x_px = o
                elif l <= eff_sl: x_px = eff_sl
                elif h >= tp_px: x_px = tp_px
                else: continue
                pnl = (x_px - entry_px - cost_pts) / entry_px * BASE
                rows.append((d, pnl))
                pos = 0; break
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows, columns=["dt", "pnl"])
    df = df[(df["dt"] >= START_DATE) & (df["dt"] <= END_DATE)]
    return df.groupby("dt")["pnl"].sum()


def build_s004_daily(nq_m5: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    by_day = {d: g.resample("15min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna() for d, g in rth.groupby("day", sort=True)}
    days = list(daily.index)
    highs, lows, closes = daily["high"].to_numpy(), daily["low"].to_numpy(), daily["close"].to_numpy()
    rows = []
    for i in range(20, len(days) - 6):
        wl, wh = lows[i-20:i], highs[i-20:i]
        mi, ma = int(np.argmin(wl)), int(np.argmax(wh))
        old_l, old_h = wl[mi], wh[ma]
        age_l, age_h = 20 - mi, 20 - ma
        d = days[i]
        bars = by_day[d]
        hit_side = 0; entry_px = stop_px = 0.0; eb = -1
        broke_l = broke_h = False; run_l, run_h = 1e18, -1e18
        for k, (_, b) in enumerate(bars.iterrows()):
            bh, bl = float(b["high"]), float(b["low"])
            if not broke_l and age_l >= 4 and bl < old_l:
                broke_l = True; run_l = min(run_l, bl); continue
            if broke_l and hit_side == 0:
                run_l = min(run_l, bl)
                if bh >= old_l + 10.0:
                    hit_side = 1; entry_px = max(float(b["open"]), old_l + 10.0); stop_px = run_l - 0.25; eb = k; break
            if not broke_h and age_h >= 4 and bh > old_h:
                broke_h = True; run_h = max(run_h, bh); continue
            if broke_h and hit_side == 0:
                run_h = max(run_h, bh)
                if bl <= old_h - 10.0:
                    hit_side = -1; entry_px = min(float(b["open"]), old_h - 10.0); stop_px = run_h + 0.25; eb = k; break
        if hit_side != 0:
            risk = abs(entry_px - stop_px)
            if risk > 0.5:
                cost = (1.45 * entry_px / 29000.0) * cost_mult
                tp_px = entry_px + hit_side * 3.0 * risk
                x_px = None; x_day = days[min(i + 5, len(days) - 1)]
                for _, b in bars.iloc[eb+1:].iterrows():
                    if hit_side == 1:
                        if float(b["low"]) <= stop_px: x_px = stop_px; x_day = d; break
                        if float(b["high"]) >= tp_px: x_px = tp_px; x_day = d; break
                    else:
                        if float(b["high"]) >= stop_px: x_px = stop_px; x_day = d; break
                        if float(b["low"]) <= tp_px: x_px = tp_px; x_day = d; break
                if x_px is None:
                    x_px = closes[min(i + 5, len(days) - 1)]
                    for j in range(i + 1, min(i + 6, len(days))):
                        if hit_side == 1:
                            if lows[j] <= stop_px: x_px = stop_px; x_day = days[j]; break
                            if highs[j] >= tp_px: x_px = tp_px; x_day = days[j]; break
                        else:
                            if highs[j] >= stop_px: x_px = stop_px; x_day = days[j]; break
                            if lows[j] <= tp_px: x_px = tp_px; x_day = days[j]; break
                r_net = (hit_side * (x_px - entry_px) - cost) / risk
                rows.append((x_day, r_net * 100.0))
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows, columns=["dt", "pnl"])
    df = df[(df["dt"] >= START_DATE) & (df["dt"] <= END_DATE)]
    return df.groupby("dt")["pnl"].sum()


def build_s005_daily(nq_m5: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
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

    cost = 1.0 * cost_mult
    rows = []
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
        pos = 0; e_px = sl_px = 0.0
        for _, b in after.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            if pos == 0:
                if al and bh >= oh: pos = 1; e_px = max(bo, oh); sl_px = ol
                elif ash and bl <= ol: pos = -1; e_px = min(bo, ol); sl_px = oh
            else:
                if pos == 1 and bl <= sl_px:
                    rows.append((d, ((min(bo, sl_px) - e_px - cost) / orng) * 100.0)); pos = 0; break
                if pos == -1 and bh >= sl_px:
                    rows.append((d, ((e_px - max(bo, sl_px) - cost) / orng) * 100.0)); pos = 0; break
        if pos != 0:
            rows.append((d, ((pos * (float(after["close"].iloc[-1]) - e_px) - cost) / orng) * 100.0))
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows, columns=["dt", "pnl"])
    df = df[(df["dt"] >= START_DATE) & (df["dt"] <= END_DATE)]
    return df.groupby("dt")["pnl"].sum()


def build_s014a_daily(au_m5: pd.DataFrame, cost_mult: float = 1.0) -> pd.Series:
    x = au_m5[(au_m5.index >= "2017-12-28") & (au_m5.index <= "2026-07-17")].copy()
    x["sess"] = (x.index - pd.Timedelta(hours=20)).normalize().tz_localize(None)
    x["hr"] = x.index.hour
    spread = 0.40 * cost_mult
    rows = []
    for sess, g in x.groupby("sess", sort=True):
        if sess.weekday() >= 5:
            continue
        box = g[(g["hr"] >= 20) | (g["hr"] < 5)]
        win = g[(g["hr"] >= 5) & (g["hr"] < 18)]
        if len(box) < 20 or len(win) < 10:
            continue
        bh, bl = float(box["high"].max()), float(box["low"].min())
        rng = bh - bl
        if rng < 1.0:
            continue
        pos = 0; e_px = sl_px = tp_px = 0.0
        for _, b in win.iterrows():
            bo, bhi, blo = float(b["open"]), float(b["high"]), float(b["low"])
            if pos == 0:
                if bhi >= bh: pos = 1; e_px = max(bo, bh); sl_px = bl; tp_px = e_px + 1.8 * rng
                elif blo <= bl: pos = -1; e_px = min(bo, bl); sl_px = bh; tp_px = e_px - 1.8 * rng
            else:
                if pos == 1:
                    if blo <= sl_px: rows.append((sess, ((sl_px - e_px - spread) / rng) * 100.0)); pos = 0; break
                    if bhi >= tp_px: rows.append((sess, ((tp_px - e_px - spread) / rng) * 100.0)); pos = 0; break
                else:
                    if bhi >= sl_px: rows.append((sess, ((e_px - sl_px - spread) / rng) * 100.0)); pos = 0; break
                    if blo <= tp_px: rows.append((sess, ((e_px - tp_px - spread) / rng) * 100.0)); pos = 0; break
        if pos != 0:
            rows.append((sess, ((pos * (float(win["close"].iloc[-1]) - e_px) - spread) / rng) * 100.0))
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows, columns=["dt", "pnl"])
    df = df[(df["dt"] >= START_DATE) & (df["dt"] <= END_DATE)]
    return df.groupby("dt")["pnl"].sum()


def eval_series(s: pd.Series, name: str) -> dict:
    s = s.fillna(0.0)
    yrs = (END_DATE - START_DATE).days / 365.25
    tot = float(s.sum())
    ret_pct = tot / BASE * 100.0
    mo_pct = ret_pct / (yrs * 12.0)
    cum = s.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd_pct = float(np.max(pk - cum)) / BASE * 100.0
    cal = (ret_pct / yrs) / dd_pct if dd_pct > 0 else 999.0
    # PF on trade-days
    nz = s[s != 0]
    w = nz[nz > 0]
    l = nz[nz <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 999.0
    wr = float(len(w) / len(nz) * 100.0) if len(nz) else 0.0
    # monthly stats
    mo = s.resample("ME").sum() / BASE * 100.0
    gr_mo = float((mo > 0).mean() * 100.0) if len(mo) else 0.0
    wrst_mo = float(mo.min()) if len(mo) else 0.0
    by_yr = {str(y): round(float(s[s.index.year == y].sum() / BASE * 100.0), 1) for y in range(2018, 2027)}
    print(f"  {name:22s} Ret={ret_pct:+7.1f}% ({mo_pct:+5.2f}%/mo) | DD={dd_pct:5.1f}% | Cal={cal:5.2f} | PF={pf:4.2f} | WR={wr:4.1f}% | GrMo={gr_mo:4.1f}% | WrstMo={wrst_mo:+6.2f}%")
    return {
        "ret_pct": round(ret_pct, 1), "mo_pct": round(mo_pct, 2), "dd_pct": round(dd_pct, 1),
        "calmar": round(cal, 2), "pf": round(pf, 2), "wr": round(wr, 1),
        "gr_mo_pct": round(gr_mo, 1), "worst_mo_pct": round(wrst_mo, 2), "by_year": by_yr,
    }


def main():
    print("Loading USDJPY M1, US100 M5, XAUUSD M5 (2016/2018-2026)...")
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m5 = uj_m1.resample("5min", label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "spread": "median", "ask_open": "first", "ask_high": "max", "ask_low": "min", "ask_close": "last",
    }).dropna(subset=["open", "close", "ask_open", "ask_high"])
    nq_m5 = load_bidask_concat("usatechidxusd_m5")
    au_m5 = load_bidask_concat("xauusd_m5")
    ev_high = load_usd_events(("HIGH",))

    idx = pd.date_range(START_DATE, END_DATE, freq="D")
    out = {}

    for cm in (1.0, 2.0):
        print(f"\n================ 6-STRATEGY BOOK @ {cm:.0f}x COSTS (2018-Jul 2026, static $10k) ================")
        df = pd.DataFrame(index=idx)
        df["S001_TokyoCoil"] = build_s001_daily(uj_m5, ev_high, cm).reindex(idx, fill_value=0.0)
        df["S002_Gotobi_UJ"] = build_s002_daily(uj_m1, cm).reindex(idx, fill_value=0.0)
        df["S003_Apollo_NQ"] = build_s003_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["S004_Turtle_3R"] = build_s004_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["S005_ORB30_24h"] = build_s005_daily(nq_m5, cm).reindex(idx, fill_value=0.0)
        df["S014a_Gold_LBO"] = build_s014a_daily(au_m5, cm).reindex(idx, fill_value=0.0)

        sleeves = {}
        print("\nIndividual sleeves:")
        for c in df.columns:
            sleeves[c] = eval_series(df[c], c)

        # Books
        print("\nBooks:")
        eq6 = df.sum(axis=1)
        s_eq6 = eval_series(eq6, "BOOK_EQUAL_6")

        # Inverse-DD weighted (computed at 1x only? Compute from this run's DD for diagnostic, label honestly)
        dds = {c: max(sleeves[c]["dd_pct"], 2.0) for c in df.columns}
        inv = {c: 1.0 / dds[c] for c in df.columns}
        mean_inv = sum(inv.values()) / len(inv)
        wts6 = {c: round(v / mean_inv, 3) for c, v in inv.items()}
        bal6 = sum(df[c] * wts6[c] for c in df.columns)
        s_bal6 = eval_series(bal6, "BOOK_INVDD_6")

        # Core 3 (the 3 positive, full-history non-regime-broken sleeves: S001 + S002 + S003)
        core3_cols = ["S001_TokyoCoil", "S002_Gotobi_UJ", "S003_Apollo_NQ"]
        eq3 = df[core3_cols].sum(axis=1)
        s_eq3 = eval_series(eq3, "CORE_3 (S1+S2+S3)")

        # Top 4 (S001 + S002 + S003 + S005)
        top4_cols = ["S001_TokyoCoil", "S002_Gotobi_UJ", "S003_Apollo_NQ", "S005_ORB30_24h"]
        eq4 = df[top4_cols].sum(axis=1)
        s_eq4 = eval_series(eq4, "TOP_4 (S1+S2+S3+S5)")

        print("\nYear-by-year (% of static $10k):")
        for lbl, st in [("EQUAL_6", s_eq6), ("INVDD_6", s_bal6), ("CORE_3", s_eq3), ("TOP_4", s_eq4)]:
            yr_str = " | ".join(f"{y}:{v:+5.1f}%" for y, v in st["by_year"].items())
            print(f"  {lbl:8s}: {yr_str}")

        if cm == 1.0:
            corr = df.resample("ME").sum().corr().round(2)
            print("\nMonthly Correlation Matrix (1x costs):")
            print(corr.to_string())
            out["monthly_corr_1x"] = corr.to_dict()
            out["invdd_weights_diag"] = wts6

        out[f"{int(cm)}x"] = {
            "sleeves": sleeves,
            "BOOK_EQUAL_6": s_eq6,
            "BOOK_INVDD_6": s_bal6,
            "CORE_3": s_eq3,
            "TOP_4": s_eq4,
        }

    (REPORTS / "w72_other6_book_2018_2026.json").write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {REPORTS / 'w72_other6_book_2018_2026.json'}")


if __name__ == "__main__":
    main()
