"""W71: Exact S001 Tokyo Coil replication using uploaded events.csv +
S005 ORB30 SMA20 filter gap diagnosis.

Uses official macro events from /home/antigravity/upload/0f74f00e-6cd6-45c9-9bbc-aa761f1d4dea/events.csv
(3,168 events, 2009-06 to 2026-12) for the exact Tokyo Coil Rule 5 exit:
"Close the trade at 12:00 noon New York. If a high-impact US release is scheduled
before noon and after the entry, close one minute before that release instead."
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from w68_match_s001_s003 import load_bidask_concat, PDF_TC_YEARLY_R

REPO = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
REPORTS = REPO / "reports"
EVENTS_CSV = Path("/home/antigravity/upload/0f74f00e-6cd6-45c9-9bbc-aa761f1d4dea/events.csv")


def load_usd_events(impacts: tuple[str, ...] = ("HIGH",)) -> dict[pd.Timestamp, list[pd.Timestamp]]:
    """Map NY calendar date (tz-naive midnight) -> sorted list of NY event timestamps before 12:00."""
    ev = pd.read_csv(EVENTS_CSV)
    ev = ev[(ev["currency"] == "USD") & (ev["impact"].isin(impacts))].copy()
    # datetime column is NY local time
    ev["ts_utc"] = pd.to_datetime(ev["datetime_utc"], utc=True)
    ev["ts_ny"] = ev["ts_utc"].dt.tz_convert("America/New_York")
    ev["mod"] = ev["ts_ny"].dt.hour * 60 + ev["ts_ny"].dt.minute
    ev = ev[ev["mod"] < 12 * 60].copy()
    ev["ny_date"] = ev["ts_ny"].dt.normalize().dt.tz_localize(None)
    out: dict[pd.Timestamp, list[pd.Timestamp]] = {}
    for d, g in ev.groupby("ny_date"):
        out[d] = sorted(g["ts_ny"].tolist())
    return out


def run_tokyo_coil_with_events(
    df_m5: pd.DataFrame,
    usd_events: dict[pd.Timestamp, list[pd.Timestamp]],
    fixed_cost_pips: float = 1.0,
    use_real_bidask: bool = False,
    exit_at_prev_bar: bool = True,
    stop_on_entry_bar: bool = False,
    buf_pips: float = 0.0,
) -> pd.DataFrame:
    ny = df_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["session"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    by_sess = {s: g for s, g in ny.groupby("session", sort=True)}

    valid_widths: list[float] = []
    trades = []
    news_exits = 0

    for sess, g in by_sess.items():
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
            # Determine session's morning date (sess + 1 day) for USD releases before noon
            am_date = sess + pd.Timedelta(days=1)
            day_events = usd_events.get(am_date, [])

            win = g[(g["mod"] >= 23 * 60) | (g["mod"] < 12 * 60)]
            direction = 0
            entry_px = stop_px = 0.0
            entry_ts = None
            exit_px = None
            exit_ts = None
            reason = ""
            news_cutoff = None

            buf = buf_pips * 0.01
            for ts_ny, row in win.iterrows():
                m = int(row["mod"])
                o, h, l = float(row["open"]), float(row["high"]), float(row["low"])
                ao = float(row["ask_open"]) if use_real_bidask else o
                ah = float(row["ask_high"]) if use_real_bidask else h
                if direction == 0:
                    if not (m >= 23 * 60 or m < 3 * 60):
                        break
                    hit_up = (ah if use_real_bidask else h) >= box_hi + buf
                    hit_dn = l <= box_lo - buf
                    if hit_up and hit_dn:
                        break
                    if hit_up:
                        direction = 1
                        entry_px = max(ao, box_hi + buf)
                        stop_px = box_lo
                        entry_ts = ts_ny
                    elif hit_dn:
                        direction = -1
                        entry_px = min(o, box_lo - buf)
                        stop_px = box_hi
                        entry_ts = ts_ny
                    if direction != 0:
                        # First high-impact USD release strictly after entry and before 12:00 NY
                        for ev_ts in day_events:
                            if ev_ts > entry_ts:
                                news_cutoff = ev_ts - pd.Timedelta(minutes=1)
                                break
                        if stop_on_entry_bar:
                            if direction == 1 and l <= stop_px:
                                exit_px = min(o, stop_px); exit_ts = ts_ny; reason = "sl_entry"; break
                            if direction == -1 and ah >= stop_px:
                                exit_px = max(ao, stop_px); exit_ts = ts_ny; reason = "sl_entry"; break
                else:
                    # Check news cutoff BEFORE evaluating this bar if bar starts >= news_cutoff
                    if news_cutoff is not None and ts_ny >= news_cutoff:
                        exit_ts = ts_ny
                        exit_px = o if direction == 1 else ao
                        reason = "news"
                        news_exits += 1
                        break
                    if direction == 1:
                        if l <= stop_px:
                            exit_px = min(o, stop_px); exit_ts = ts_ny; reason = "sl"; break
                    else:
                        if ah >= stop_px:
                            exit_px = max(ao, stop_px); exit_ts = ts_ny; reason = "sl"; break

            if direction != 0:
                if exit_px is None:
                    if news_cutoff is not None:
                        nb = g[g.index >= news_cutoff]
                        if len(nb):
                            exit_ts = nb.index[0]
                            exit_px = float(nb["open"].iloc[0]) if direction == 1 else (float(nb["ask_open"].iloc[0]) if use_real_bidask else float(nb["open"].iloc[0]))
                            reason = "news"
                            news_exits += 1
                    if exit_px is None:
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
                cost_pips = 0.70 if use_real_bidask else fixed_cost_pips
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

    out = pd.DataFrame(trades)
    out.attrs["news_exits"] = news_exits
    return out


def stats_tc(tdf: pd.DataFrame, label: str, use_brake: bool = False):
    rs = tdf["r"].to_numpy()
    n = len(rs)
    if n == 0:
        return {}
    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    wr = len(wins) / n * 100.0
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) else 999.0
    avg_w = float(wins.mean()) if len(wins) else 0.0
    avg_l = float(losses.mean()) if len(losses) else 0.0
    tot_r = float(rs.sum())

    # Equity curve with optional -4R/20 brake
    eq = 100000.0
    peak = eq
    max_dd = 0.0
    hist: list[float] = []
    for r in rs:
        risk = 0.005 if (use_brake and len(hist) >= 20 and sum(hist[-20:]) < -4.0) else 0.01
        eq *= (1.0 + risk * r)
        hist.append(float(r))
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0
        if dd > max_dd:
            max_dd = dd
    comp_ret = (eq / 100000.0 - 1.0) * 100.0
    cum = np.cumsum(rs)
    pk_r = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd_r = float(np.max(pk_r - cum))
    print(f"  [{label}] N={n} | WR={wr:.1f}% | PF={pf:.2f} | SumR={tot_r:+.1f}R | AvgW={avg_w:+.2f}R AvgL={avg_l:+.2f}R | Comp={comp_ret:+.1f}% DD={max_dd:.1f}% | DDr={max_dd_r:.1f}R")
    return {"n": n, "wr": round(wr, 2), "pf": round(pf, 3), "sum_r": round(tot_r, 2), "avg_w": round(avg_w, 3), "avg_l": round(avg_l, 3), "comp_ret": round(comp_ret, 1), "max_dd": round(max_dd, 1), "max_dd_r": round(max_dd_r, 1)}


def test_s005_sma20_variants():
    print("\n================ S005: ORB30 SMA20 GAP DIAGNOSIS ================")
    nq = load_bidask_concat("usatechidxusd_m5")
    ny = nq.copy()
    ny.index = ny.index.tz_convert("America/New_York")

    # 24h daily bars (session 17:00 NY -> 16:55 NY)
    ny["sess24"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    d24 = ny.groupby("sess24").agg(close24=("close", "last"))
    d24["sma20_24"] = d24["close24"].rolling(20).mean().shift(1)
    d24["c24_prev"] = d24["close24"].shift(1)

    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    daily["sma20"] = daily["close"].rolling(20).mean().shift(1)
    daily["ema20"] = daily["close"].ewm(span=20, adjust=False).mean().shift(1)
    daily["sma20_slope"] = daily["sma20"] - daily["sma20"].shift(5)
    daily["prev_c"] = daily["close"].shift(1)
    daily["sma20_24"] = d24["sma20_24"].reindex(daily.index, method="ffill")
    daily["c24_prev"] = d24["c24_prev"].reindex(daily.index, method="ffill")
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    def run(mode, tp_r=None, sl_frac=1.0, ent_cutoff_mod=15 * 60 + 50, rng_cap=None, trail_r=None, cost=1.0):
        or_hist = []
        rows = []
        for d, row in daily.iterrows():
            if d.year < 2021:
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
            med = float(np.median(or_hist[-20:])) if len(or_hist) >= 10 else orng
            or_hist.append(orng)
            if rng_cap is not None and orng > rng_cap * med:
                continue
            if pd.isna(row["sma20"]):
                continue
            if mode == "rth_sma20":
                al = float(row["prev_c"]) > float(row["sma20"])
                ash = float(row["prev_c"]) < float(row["sma20"])
            elif mode == "24h_sma20":
                if pd.isna(row["sma20_24"]): continue
                al = float(row["c24_prev"]) > float(row["sma20_24"])
                ash = float(row["c24_prev"]) < float(row["sma20_24"])
            elif mode == "rth_sma20_slope":
                al = float(row["prev_c"]) > float(row["sma20"]) and float(row["sma20_slope"]) > 0
                ash = float(row["prev_c"]) < float(row["sma20"]) and float(row["sma20_slope"]) < 0
            elif mode == "ema20":
                al = float(row["prev_c"]) > float(row["ema20"])
                ash = float(row["prev_c"]) < float(row["ema20"])
            elif mode == "rth_sma20_longonly":
                al = float(row["prev_c"]) > float(row["sma20"])
                ash = False
            elif mode == "rth_sma20_not_touch":
                # Only if price is clearly above/below by >= 0.5%
                al = float(row["prev_c"]) > float(row["sma20"]) * 1.005
                ash = float(row["prev_c"]) < float(row["sma20"]) * 0.995
            elif mode == "rth_sma20_25_dist":
                al = float(row["prev_c"]) > float(row["sma20"])
                ash = float(row["prev_c"]) < float(row["sma20"]) * 0.985
            elif mode == "or_mid_sma20":
                al = (oh + ol) / 2.0 > float(row["sma20"])
                ash = (oh + ol) / 2.0 < float(row["sma20"])
            else:
                al, ash = True, True

            pos = 0; e_px = sl_px = tp_px = best = 0.0
            risk = orng * sl_frac
            for _, b in after.iterrows():
                m = int(b["mod"])
                bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
                if pos == 0:
                    if m >= ent_cutoff_mod:
                        break
                    if al and bh >= oh:
                        pos = 1; e_px = max(bo, oh); sl_px = e_px - risk
                        tp_px = (e_px + tp_r * risk) if tp_r else None; best = e_px
                    elif ash and bl <= ol:
                        pos = -1; e_px = min(bo, ol); sl_px = e_px + risk
                        tp_px = (e_px - tp_r * risk) if tp_r else None; best = e_px
                else:
                    if pos == 1:
                        if trail_r and bh > best:
                            best = bh
                            sl_px = max(sl_px, best - trail_r * risk)
                        if bl <= sl_px: rows.append({"y": d.year, "r": (min(bo, sl_px) - e_px - cost) / risk}); pos = 0; break
                        if tp_px and bh >= tp_px: rows.append({"y": d.year, "r": (tp_px - e_px - cost) / risk}); pos = 0; break
                    else:
                        if trail_r and bl < best:
                            best = bl
                            sl_px = min(sl_px, best + trail_r * risk)
                        if bh >= sl_px: rows.append({"y": d.year, "r": (e_px - max(bo, sl_px) - cost) / risk}); pos = 0; break
                        if tp_px and bl <= tp_px: rows.append({"y": d.year, "r": (e_px - tp_px - cost) / risk}); pos = 0; break
            if pos != 0:
                rows.append({"y": d.year, "r": (pos * (float(after["close"].iloc[-1]) - e_px) - cost) / risk})
        df_r = pd.DataFrame(rows)
        iis = df_r[df_r["y"] <= 2024]["r"].to_numpy()
        oos = df_r[df_r["y"] >= 2025]["r"].to_numpy()
        def fmt(a):
            if len(a) == 0: return "N=0"
            w, l = a[a > 0], a[a <= 0]
            return f"N={len(a):3d} WR={len(w)/len(a)*100:4.1f}% PF={w.sum()/abs(l.sum()):.2f}"
        print(f"  {mode:20s} tp={str(tp_r):4s} cut={ent_cutoff_mod//60:02d}:{ent_cutoff_mod%60:02d} cap={str(rng_cap):4s} trl={str(trail_r):4s} | IS {fmt(iis)} | OOS {fmt(oos)}")
        return {"mode": mode, "is_pf": round(float(iis[iis>0].sum()/abs(iis[iis<=0].sum())), 3), "oos_pf": round(float(oos[oos>0].sum()/abs(oos[oos<=0].sum())), 3)}

    res = []
    res.append(run("rth_sma20"))
    res.append(run("24h_sma20"))
    res.append(run("ema20"))
    res.append(run("rth_sma20_slope"))
    res.append(run("or_mid_sma20"))
    res.append(run("rth_sma20_longonly"))
    res.append(run("rth_sma20_not_touch"))
    res.append(run("rth_sma20", ent_cutoff_mod=11 * 60))
    res.append(run("rth_sma20", ent_cutoff_mod=12 * 60))
    res.append(run("rth_sma20", ent_cutoff_mod=13 * 60))
    res.append(run("rth_sma20", tp_r=2.0))
    res.append(run("rth_sma20", tp_r=3.0))
    res.append(run("rth_sma20", rng_cap=1.3))
    res.append(run("rth_sma20", rng_cap=1.5))
    res.append(run("rth_sma20", trail_r=1.5))
    res.append(run("rth_sma20", trail_r=2.0))
    res.append(run("rth_sma20_slope", ent_cutoff_mod=12 * 60))
    res.append(run("or_mid_sma20", ent_cutoff_mod=12 * 60))
    print("  TARGET Vid 08: 30m+SMA20 WR=53% | IS PF=1.50 | OOS PF=1.62")
    return res


def main():
    print("Loading USDJPY M1 bid/ask (2016-2026)...")
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m5 = uj_m1.resample("5min", label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "spread": "median",
        "ask_open": "first", "ask_high": "max", "ask_low": "min", "ask_close": "last",
    }).dropna(subset=["open", "close", "ask_open", "ask_high"])

    print("\n================ S001: TOKYO COIL C1 + EXACT events.csv ================")
    ev_high = load_usd_events(("HIGH",))
    ev_hm = load_usd_events(("HIGH", "MEDIUM"))
    print(f"  USD morning dates: HIGH={len(ev_high)} | HIGH+MEDIUM={len(ev_hm)}")

    configs = [
        ("HIGH fixed 1.0p (no brake)", ev_high, 1.0, False, False, False),
        ("HIGH fixed 1.0p (+brake)",   ev_high, 1.0, False, False, True),
        ("HIGH REAL bid/ask (+brake)", ev_high, 0.7, True,  False, True),
        ("HIGH+MED fixed 1.0p (+brake)", ev_hm, 1.0, False, False, True),
        ("HIGH fixed 1.0p SL_entrybar (+brake)", ev_high, 1.0, False, True, True),
    ]
    summary_out = {}
    for lbl, evmap, cp, real_ba, sl_eb, brk in configs:
        tdf = run_tokyo_coil_with_events(uj_m5, evmap, fixed_cost_pips=cp, use_real_bidask=real_ba, stop_on_entry_bar=sl_eb)
        print(f"\n--- {lbl} (news_exits={tdf.attrs['news_exits']}) ---")
        s_full = stats_tc(tdf, "FULL 2016-Aug26", use_brake=brk)
        s_uns = stats_tc(tdf[tdf["year"] >= 2024], "UNSEEN 2024-Aug26", use_brake=brk)
        summary_out[lbl] = {"full": s_full, "unseen": s_uns, "news_exits": tdf.attrs["news_exits"]}
        if lbl == "HIGH fixed 1.0p (+brake)":
            print("  Yearly R (Ours HIGH+events.csv | PDF):")
            for y in range(2016, 2027):
                r_y = float(tdf[tdf["year"] == y]["r"].sum())
                print(f"    {y}: {r_y:+6.1f}R | PDF {PDF_TC_YEARLY_R[y]:+5.1f}R | diff={r_y - PDF_TC_YEARLY_R[y]:+5.1f}R")

    print("\n  PDF 2024-Aug26: N=307 | WR=42.3% | PF=1.29 | Comp=+46.7% | DD=11.5% | AvgW=+1.54R AvgL=-0.87R")
    print("  PDF 2016-Sep26: N=1226 | WR=43.2% | PF=1.27 | Comp=+435.0% | EqDD=28.6% | BalDD=23.8%")

    s005_res = test_s005_sma20_variants()
    out = {"s001_events": summary_out, "s005_variants": s005_res}
    (REPORTS / "w71_s001_exact_events_and_s005_sma20.json").write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {REPORTS / 'w71_s001_exact_events_and_s005_sma20.json'}")


if __name__ == "__main__":
    main()
