"""W85: Exact Fee Breakdown (Spread, Commission, Slippage, Swap) for the Top 5 Most
Cost-Prone Sleeves from W84 strictly on 2021-01-01 .. 2026-07-16 (2018-2020 LOCKED).

Top 5 from W84:
  1. S014a_Gold_LBO  (60.1% of gross eaten)
  2. D90_7_Yen_FR    (45.5% of gross eaten)
  3. D90_3_Lon_BO    (45.2% of gross eaten)
  4. D90_1_Gold_BO   (39.1% of gross eaten)
  5. S002_Gotobi_UJ  (37.8% of gross eaten)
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

from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.retweak_creator_frontrunner_and_book import _causal_pivots
from w68_match_s001_s003 import load_bidask_concat, gotobi_days
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, _sp

OUT_JSON = REPO_ROOT / "reports" / "w85_top5_fee_breakdown_2021_2026.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _agg_pm(name: str, trades) -> dict:
    # Filter strictly 2021-2026
    ts = [t for t in trades if START <= pd.Timestamp(t.exit_time) <= END]
    n = len(ts)
    gross = sum(float(t.gross_pnl_usd) for t in ts)
    sp = sum(float(t.spread_cost_usd) for t in ts)
    slp = sum(float(t.slippage_cost_usd) for t in ts)
    com = sum(float(t.commission_usd) for t in ts)
    swp = sum(float(t.swap_cost_usd) for t in ts)
    net = sum(float(t.net_pnl_usd) for t in ts)
    tot = sp + slp + com + swp
    nights = sum(int(t.overnight_nights) for t in ts)
    return {
        "sleeve": name,
        "trades": n,
        "total_nights": nights,
        "avg_nights": round(nights / n, 2) if n else 0.0,
        "gross_usd": round(gross, 2),
        "spread_usd": round(sp, 2),
        "commission_usd": round(com, 2),
        "slippage_usd": round(slp, 2),
        "swap_usd": round(swp, 2),
        "total_cost_usd": round(tot, 2),
        "net_usd": round(net, 2),
        "spread_pct": round(sp / tot * 100, 1) if tot > 0 else 0.0,
        "commission_pct": round(com / tot * 100, 1) if tot > 0 else 0.0,
        "slippage_pct": round(slp / tot * 100, 1) if tot > 0 else 0.0,
        "swap_pct": round(swp / tot * 100, 1) if tot > 0 else 0.0,
        "cost_pct_of_gross": round(tot / gross * 100, 1) if gross > 0 else 999.0,
    }


def fee_d90_1_gold_bo(au_m5: pd.DataFrame) -> dict:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBO85", 7, "backtester", BASE, max_trades_per_day_per_pair=6), eng)
    for tf in (30, 60, 240):
        df = _resamp(au_m5, tf)
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
        ub = mid + 3.2 * sd
        ema = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
        o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        i, n = 205, len(df)
        while i < n - 2:
            ai, u = float(a[i]), float(ub[i])
            if np.isfinite(ema[i]) and c[i] > float(ema[i]) and np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
                entry = float(o[i + 1]); sl = entry - 1.6 * ai
                cur_sl, peak = sl, entry
                x_idx = min(i + 84, n - 1); x_px, rsn = float(c[x_idx]), "time_84b"
                for j in range(i + 1, min(i + 85, n)):
                    hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), cur_sl, None)
                    if hit is not None: x_px, rsn, x_idx = hit[0], hit[1], j; break
                    if tf == 30:
                        peak = max(peak, float(h[j]))
                        cur_sl = max(cur_sl, peak - 2.5 * ai)
                ts_in = idxs[i + 1]
                if pm.request_signal_slot(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                    res = eng.execute_trade("XAUUSD", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return _agg_pm("D90_1_Gold_BO", pm.trades)


def fee_d90_3_lon_bo(uj_m15: pd.DataFrame) -> dict:
    d1 = _resamp(uj_m15, 1440)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in _atr(d1, 14).shift(1).items() if np.isfinite(v) and v > 0}
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBO85", 9, "backtester", BASE), eng)
    loc = uj_m15.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 19 * 60)]
        if len(asia) < 12 or len(lon) < 4: continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo; da = d1_map.get(d, 0.0)
        if not (0.12 <= rng <= 0.90) or da <= 0 or rng > 0.60 * da: continue
        trig, sl_px = hi + 0.15 * rng, hi - 0.50 * rng
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                entry = max(float(row["open"]), trig); t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod_19h"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None and ts2 > ts_l: x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC"); break
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, sp_v, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
                break
    return _agg_pm("D90_3_Lon_BO", pm.trades)


def fee_d90_7_yen_fr(uj_h1: pd.DataFrame, uj_m15: pd.DataFrame) -> dict:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YFR85", 13, "backtester", BASE, max_trades_per_day_per_pair=20), eng)
    atr = _atr(uj_h1, 14).shift(1).to_numpy()
    h_o, h_h, h_l, h_c, h_ns = uj_h1["open"].to_numpy(), uj_h1["high"].to_numpy(), uj_h1["low"].to_numpy(), uj_h1["close"].to_numpy(), uj_h1.index.asi8
    ph, pl_arr = _causal_pivots(h_h, h_l, 8, 4)
    m_o, m_h, m_l, m_c = uj_m15["open"].to_numpy(), uj_m15["high"].to_numpy(), uj_m15["low"].to_numpy(), uj_m15["close"].to_numpy()
    m_sp = uj_m15["spread"].to_numpy() if "spread" in uj_m15.columns else None
    m_idx, m_ns = uj_m15.index, uj_m15.index.asi8
    active_hi, active_lo = [], []
    i, n = 40, len(uj_h1)
    while i < n - 3:
        if np.isfinite(ph[i]): active_hi.append((float(ph[i]), i))
        if np.isfinite(pl_arr[i]): active_lo.append((float(pl_arr[i]), i))
        active_hi = [(p, ci) for (p, ci) in active_hi if (i - ci) <= 200 and h_h[i] < p]
        active_lo = [(p, ci) for (p, ci) in active_lo if (i - ci) <= 200 and h_l[i] > p]
        a = float(atr[i])
        if not (np.isfinite(a) and a > 0): i += 1; continue
        c_now, c_prev = float(h_c[i]), float(h_c[i - 1])
        hi_c = [(p - c_now, p) for (p, _) in active_hi if 0.05 * a <= (p - c_now) <= 1.5 * a]
        lo_c = [(c_now - p, p) for (p, _) in active_lo if 0.05 * a <= (c_now - p) <= 1.5 * a]
        dr, lvl, trig = 0, 0.0, 0.0
        if hi_c and c_now >= c_prev:
            _, lvl = min(hi_c, key=lambda x: x[0]); trig = lvl - 0.25 * a
            if h_h[i + 1] >= trig and h_o[i + 1] < lvl: dr = 1
        elif lo_c and c_now <= c_prev:
            _, lvl = min(lo_c, key=lambda x: x[0]); trig = lvl + 0.25 * a
            if h_l[i + 1] <= trig and h_o[i + 1] > lvl: dr = -1
        if dr == 0: i += 1; continue
        t0 = h_ns[i + 1]
        j0 = int(np.searchsorted(m_ns, t0, side="left"))
        j1 = int(np.searchsorted(m_ns, t0 + 3600 * 10**9, side="left"))
        ent_j, entry = -1, 0.0
        for j in range(j0, min(j1, len(m_o))):
            if dr == 1 and m_h[j] >= trig and m_o[j] < lvl: ent_j, entry = j, max(float(m_o[j]), trig); break
            if dr == -1 and m_l[j] <= trig and m_o[j] > lvl: ent_j, entry = j, min(float(m_o[j]), trig); break
        if ent_j < 0: i += 1; continue
        sl = entry - dr * 6.0 * a
        cur_sl, armed, peak = sl, False, entry
        arm_px = entry + dr * 1.00 * a
        end_j = min(int(np.searchsorted(m_ns, m_ns[ent_j] + 960 * 3600 * 10**9, side="right")), len(m_o) - 1)
        x_j, x_px, rsn = end_j, float(m_c[end_j]), "time_960h"
        for k in range(ent_j, end_j + 1):
            hit = eng.resolve_bar_exit(dr, float(m_o[k]), float(m_h[k]), float(m_l[k]), cur_sl, None)
            if hit is not None: x_px, rsn, x_j = hit[0], hit[1], k; break
            fav = float(m_h[k]) if dr == 1 else float(m_l[k])
            if dr * (fav - peak) > 0: peak = fav
            if not armed and dr * (fav - arm_px) >= 0:
                armed = True; be = entry + dr * 0.80 * a
                if dr * (be - cur_sl) > 0: cur_sl = be
            if armed:
                cand = peak - dr * 36.0 * a
                if dr * (cand - cur_sl) > 0: cur_sl = cand
        if dr == 1: active_hi = [(p, ci) for (p, ci) in active_hi if p != lvl]
        else: active_lo = [(p, ci) for (p, ci) in active_lo if p != lvl]
        ts_in, ts_out = m_idx[ent_j], m_idx[x_j]
        if pm.request_signal_slot(f"USDJPY_{ts_in.strftime('%Y-%m-%d_%H_%M')}", ts_in.strftime("%Y-%m-%d")):
            lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.0012)
            res = eng.execute_trade("USDJPY", dr, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, _sp(m_sp, ent_j), risk_usd_override=ru)
            pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
        i += 1
    return _agg_pm("D90_7_Yen_FR", pm.trades)


def fee_s002_gotobi(uj_m1: pd.DataFrame) -> dict:
    """Exact real M1 bid/ask spread + $7/lot RT commission per leg (2 legs/day), 0.15 lot on $10k, swap=$0."""
    tk = uj_m1[uj_m1.index >= START].copy()
    tk.index = tk.index.tz_convert("Asia/Tokyo")
    tk["jdate"] = tk.index.date
    tk["mod"] = tk.index.hour * 60 + tk.index.minute
    gd = gotobi_days(2021, 2026)
    lot = 0.15
    gross = sp_usd = com_usd = 0.0
    n_legs = 0
    for d, g in tk.groupby("jdate", sort=True):
        if d not in gd: continue
        b0 = g[g["mod"] == 180]; b1 = g[g["mod"] == 595]; b2 = g[g["mod"] == 630]
        if not (len(b0) and len(b1) and len(b2)): continue
        # Mid-to-mid gross vs bid/ask fill gives EXACT spread cost!
        e1_ask, e1_bid = float(b0["ask_open"].iloc[0]), float(b0["open"].iloc[0])
        x1_bid, x1_ask = float(b1["open"].iloc[0]), float(b1["ask_open"].iloc[0])
        x2_ask, x2_bid = float(b2["ask_open"].iloc[0]), float(b2["open"].iloc[0])
        pip_usd = 1000.0 / x1_bid * lot
        # Leg 1 Long: buy ask@03:00, sell bid@09:55 (half-spread each side)
        e1_mid, x1_mid = 0.5 * (e1_ask + e1_bid), 0.5 * (x1_ask + x1_bid)
        gross += (x1_mid - e1_mid) * 100.0 * pip_usd
        sp_usd += ((e1_ask - e1_mid) + (x1_mid - x1_bid)) * 100.0 * pip_usd
        # Leg 2 Short: sell bid@09:55, buy ask@10:30
        x2_mid = 0.5 * (x2_ask + x2_bid)
        gross += (x1_mid - x2_mid) * 100.0 * pip_usd
        sp_usd += ((x1_mid - x1_bid) + (x2_ask - x2_mid)) * 100.0 * pip_usd
        com_usd += (7.0 * 2.0) * lot
        n_legs += 2
    tot = sp_usd + com_usd
    net = gross - tot
    return {
        "sleeve": "S002_Gotobi_UJ",
        "trades": n_legs,
        "total_nights": 0,
        "avg_nights": 0.0,
        "gross_usd": round(gross, 2),
        "spread_usd": round(sp_usd, 2),
        "commission_usd": round(com_usd, 2),
        "slippage_usd": 0.0,
        "swap_usd": 0.0,
        "total_cost_usd": round(tot, 2),
        "net_usd": round(net, 2),
        "spread_pct": round(sp_usd / tot * 100, 1) if tot > 0 else 0.0,
        "commission_pct": round(com_usd / tot * 100, 1) if tot > 0 else 0.0,
        "slippage_pct": 0.0,
        "swap_pct": 0.0,
        "cost_pct_of_gross": round(tot / gross * 100, 1) if gross > 0 else 999.0,
        "note": "Model charges exact M1 bid/ask spread + $7/lot RT comm/leg; 0 swap (intraday 03:00-10:30 JST); 0 extra slippage modeled.",
    }


def fee_s014a_gold_lbo(au_m5: pd.DataFrame) -> dict:
    """Forum-replica intraday model: flat $0.40/oz spread, $0 comm/slip/swap (closed by 18:00)."""
    x = au_m5[au_m5.index >= START].copy()
    x["sess"] = (x.index - pd.Timedelta(hours=20)).normalize().tz_localize(None)
    x["hr"] = x.index.hour
    gross = sp_usd = 0.0
    n = 0
    for sess, g in x.groupby("sess", sort=True):
        if sess.weekday() >= 5: continue
        box = g[(g["hr"] >= 20) | (g["hr"] < 5)]
        win = g[(g["hr"] >= 5) & (g["hr"] < 18)]
        if len(box) < 20 or len(win) < 10: continue
        bh, bl = float(box["high"].max()), float(box["low"].min())
        rng = bh - bl
        if rng < 1.0: continue
        pos = 0; e_px = sl_px = tp_px = 0.0; x_px = None
        for _, b in win.iterrows():
            bo, bhi, blo = float(b["open"]), float(b["high"]), float(b["low"])
            if pos == 0:
                if bhi >= bh: pos = 1; e_px = max(bo, bh); sl_px = bl; tp_px = e_px + 1.8 * rng
                elif blo <= bl: pos = -1; e_px = min(bo, bl); sl_px = bh; tp_px = e_px - 1.8 * rng
            else:
                if pos == 1:
                    if blo <= sl_px: x_px = sl_px; break
                    if bhi >= tp_px: x_px = tp_px; break
                else:
                    if bhi >= sl_px: x_px = sl_px; break
                    if blo <= tp_px: x_px = tp_px; break
        if pos != 0:
            if x_px is None: x_px = float(win["close"].iloc[-1])
            gross += (pos * (x_px - e_px) / rng) * 100.0
            sp_usd += (0.40 / rng) * 100.0
            n += 1
    net = gross - sp_usd
    return {
        "sleeve": "S014a_Gold_LBO",
        "trades": n,
        "total_nights": 0,
        "avg_nights": 0.0,
        "gross_usd": round(gross, 2),
        "spread_usd": round(sp_usd, 2),
        "commission_usd": 0.0,
        "slippage_usd": 0.0,
        "swap_usd": 0.0,
        "total_cost_usd": round(sp_usd, 2),
        "net_usd": round(net, 2),
        "spread_pct": 100.0,
        "commission_pct": 0.0,
        "slippage_pct": 0.0,
        "swap_pct": 0.0,
        "cost_pct_of_gross": round(sp_usd / gross * 100, 1) if gross > 0 else 999.0,
        "note": "Forum-replica intraday model: $0.40/oz spread ONLY (real broker comm+slippage would push cost even higher than 60%!).",
    }


def main():
    print("Loading 2021-2026 bars (2018-2020 LOCKED)...")
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[uj_m1.index >= START].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[au_m5.index >= START].copy()

    res = [
        fee_s014a_gold_lbo(au_m5),
        fee_d90_7_yen_fr(uj_h1, uj_m15),
        fee_d90_3_lon_bo(uj_m15),
        fee_d90_1_gold_bo(au_m5),
        fee_s002_gotobi(uj_m1),
    ]

    print(f"\n{'Sleeve':<16} {'Trades':>6} {'AvgNts':>6} {'Gross$':>9} {'Spread$':>8} {'Comm$':>7} {'Slip$':>7} {'Swap$':>8} {'TotFee$':>8} {'Net$':>9} {'Cost/Grs':>8}")
    print("-" * 106)
    for r in res:
        print(
            f"{r['sleeve']:<16} {r['trades']:>6d} {r['avg_nights']:>6.2f} {r['gross_usd']:>+9.0f} "
            f"{r['spread_usd']:>8.0f} {r['commission_usd']:>7.0f} {r['slippage_usd']:>7.0f} "
            f"{r['swap_usd']:>8.0f} {r['total_cost_usd']:>8.0f} {r['net_usd']:>+9.0f} {r['cost_pct_of_gross']:>7.1f}%"
        )
    print("\nShare of Total Fees (%):")
    for r in res:
        print(f"  {r['sleeve']:<16}: Spread={r['spread_pct']:>5.1f}% | Comm={r['commission_pct']:>5.1f}% | Slippage={r['slippage_pct']:>5.1f}% | Swap={r['swap_pct']:>5.1f}%")

    OUT_JSON.write_text(json.dumps({"period": "2021-01-01..2026-07-16", "holdout_locked": "2018-2020", "top5": res}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
