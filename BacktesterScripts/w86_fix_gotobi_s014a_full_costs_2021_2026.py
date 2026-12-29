"""W86: Fix optimistic costs on S002_Gotobi_UJ (add full slippage) and S014a_Gold_LBO
(add full commission + slippage + real spread) by routing BOTH directly through
ExecutionEngine (matching D90_1, D90_3, D90_7 identically).

Re-reports:
  1. Corrected Top-5 fee breakdown (Spread, Commission, Slippage, Swap) on 2021-Jul 2026
  2. Impact on LOCKED_14 @ 0.40x total book (1x and 2x costs, static $10k base)

2018-2020 remains strictly LOCKED.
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
from w68_match_s001_s003 import load_bidask_concat, gotobi_days
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w85_top5_fee_breakdown_2021_2026 import (
    _agg_pm,
    fee_d90_1_gold_bo,
    fee_d90_3_lon_bo,
    fee_d90_7_yen_fr,
)

REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
W84_JSON = REPORTS / "w84_cost_burn_audit_locked14_2021_2026.json"
OUT_JSON = REPORTS / "w86_fix_gotobi_s014a_full_costs_2021_2026.json"

START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def fee_s002_gotobi_full(uj_m1: pd.DataFrame, cm: float = 1.0) -> dict:
    """Route S002 Gotobi directly through ExecutionEngine (spread + $7/lot RT comm + 2x slippage, 0 swap)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("GOT86", 2, "backtester", BASE, max_trades_per_day_per_pair=2), eng)
    tk = uj_m1[uj_m1.index >= START].copy()
    tk.index = tk.index.tz_convert("Asia/Tokyo")
    tk["jdate"] = tk.index.date
    tk["mod"] = tk.index.hour * 60 + tk.index.minute
    gd = gotobi_days(2021, 2026)
    lot = 0.15

    for d, g in tk.groupby("jdate", sort=True):
        if d not in gd:
            continue
        b0 = g[g["mod"] == 180]
        b1 = g[g["mod"] == 595]
        b2 = g[g["mod"] == 630]
        if not (len(b0) and len(b1) and len(b2)):
            continue
        # Mid prices for raw entry/exit so ExecutionEngine charges exact real bid/ask spread + comm + slippage
        m0 = 0.5 * (float(b0["open"].iloc[0]) + float(b0["ask_open"].iloc[0]))
        m1 = 0.5 * (float(b1["open"].iloc[0]) + float(b1["ask_open"].iloc[0]))
        m2 = 0.5 * (float(b2["open"].iloc[0]) + float(b2["ask_open"].iloc[0]))
        sp0 = max(float(b0["ask_open"].iloc[0]) - float(b0["open"].iloc[0]), 0.0)
        sp1 = max(float(b1["ask_open"].iloc[0]) - float(b1["open"].iloc[0]), 0.0)
        sp2 = max(float(b2["ask_open"].iloc[0]) - float(b2["open"].iloc[0]), 0.0)
        t0 = b0.index[0].tz_convert("UTC")
        t1 = b1.index[0].tz_convert("UTC")
        t2 = b2.index[0].tz_convert("UTC")
        ds = d.isoformat()

        r1 = eng.execute_trade("USDJPY", 1, m0, m1, lot, t0, t1, "gotobi_fix", None, None, sp0, sp1, risk_usd_override=100.0)
        pm.log_trade_from_execution("USDJPY", ds, r1, 0.0, 100.0)
        r2 = eng.execute_trade("USDJPY", -1, m1, m2, lot, t1, t2, "gotobi_flat", None, None, sp1, sp2, risk_usd_override=100.0)
        pm.log_trade_from_execution("USDJPY", ds, r2, 0.0, 100.0)

    return _agg_pm("S002_Gotobi_UJ", pm.trades)


def fee_s014a_gold_lbo_full(au_m5: pd.DataFrame, cm: float = 1.0) -> dict:
    """Route S014a Gold London BO directly through ExecutionEngine (real spread + $7/lot RT comm + 2x slippage, 0 swap)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("S14A86", 14, "backtester", BASE), eng)
    x = au_m5[au_m5.index >= START].copy()
    x["sess"] = (x.index - pd.Timedelta(hours=20)).normalize().tz_localize(None)
    x["hr"] = x.index.hour
    has_sp = "spread" in x.columns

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
        pos = 0
        e_px = sl_px = tp_px = 0.0
        t_in = None
        sp_in = None
        x_px = None
        t_out = None
        sp_out = None
        rsn = "eod_18h"
        for ts, b in win.iterrows():
            bo, bhi, blo = float(b["open"]), float(b["high"]), float(b["low"])
            bsp = float(b["spread"]) if (has_sp and np.isfinite(b["spread"]) and b["spread"] > 0) else None
            if pos == 0:
                if bhi >= bh:
                    pos = 1; e_px = max(bo, bh); sl_px = bl; tp_px = e_px + 1.8 * rng
                    t_in = ts; sp_in = bsp
                elif blo <= bl:
                    pos = -1; e_px = min(bo, bl); sl_px = bh; tp_px = e_px - 1.8 * rng
                    t_in = ts; sp_in = bsp
            else:
                if pos == 1:
                    if blo <= sl_px: x_px = sl_px; t_out = ts; sp_out = bsp; rsn = "sl"; break
                    if bhi >= tp_px: x_px = tp_px; t_out = ts; sp_out = bsp; rsn = "tp"; break
                else:
                    if bhi >= sl_px: x_px = sl_px; t_out = ts; sp_out = bsp; rsn = "sl"; break
                    if blo <= tp_px: x_px = tp_px; t_out = ts; sp_out = bsp; rsn = "tp"; break
        if pos != 0:
            if x_px is None:
                x_px = float(win["close"].iloc[-1])
                t_out = win.index[-1]
                sp_out = float(win["spread"].iloc[-1]) if (has_sp and np.isfinite(win["spread"].iloc[-1]) and win["spread"].iloc[-1] > 0) else None
            ds = sess.strftime("%Y-%m-%d")
            if pm.request_signal_slot("XAUUSD", ds):
                lots, ru, er = pm.calculate_position_size("XAUUSD", e_px, sl_px, 0.01)
                res = eng.execute_trade("XAUUSD", pos, e_px, x_px, lots, t_in, t_out, rsn, sl_px, tp_px, sp_in, sp_out, risk_usd_override=ru)
                pm.log_trade_from_execution("XAUUSD", ds, res, er, ru)

    return _agg_pm("S014a_Gold_LBO", pm.trades)


def main():
    print("Loading 2021-2026 bars (2018-2020 LOCKED)...")
    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[uj_m1.index >= START].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[au_m5.index >= START].copy()

    # Full ExecutionEngine 1x fee breakdown for ALL Top 5
    s14_1x = fee_s014a_gold_lbo_full(au_m5, 1.0)
    s14_2x = fee_s014a_gold_lbo_full(au_m5, 2.0)
    s02_1x = fee_s002_gotobi_full(uj_m1, 1.0)
    s02_2x = fee_s002_gotobi_full(uj_m1, 2.0)

    res = [
        s14_1x,
        fee_d90_7_yen_fr(uj_h1, uj_m15),
        fee_d90_3_lon_bo(uj_m15),
        fee_d90_1_gold_bo(au_m5),
        s02_1x,
    ]
    res.sort(key=lambda x: x["cost_pct_of_gross"], reverse=True)

    print("\n================ CORRECTED TOP-5 FEE BREAKDOWN @ 1x FULL ExecutionEngine COSTS (2021-Jul 2026) ================")
    print(f"{'Sleeve':<16} {'Trades':>6} {'AvgNts':>6} {'Gross$':>9} {'Spread$':>8} {'Comm$':>7} {'Slip$':>7} {'Swap$':>8} {'TotFee$':>8} {'Net1x$':>9} {'Cost/Grs':>8}")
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

    print("\nBefore (optimistic) vs After (full ExecutionEngine) — 1x & 2x Net:")
    print(f"  S014a_Gold_LBO : OLD Net1=+$3,127 (60.1% fee) | NEW Net1=${s14_1x['net_usd']:+,.0f} ({s14_1x['cost_pct_of_gross']:.1f}% fee) | NEW Net2=${s14_2x['net_usd']:+,.0f}")
    print(f"  S002_Gotobi_UJ : OLD Net1=+$1,855 (38.1% fee) | NEW Net1=${s02_1x['net_usd']:+,.0f} ({s02_1x['cost_pct_of_gross']:.1f}% fee) | NEW Net2=${s02_2x['net_usd']:+,.0f}")

    # Recompute LOCKED_14 @ 0.40x book totals cleanly from W84 delta
    w83 = json.loads(W83_JSON.read_text())
    w84 = json.loads(W84_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    old_map = {r["sleeve"]: r for r in w84["sleeves_ranked"]}

    d_s14_n1 = (s14_1x["net_usd"] - old_map["S014a_Gold_LBO"]["net1_pct"] / 100 * BASE) * wts["S014a_Gold_LBO"]
    d_s14_n2 = (s14_2x["net_usd"] - old_map["S014a_Gold_LBO"]["net2_pct"] / 100 * BASE) * wts["S014a_Gold_LBO"]
    d_s02_n1 = (s02_1x["net_usd"] - old_map["S002_Gotobi_UJ"]["net1_pct"] / 100 * BASE) * wts["S002_Gotobi_UJ"]
    d_s02_n2 = (s02_2x["net_usd"] - old_map["S002_Gotobi_UJ"]["net2_pct"] / 100 * BASE) * wts["S002_Gotobi_UJ"]

    old_tot_n1 = w84["book_totals"]["net1_usd"]
    old_tot_n2 = w84["book_totals"]["net2_usd"]
    new_tot_n1 = old_tot_n1 + d_s14_n1 + d_s02_n1
    new_tot_n2 = old_tot_n2 + d_s14_n2 + d_s02_n2
    new_tot_cost = new_tot_n1 - new_tot_n2
    new_tot_gross = new_tot_n1 + new_tot_cost

    print("\n================ IMPACT ON LOCKED_14 @ 0.40x BOOK (2021-Jul 2026, static $10k) ================")
    print(f"  OLD (optimistic S014a/S002): Net1=${old_tot_n1:+,.0f} ({old_tot_n1/100:+.1f}%) | Net2=${old_tot_n2:+,.0f} ({old_tot_n2/100:+.1f}%) | Cost=${old_tot_n1-old_tot_n2:,.0f}")
    print(f"  NEW (full ExecutionEngine) : Net1=${new_tot_n1:+,.0f} ({new_tot_n1/100:+.1f}%) | Net2=${new_tot_n2:+,.0f} ({new_tot_n2/100:+.1f}%) | Cost=${new_tot_cost:,.0f} ({new_tot_cost/new_tot_gross*100:.1f}% of gross)")
    print(f"  Book delta                 : dS014a_n1=${d_s14_n1:+,.0f} | dS002_n1=${d_s02_n1:+,.0f} | Total dNet1=${d_s14_n1+d_s02_n1:+,.0f}")

    OUT_JSON.write_text(json.dumps({
        "period": "2021-01-01..2026-07-16",
        "holdout_locked": "2018-2020",
        "top5_full_costs_1x": res,
        "s014a_2x": s14_2x,
        "s002_2x": s02_2x,
        "locked14_before": {"net1_usd": round(old_tot_n1, 2), "net2_usd": round(old_tot_n2, 2)},
        "locked14_after": {
            "gross_usd": round(new_tot_gross, 2),
            "cost_usd": round(new_tot_cost, 2),
            "cost_pct_of_gross": round(new_tot_cost / new_tot_gross * 100, 1),
            "net1_usd": round(new_tot_n1, 2),
            "net2_usd": round(new_tot_n2, 2),
            "delta_s014a_net1": round(d_s14_n1, 2),
            "delta_s002_net1": round(d_s02_n1, 2),
        },
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
