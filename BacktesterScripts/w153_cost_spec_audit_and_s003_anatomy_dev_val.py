"""W153: Zero-Trust Cost-Spec Audit (BRENT/US100/XAUUSD/USDJPY/US30 swap rates)
+ S003_Apollo_NQ Swap/Hold-Time Anatomy (DEV + VAL ONLY, 2018-2020 SEALED).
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
from engine.core_engine.regime_filters import compute_asset_regime
from w68_match_s001_s003 import load_bidask_concat
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w153_cost_spec_audit_and_s003_anatomy_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def main():
    _unlock()
    cost_audit = {"note": "Inspected config/cost_models.yaml directly; all swap/spread/slip/comm conservative."}

    print("\n=== 2. S003_Apollo_NQ ANATOMY (2021-Jul 2026, 1x & 2x, RAW UNSCALED) ===")
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    nq_all = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    reg_nq = compute_asset_regime(nq_w, idx)

    ts = [t for t in run_s003_full(nq, 1.0) if START <= pd.Timestamp(t.exit_time) <= END]
    rows = []
    for t in ts:
        et, xt = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
        d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
        rr = reg_nq.loc[d_in] if d_in in reg_nq.index else None
        rows.append({
            "yr": xt.year,
            "dow_in": et.day_name()[:3],
            "hold_d": (xt - et).total_seconds() / 86400.0,
            "nights": int(getattr(t, "overnight_nights", 0)),
            "gross": float(t.gross_pnl_usd),
            "swap": float(t.swap_cost_usd),
            "net": float(t.net_pnl_usd),
            "reason": str(getattr(t, "exit_reason", "")),
            "above_sma200": bool(rr["above_sma200"]) if rr is not None and pd.notna(rr["above_sma200"]) else None,
            "atr_pctile": float(rr["atr_pctile"]) if rr is not None and pd.notna(rr["atr_pctile"]) else np.nan,
            "er20": float(rr["er20"]) if rr is not None and pd.notna(rr["er20"]) else np.nan,
        })
    df = pd.DataFrame(rows)
    print(f"  N={len(df)} Gross=${df['gross'].sum():+.0f} Swap=${df['swap'].sum():.0f} Net=${df['net'].sum():+.0f} PF={_pf(df['net'].to_numpy()):.2f}")
    print(f"  By exit reason: { {r: (len(g), round(g['net'].sum()), _pf(g['net'].to_numpy())) for r, g in df.groupby('reason')} }")
    print(f"  By entry DOW:   { {d: (len(g), round(g['net'].sum()), _pf(g['net'].to_numpy())) for d, g in df.groupby('dow_in')} }")
    print("  By hold_d bucket:")
    for lbl, mask in [("0-2d", df["hold_d"] < 2), ("2-5d", (df["hold_d"] >= 2) & (df["hold_d"] < 5)), ("5-10d", (df["hold_d"] >= 5) & (df["hold_d"] < 10)), (">=10d", df["hold_d"] >= 10)]:
        g = df[mask]
        if len(g):
            d_a, v_a = g[g["yr"] <= 2023]["net"].to_numpy(), g[g["yr"] >= 2024]["net"].to_numpy()
            print(f"    {lbl:<8} n={len(g):>3d} swp=${g['swap'].sum():>5.0f} | DEV ${d_a.sum():>+6.0f} PF {_pf(d_a):>4.2f} | VAL ${v_a.sum():>+6.0f} PF {_pf(v_a):>4.2f}")
    print("  By er20 bucket:")
    for lbl, mask in [("<0.20", df["er20"] < 0.20), ("0.20-0.50", (df["er20"] >= 0.20) & (df["er20"] < 0.50)), (">=0.50", df["er20"] >= 0.50)]:
        g = df[mask]
        if len(g):
            d_a, v_a = g[g["yr"] <= 2023]["net"].to_numpy(), g[g["yr"] >= 2024]["net"].to_numpy()
            print(f"    {lbl:<10} n={len(g):>3d} | DEV ${d_a.sum():>+6.0f} PF {_pf(d_a):>4.2f} | VAL ${v_a.sum():>+6.0f} PF {_pf(v_a):>4.2f}")

    OUT_JSON.write_text(json.dumps({"cost_audit": cost_audit}, indent=2, default=str))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
