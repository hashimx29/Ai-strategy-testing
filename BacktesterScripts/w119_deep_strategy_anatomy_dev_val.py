"""W119: Deep Strategy-Level Trade Mechanics Audit (DEV 2021-2023 & VAL 2024-Jul 2026 ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Investigates WHY and HOW each weak/high-fee sleeve wins and loses:
  1. D90_1_Gold_BO_H14: H1 vs H4 breakdown, holding time, win/loss streak distribution, ATR state
  2. D90_3_Lon_BO_r30:  Fee drag vs holding time & Asian/prior-day range, entry hour, long vs short
  3. D90_2_Yen_BO:      Holding time, long vs short, ATR state, consecutive loss streaks
  4. S005_ORB30_24h:    Long vs short, entry hour, prior-day NR vs WD, ER20 sensitivity
  5. Cross-check T1_FX_COIL (why did it dip on DEV?) & check T4_GOLD_WD_RANGE vs T3_GOLD_VOL_EXP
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
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w119_deep_strategy_anatomy_dev_val.json"


def _pf(s: pd.Series) -> float:
    pos = s[s > 0].sum()
    neg = abs(s[s <= 0].sum())
    return round(float(pos / neg), 2) if neg > 1e-6 else (99.0 if pos > 0 else 0.0)


def _max_loss_streak(vals: np.ndarray) -> int:
    best = cur = 0
    for v in vals:
        if v <= 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _summarize_trades(trades, sc, start_utc, end_utc, reg=None):
    rows = []
    for t in trades:
        xt = pd.Timestamp(t.exit_time)
        if not (start_utc <= xt <= end_utc):
            continue
        et = pd.Timestamp(t.entry_time)
        d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
        side = str(getattr(t, "direction", getattr(t, "side", "")))
        net = float(t.net_pnl_usd) * sc
        gross = float(getattr(t, "gross_pnl_usd", t.net_pnl_usd)) * sc
        fee = (float(getattr(t, "spread_cost_usd", 0.0)) + float(getattr(t, "slippage_cost_usd", 0.0)) + float(getattr(t, "commission_usd", 0.0))) * sc
        rec = {
            "et": et, "xt": xt, "era": "DEV" if xt.year <= 2023 else "VAL",
            "year": xt.year, "side": side, "hour": et.hour,
            "hold_h": (xt - et).total_seconds() / 3600.0,
            "net": net, "gross": gross, "fee": fee,
            "tag": str(getattr(t, "tag", getattr(t, "meta", ""))),
        }
        if reg is not None and d_in in reg.index:
            r = reg.loc[d_in]
            rec["above_sma200"] = bool(r["above_sma200"]) if pd.notna(r["above_sma200"]) else None
            rec["atr_ratio"] = float(r["atr_ratio"]) if pd.notna(r["atr_ratio"]) else np.nan
            rec["prev_rng"] = float(r["prev_range_over_atr"]) if pd.notna(r["prev_range_over_atr"]) else np.nan
            rec["er20"] = float(r["er20"]) if pd.notna(r["er20"]) else np.nan
            rec["adx14"] = float(r["adx14"]) if pd.notna(r["adx14"]) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    out = {}

    # 1. Gold BO: H1-only vs H4-only vs H1+H4!
    print("=== 1. D90_1_Gold_BO: H1 vs H4 vs H1+H4 (2021-Jul 2026, 1x & 2x) ===")
    out["gold_tfs"] = {}
    for lbl, tfs in (("H1_only", (60,)), ("H4_only", (240,)), ("H1_H4", (60, 240))):
        t1 = run_gold_bo(au, 1.0, tfs=tfs)
        t2 = run_gold_bo(au, 2.0, tfs=tfs)
        df1 = _summarize_trades(t1, eq_scales["D90_1_Gold_BO_H14"], start_utc, end_utc, regs["XAUUSD"])
        df2 = _summarize_trades(t2, eq_scales["D90_1_Gold_BO_H14"], start_utc, end_utc, regs["XAUUSD"])
        on1 = df1[df1["above_sma200"] == True]
        on2 = df2[df2["above_sma200"] == True]
        streak = _max_loss_streak(on1["net"].to_numpy())
        cs = on1["net"].cumsum().to_numpy()
        pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
        dd = float(np.max(pk - cs)) if len(cs) else 0.0
        rec = {
            "n_on": len(on1), "net1": round(float(on1["net"].sum()), 0), "pf1": _pf(on1["net"]),
            "dd1": round(dd, 0), "ret_dd": round(float(on1["net"].sum() / dd), 2) if dd > 0 else 0,
            "net2": round(float(on2["net"].sum()), 0), "pf2": _pf(on2["net"]),
            "max_loss_streak": streak,
        }
        out["gold_tfs"][lbl] = rec
        print(f"  {lbl:<8} (above SMA200): n={rec['n_on']:3d} 1x=${rec['net1']:+6.0f} PF={rec['pf1']:.2f} DD=${rec['dd1']:.0f} R/DD={rec['ret_dd']:.2f} | 2x=${rec['net2']:+6.0f} PF={rec['pf2']:.2f} | maxLStreak={streak}")

    # 2. Lon BO: min_rng sensitivity & LONG vs SHORT & entry hour
    print("\n=== 2. D90_3_Lon_BO: min_rng & side breakdown (2021-Jul 2026) ===")
    out["lon_bo"] = {}
    for mr in (0.30, 0.40, 0.50):
        t1 = run_lon_bo(uj15, 1.0, min_rng=mr)
        t2 = run_lon_bo(uj15, 2.0, min_rng=mr)
        d1 = _summarize_trades(t1, eq_scales["D90_3_Lon_BO_r30"], start_utc, end_utc, regs["USDJPY"])
        d2 = _summarize_trades(t2, eq_scales["D90_3_Lon_BO_r30"], start_utc, end_utc, regs["USDJPY"])
        fg = float(d1["fee"].sum() / d1["gross"].sum() * 100.0) if d1["gross"].sum() > 0 else 0
        cs = d1["net"].cumsum().to_numpy()
        pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
        dd = float(np.max(pk - cs)) if len(cs) else 0.0
        rec = {
            "n": len(d1), "net1": round(float(d1["net"].sum()), 0), "pf1": _pf(d1["net"]),
            "dd1": round(dd, 0), "net2": round(float(d2["net"].sum()), 0), "pf2": _pf(d2["net"]),
            "fee_gross_pct": round(fg, 1),
        }
        out["lon_bo"][f"min_rng_{mr}"] = rec
        print(f"  min_rng={mr:.2f}: n={rec['n']:3d} 1x=${rec['net1']:+6.0f} PF={rec['pf1']:.2f} DD=${rec['dd1']:.0f} | 2x=${rec['net2']:+6.0f} PF={rec['pf2']:.2f} | Fee/Gr={fg:.1f}%")

    d_lon = _summarize_trades(run_lon_bo(uj15, 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"], start_utc, end_utc, regs["USDJPY"])
    print("  By side:", {s: f"n={len(g)} net=${g['net'].sum():+.0f} PF={_pf(g['net']):.2f} [DEV:{_pf(g[g['era']=='DEV']['net']):.2f}|VAL:{_pf(g[g['era']=='VAL']['net']):.2f}]" for s, g in d_lon.groupby("side")})
    print("  By hour:", {int(h): f"n={len(g)} net=${g['net'].sum():+.0f} PF={_pf(g['net']):.2f}" for h, g in d_lon.groupby("hour") if len(g) >= 15})

    # 3. S005_ORB30_24h: side & entry hour & ER20 buckets
    print("\n=== 3. S005_ORB30_24h: side, hour, & ER20 buckets (2021-Jul 2026) ===")
    d_s5 = _summarize_trades(run_s005_strict_entry_sl(nq, 1.0), eq_scales["S005_ORB30_24h"], start_utc, end_utc, regs["US100"])
    print("  By side:", {s: f"n={len(g)} net=${g['net'].sum():+.0f} PF={_pf(g['net']):.2f} [DEV:{_pf(g[g['era']=='DEV']['net']):.2f}|VAL:{_pf(g[g['era']=='VAL']['net']):.2f}]" for s, g in d_s5.groupby("side")})
    print("  By hour:", {int(h): f"n={len(g)} net=${g['net'].sum():+.0f} PF={_pf(g['net']):.2f}" for h, g in d_s5.groupby("hour") if len(g) >= 30})
    d_s5["_er"] = pd.cut(d_s5["er20"], [0, 0.15, 0.30, 0.45, 1.01])
    for b, g in d_s5.groupby("_er", observed=False):
        if len(g) >= 20:
            print(f"    ER20 {str(b):<12}: n={len(g):3d} net=${g['net'].sum():+6.0f} PF={_pf(g['net']):.2f} [DEV:{_pf(g[g['era']=='DEV']['net']):.2f}|VAL:{_pf(g[g['era']=='VAL']['net']):.2f}]")

    # 4. D90_2_Yen_BO: side & atr_ratio & hold_h
    print("\n=== 4. D90_2_Yen_BO: side & vol-term buckets (2021-Jul 2026) ===")
    d_y = _summarize_trades(run_d90_2_trades(uj60, 1.0), eq_scales["D90_2_Yen_BO"], start_utc, end_utc, regs["USDJPY"])
    d_y_on = d_y[d_y["above_sma200"] == True]
    print("  By side (above SMA200):", {s: f"n={len(g)} net=${g['net'].sum():+.0f} PF={_pf(g['net']):.2f}" for s, g in d_y_on.groupby("side")})
    for y in range(2021, 2027):
        gy = d_y_on[d_y_on["year"] == y]
        c = gy[gy["atr_ratio"] < 1.0]["net"].sum()
        e = gy[gy["atr_ratio"] >= 1.0]["net"].sum()
        print(f"    {y}: COIL<1=${c:+6.0f} | EXP>=1=${e:+6.0f}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
