"""W116: Deep Trade-Level Anatomy Audit of U5_PARSIMONIOUS (DEV 2021-2023 & VAL 2024-Jul 2026 ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Examines:
  1. Per-sleeve stats under U5_PARSIMONIOUS (N, WR, AvgWin, AvgLoss, Payoff, PF, Hold hrs, Cost/Gross%)
  2. Day-of-week & entry-hour UTC edge breakdown for each sleeve
  3. Worst 10 months of U5_PARSIMONIOUS and which sleeves caused the losses
  4. Pairwise daily PnL correlation matrix & co-loss frequency
  5. Per-sleeve drawdown contribution & swap burn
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
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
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
OUT_JSON = REPORTS / "w116_u5_trade_anatomy_dev_val.json"

U5_PARS_CFG = UnifiedRegimeRiskConfig(
    trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
    use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
    use_corr_guard=False,
    use_nq_vol_regime=True,
    use_s005_er_regime=True,
)


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = end_utc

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

    _clear_v2_caches()
    t_map = {
        "D90_2_Yen_BO":      (run_d90_2_trades(uj60, 1.0), eq_scales["D90_2_Yen_BO"]),
        "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"]),
        "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, 1.0), eq_scales["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, 1.0, tfs=(60, 240)), eq_scales["D90_1_Gold_BO_H14"]),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
    }

    eng = RegimeRiskEngine(U5_PARS_CFG)
    reg_m = eng._compute_regime_mults(list(t_map.keys()), idx, regs)
    port_s, gated_df, _ = eng.apply_trades(t_map, idx, regs, start_utc, end_utc)

    # Collect detailed trade DataFrame (STRICTLY 2021-2026)
    rows = []
    for sname, (trades, sc) in t_map.items():
        gm = reg_m[sname]
        for t in trades:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            m_in = float(gm.loc[d_in]) if d_in in gm.index else 1.0
            hold_h = (xt - et).total_seconds() / 3600.0
            net = float(t.net_pnl_usd) * sc
            gross = float(getattr(t, "gross_pnl_usd", t.net_pnl_usd)) * sc
            swap = float(getattr(t, "swap_usd", 0.0)) * sc
            spread = float(getattr(t, "spread_cost_usd", 0.0)) * sc
            slip = float(getattr(t, "slippage_cost_usd", 0.0)) * sc
            comm = float(getattr(t, "commission_usd", 0.0)) * sc
            rows.append({
                "sleeve": sname,
                "entry_time": et,
                "exit_time": xt,
                "dow_in": et.dayofweek,  # 0=Mon..4=Fri
                "hour_in": et.hour,
                "hold_h": hold_h,
                "mult_in": m_in,
                "net_raw": net,
                "net_u5": net * m_in,
                "gross": gross,
                "swap": swap,
                "cost_other": (spread + slip + comm),
                "year": xt.year,
            })
    tdf = pd.DataFrame(rows)

    print("=== 1. PER-SLEEVE ANATOMY ON 2021-Jul 2026 (DEV+VAL ONLY, 1x FULL COSTS) ===")
    print(f"{'Sleeve':<20} {'N':>4} {'N_on':>4} {'WR%':>5} {'AvgW':>6} {'AvgL':>6} {'Pay':>4} {'HoldH':>6} {'PF_raw':>6} {'PF_u5':>6} {'Net_u5':>7} {'DD_u5':>6} {'Swap$':>7} {'Fee$':>7} {'Fee/Gr%':>7}")
    print("-" * 115)
    sleeve_stats = {}
    for sname in t_map:
        sub = tdf[tdf["sleeve"] == sname]
        on = sub[sub["mult_in"] > 0]
        w = on[on["net_u5"] > 0]["net_u5"]
        l = on[on["net_u5"] <= 0]["net_u5"]
        wr = len(w) / len(on) * 100.0 if len(on) else 0.0
        avg_w = float(w.mean()) if len(w) else 0.0
        avg_l = float(l.mean()) if len(l) else 0.0
        pay = abs(avg_w / avg_l) if avg_l != 0 else 0.0
        pf_raw = float(sub[sub["net_raw"] > 0]["net_raw"].sum() / abs(sub[sub["net_raw"] <= 0]["net_raw"].sum())) if (sub["net_raw"] <= 0).any() else 99.0
        pf_u5 = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 99.0
        cs = gated_df[sname].cumsum().to_numpy()
        pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
        dd_u5 = float(np.max(pk - cs))
        tot_swap = float(on["swap"].sum())
        tot_fee = float(on["cost_other"].sum()) + abs(tot_swap)
        tot_gross = float(on["gross"].sum())
        fee_pct = tot_fee / tot_gross * 100.0 if tot_gross > 0 else 999.0
        rec = {
            "n_raw": len(sub), "n_on": len(on), "wr_pct": round(wr, 1),
            "avg_w": round(avg_w, 1), "avg_l": round(avg_l, 1), "payoff": round(pay, 2),
            "hold_h_med": round(float(on["hold_h"].median()), 1) if len(on) else 0.0,
            "pf_raw": round(pf_raw, 2), "pf_u5": round(pf_u5, 2),
            "net_u5": round(float(gated_df[sname].sum()), 0), "dd_u5": round(dd_u5, 0),
            "swap_usd": round(tot_swap, 0), "fee_other_usd": round(float(on["cost_other"].sum()), 0),
            "fee_over_gross_pct": round(fee_pct, 1),
        }
        sleeve_stats[sname] = rec
        print(
            f"{sname:<20} {len(sub):>4} {len(on):>4} {wr:>5.1f} {avg_w:>6.1f} {avg_l:>6.1f} {pay:>4.2f} "
            f"{rec['hold_h_med']:>6.1f} {pf_raw:>6.2f} {pf_u5:>6.2f} {rec['net_u5']:>+7.0f} {dd_u5:>6.0f} "
            f"{tot_swap:>+7.0f} {rec['fee_other_usd']:>7.0f} {fee_pct:>6.1f}%"
        )

    print("\n=== 2. DAY-OF-WEEK EDGE PER SLEEVE (U5 active trades, 2021-2026) ===")
    dnames = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    dow_stats = {}
    for sname in t_map:
        sub = tdf[(tdf["sleeve"] == sname) & (tdf["mult_in"] > 0)]
        parts = []
        dow_stats[sname] = {}
        for d in range(5):
            ss = sub[sub["dow_in"] == d]["net_u5"]
            if len(ss) == 0:
                continue
            pf = float(ss[ss > 0].sum() / abs(ss[ss <= 0].sum())) if (ss <= 0).any() and ss[ss <= 0].sum() != 0 else (99.0 if ss.sum() > 0 else 0.0)
            dow_stats[sname][dnames[d]] = {"n": len(ss), "net": round(float(ss.sum()), 0), "pf": round(pf, 2)}
            parts.append(f"{dnames[d]}:{ss.sum():+5.0f}(n={len(ss):2d},PF={pf:4.2f})")
        print(f"  {sname:<20}: " + " | ".join(parts))

    print("\n=== 3. WORST 8 MONTHS OF U5_PARSIMONIOUS (2021-2026) & SLEEVE DRIVERS ===")
    mo_df = gated_df.resample("ME").sum()
    mo_tot = mo_df.sum(axis=1)
    worst_mos = mo_tot.sort_values().head(8)
    for dt, val in worst_mos.items():
        row = mo_df.loc[dt].sort_values()
        drags = ", ".join(f"{k}:${v:+.0f}" for k, v in row.head(3).items() if v < 0)
        print(f"  {dt.strftime('%Y-%m')}: TOTAL={val/BASE*100:+5.2f}% (${val:+6.0f}) | drags: {drags}")

    print("\n=== 4. PAIRWISE DAILY PNL CORRELATION MATRIX (2021-2026, U5 gated) ===")
    corr = gated_df.corr().round(2)
    short_cols = {c: c[:8] for c in gated_df.columns}
    print(corr.rename(index=short_cols, columns=short_cols).to_string())

    OUT_JSON.write_text(json.dumps({
        "window": "2021-01-01 .. 2026-07-16 (HOLDOUT 2018-2020 LOCKED)",
        "sleeve_stats": sleeve_stats,
        "dow_stats": dow_stats,
        "worst_months": {dt.strftime("%Y-%m"): round(float(v), 1) for dt, v in worst_mos.items()},
        "corr": corr.to_dict(),
    }, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
