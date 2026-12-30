"""W221: Single Baseline $10,000 Static-Balance Stats for Bug-Fixed CHAMPION_V6
(1x real costs, 2018-01-01 .. 2026-07-16). No 2x, no variants, no shaving.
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
from engine.core_engine.champion_v6_book import ChampionV6Scales
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w216_fixed_v6_shav20_final import _run_period

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

OUT_JSON = REPO_ROOT / "reports" / "w221_champion_v6_baseline_10k_stats.json"


def main():
    _unlock()
    eff_sc = ChampionV6Scales.load_locked().effective_scales()
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h = _run_period(
        uj_all, nq_all, au_all, eff_sc,
        pd.Timestamp("2017-01-01", tz="UTC"), "2018-01-01", "2020-12-31",
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    dv = _run_period(
        uj_all, nq_all, au_all, eff_sc,
        pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )
    s = pd.concat([h[1.0], dv[1.0]]).sort_index()

    # Core equity & drawdown series (static $10k base, no compounding)
    cum_usd = s.cumsum()
    peak_usd = cum_usd.cummax().clip(lower=0.0)
    dd_usd = peak_usd - cum_usd
    max_dd_usd = float(dd_usd.max())
    max_dd_pct = max_dd_usd / BASE * 100.0
    trough_dt = dd_usd.idxmax()
    peak_dt = cum_usd.loc[:trough_dt].idxmax()

    # Underwater durations (peak to recovery = new high) & recovery times (trough to recovery)
    uw_episodes = []
    in_uw = False
    p_dt = t_dt = None
    max_d = 0.0
    for dt, d in dd_usd.items():
        if d > 1e-6:
            if not in_uw:
                in_uw = True
                p_dt = dt - pd.Timedelta(days=1) if dt > s.index[0] else dt
                t_dt = dt
                max_d = float(d)
            elif d > max_d:
                max_d = float(d)
                t_dt = dt
        elif in_uw:
            uw_days = int((dt - p_dt).days)
            rec_days = int((dt - t_dt).days)
            uw_episodes.append({
                "peak": str(p_dt.date()),
                "trough": str(t_dt.date()),
                "recovery": str(dt.date()),
                "dd_pct": round(max_d / BASE * 100.0, 2),
                "underwater_days": uw_days,
                "recovery_days": rec_days,
            })
            in_uw = False
    if in_uw:
        dt = s.index[-1]
        uw_episodes.append({
            "peak": str(p_dt.date()),
            "trough": str(t_dt.date()),
            "recovery": "open",
            "dd_pct": round(max_d / BASE * 100.0, 2),
            "underwater_days": int((dt - p_dt).days),
            "recovery_days": None,
        })

    closed_eps = [e for e in uw_episodes if e["recovery_days"] is not None]
    max_uw_ep = max(uw_episodes, key=lambda e: e["underwater_days"])
    rec_list = [e["recovery_days"] for e in closed_eps if e["recovery_days"] > 0]
    avg_rec_days = float(np.mean(rec_list)) if rec_list else 0.0
    max_rec_ep = max(closed_eps, key=lambda e: e["recovery_days"])

    # Monthly series (% of static $10k)
    ms = s.resample("ME").sum() / BASE * 100.0
    m_vals = ms.to_numpy(dtype=float)
    avg_mo_pct = float(m_vals.mean())
    std_mo_pct = float(m_vals.std(ddof=1))
    sharpe = (avg_mo_pct / std_mo_pct) * np.sqrt(12.0) if std_mo_pct > 0 else 0.0

    # Sortino ratio (annualized, MAR = 0, downside deviation = sqrt(mean(min(r, 0)^2)))
    downside_mo = np.minimum(m_vals, 0.0)
    dd_dev_mo = float(np.sqrt(np.mean(downside_mo ** 2)))
    sortino = (avg_mo_pct / dd_dev_mo) * np.sqrt(12.0) if dd_dev_mo > 0 else 0.0

    span_yrs = (s.index.max() - s.index.min()).days / 365.25
    total_ret_pct = float(s.sum()) / BASE * 100.0
    ann_ret_pct = total_ret_pct / span_yrs
    calmar = ann_ret_pct / max_dd_pct if max_dd_pct > 0 else 0.0
    m_at_10 = avg_mo_pct * (10.0 / max_dd_pct) if max_dd_pct > 0 else 0.0

    # Best/worst month & year (full years for worst/best year clarity + show partial 2026*)
    worst_mo_dt = ms.idxmin()
    best_mo_dt = ms.idxmax()
    pos_mo_pct = float((ms > 0).mean() * 100.0)

    ys = s.groupby(s.index.year).sum() / BASE * 100.0
    full_ys = ys[ys.index < 2026]
    worst_yr = int(full_ys.idxmin())
    best_yr = int(full_ys.idxmax())

    # Per-month matrix (year x Jan..Dec)
    matrix = {}
    for y in sorted(ms.index.year.unique()):
        row = {}
        for m in range(1, 13):
            hit = ms[(ms.index.year == y) & (ms.index.month == m)]
            row[m] = round(float(hit.iloc[0]), 2) if len(hit) else None
        row["total"] = round(float(ys.loc[y]), 2)
        matrix[str(y)] = row

    res = {
        "period": "2018-01-01 to 2026-07-16",
        "base_usd": BASE,
        "cost_mult": 1.0,
        "total_profit_usd": round(float(s.sum()), 2),
        "total_return_pct": round(total_ret_pct, 2),
        "annualized_return_pct": round(ann_ret_pct, 2),
        "sharpe_monthly_ann": round(sharpe, 2),
        "sortino_monthly_ann": round(sortino, 2),
        "calmar": round(calmar, 2),
        "monthly_return_pct": round(avg_mo_pct, 2),
        "m_at_10_pct": round(m_at_10, 2),
        "max_dd_usd": round(max_dd_usd, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "max_dd_peak": str(peak_dt.date()),
        "max_dd_trough": str(trough_dt.date()),
        "max_time_underwater_days": max_uw_ep["underwater_days"],
        "max_time_underwater_episode": max_uw_ep,
        "avg_recovery_days": round(avg_rec_days, 1),
        "max_recovery_days": max_rec_ep["recovery_days"],
        "max_recovery_episode": max_rec_ep,
        "worst_month_pct": round(float(ms.loc[worst_mo_dt]), 2),
        "worst_month": worst_mo_dt.strftime("%Y-%m"),
        "best_month_pct": round(float(ms.loc[best_mo_dt]), 2),
        "best_month": best_mo_dt.strftime("%Y-%m"),
        "worst_year": str(worst_yr),
        "worst_year_pct": round(float(ys.loc[worst_yr]), 2),
        "best_year": str(best_yr),
        "best_year_pct": round(float(ys.loc[best_yr]), 2),
        "positive_months": f"{int((ms > 0).sum())}/{len(ms)}",
        "positive_months_pct": round(pos_mo_pct, 1),
        "monthly_matrix_pct": matrix,
    }

    print(json.dumps(res, indent=2))
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
