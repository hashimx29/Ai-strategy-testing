"""W217: Realistic $40 USD Cent Account (4,000 USC) Feasibility & Rounding Test
for bug-fixed CHAMPION_V6 (2018-Jul 2026, 1x & 2x real costs).

Cent account mechanics:
  - $40 USD = 4,000 USC (scale vs $10,000 base = 0.004x std lots = 0.40x cent lots)
  - 1.00 cent lot = 0.01 standard lot (1,000 units FX, 1 oz XAUUSD)
  - Tests 3 realistic broker rounding modes:
      1) EXACT_THEORY : unrounded 0.004x scaling (baseline reference)
      2) CENT_001     : round to nearest 0.01 cent lot, skip if < 0.01 cent lot (=0.0001 std lot)
      3) CENT_010     : round to nearest 0.10 cent lot, skip if < 0.10 cent lot (=0.001 std lot)
      4) FX_AU_ONLY   : only USDJPY + XAUUSD (typical cent brokers omit US100/US30/BRENT), CENT_001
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
from engine.core_engine.champion_v6_book import ChampionV6Scales
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod
from w201_s003_swap_cap_and_rsi2_eod_dev_val import _run_mr_eod
from w214_m1_truth_lon_bo_and_s003_audit import run_lon_bo_m1_truth
from w216_fixed_v6_shav20_final import _sanitize, _shave20

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

CAP_USD = 40.0
RATIO = CAP_USD / BASE  # 0.004
OUT_JSON = REPO_ROOT / "reports" / "w217_cent_account_40usd_test.json"


def _stats_40(s_usd: pd.Series, skipped: int, taken: int) -> dict:
    v = s_usd.to_numpy(dtype=float)
    cum = np.cumsum(v)
    pk = np.maximum.accumulate(np.maximum(cum, 0.0))
    dd_usd = float((pk - cum).max())
    dd_pct = dd_usd / CAP_USD * 100.0
    tot_usd = float(v.sum())

    shav_ann = []
    yrs = {}
    for y in sorted(s_usd.index.year.unique()):
        sub = s_usd[s_usd.index.year == y]
        yp = float(sub.sum()) / CAP_USD * 100.0
        frac = len(sub) / 365.25
        ann = (yp / frac) if len(sub) < 300 else yp
        sh = _shave20(ann)
        shav_ann.append(sh)
        lbl = f"{y}*" if len(sub) < 300 else str(y)
        yrs[lbl] = round(float(sub.sum()), 2)
    sh_avg_yr = float(np.mean(shav_ann))
    sh_cal_20 = sh_avg_yr / dd_pct if dd_pct > 0 else 0.0
    return {
        "taken": taken,
        "skipped": skipped,
        "skip_pct": round(skipped / max(1, taken + skipped) * 100.0, 1),
        "total_profit_usd": round(tot_usd, 2),
        "ending_balance_usd": round(CAP_USD + tot_usd, 2),
        "total_ret_pct": round(tot_usd / CAP_USD * 100.0, 2),
        "max_dd_usd": round(dd_usd, 2),
        "max_dd_pct": round(dd_pct, 2),
        "shav20_avg_yr_pct": round(sh_avg_yr, 2),
        "shav_cal_20": round(sh_cal_20, 2),
        "yearly_usd": yrs,
    }


def _sim_mode(events: list, idx: pd.DatetimeIndex, mode: str, step: float, fx_au_only: bool = False) -> tuple[pd.Series, int, int]:
    """Simulate $40 cent account rounding strictly using entry-frozen engine mult."""
    out = pd.Series(0.0, index=idx, dtype=float)
    skipped = taken = 0
    for xt, slv, sym, raw_lots, raw_net, mult_total in events:
        if fx_au_only and sym not in ("USDJPY", "XAUUSD"):
            continue
        # Ideal cent lots = std_lots * mult_total * RATIO * 100 (1 cent lot = 0.01 std lot)
        ideal_cent = raw_lots * mult_total * RATIO * 100.0
        if step <= 0.0:
            used_cent = ideal_cent
        else:
            used_cent = round(ideal_cent / step) * step
            if used_cent < step:
                skipped += 1
                continue
        taken += 1
        actual_ratio = (used_cent / 100.0) / raw_lots if raw_lots > 0 else 0.0
        pnl_usd = raw_net * actual_ratio
        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d_out in out.index:
            out.loc[d_out] += pnl_usd
    return out, skipped, taken


def _collect_period(uj_all, nq_all, au_all, eff_sc, warm_utc, start, end, start_utc, end_utc, loader_fn, cm: float):
    uj_w = _sanitize(uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)])
    uj = uj_w[uj_w.index >= start_utc].copy()
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    idx = pd.date_range(start, end, freq="D")
    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }
    cfg = UnifiedRegimeRiskConfig.champion_v6()
    eng = RegimeRiskEngine(cfg)

    _clear_v2_caches()
    v2._load_full_pre2024 = loader_fn
    v2._LOAD_END = end_utc
    mm = {
        "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), cm), eff_sc["D90_2_Yen_BO"]),
        "D90_3_Lon_BO_r30":  (run_lon_bo_m1_truth(uj, cm, min_rng=0.30, check_same_m1_sl=False), eff_sc["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, cm), eff_sc["S003_Apollo_NQ"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eff_sc["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eff_sc["D90_1_Gold_BO_H14"]),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eff_sc["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eff_sc["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), eff_sc["STR_YJ_U30_1d"]),
        "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), eff_sc["BB_H2_US100"]),
        "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), eff_sc["BB_H4_US100"]),
        "IBS_L_XAUUSD_1d":   (_run_ibs_eod(au_w, "XAUUSD", cm, 1, 0.20, 1, True), eff_sc["IBS_L_XAUUSD_1d"]),
        "IBS2_L_US100_1d":   (_run_mr_eod(nq_w, "US100", cm, "ibs2", 0.25), eff_sc["IBS2_L_US100_1d"]),
    }
    reg_m = eng._compute_regime_mults(list(mm.keys()), idx, regs)

    # Reconstruct exact per-trade entry-frozen DD tier multiplier
    ev_raw = []
    for col, (ts, sc) in mm.items():
        gm = reg_m[col]
        for t in ts:
            xt = pd.Timestamp(t.exit_time)
            if not (start_utc <= xt <= end_utc):
                continue
            et = pd.Timestamp(t.entry_time)
            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            mi = float(gm.loc[d_in]) if d_in in gm.index else 1.0
            if col == "D90_3_Lon_BO_r30":
                eu = et.tz_convert("UTC") if et.tz is not None else et
                if eu.hour in (10, 11) or eu.hour >= 14:
                    mi = 0.0
            if mi <= 0.0:
                continue
            sym = "USDJPY" if "Yen" in col or "Lon" in col else ("XAUUSD" if "Gold" in col or "AU" in col or "XAU" in col else ("BRENT" if "BR" in col else ("US30" if "U30" in col else "US100")))
            ev_raw.append((et, xt, col, sym, float(t.lots), float(t.net_pnl_usd), sc * mi))

    entries = sorted(range(len(ev_raw)), key=lambda i: ev_raw[i][0])
    exits = sorted(range(len(ev_raw)), key=lambda i: ev_raw[i][1])
    sz = np.ones(len(ev_raw), dtype=float)
    tiers = sorted(cfg.dd_tiers, key=lambda x: x[0])
    eq = peak = 0.0
    t_idx = -1
    xp = 0
    for ei in entries:
        et = ev_raw[ei][0]
        while xp < len(exits) and ev_raw[exits[xp]][1] <= et:
            xi = exits[xp]
            eq += ev_raw[xi][5] * ev_raw[xi][6] * sz[xi]
            if eq > peak:
                peak = eq
            xp += 1
        dd_pct = max(peak - eq, 0.0) / cfg.base_capital * 100.0
        ni = t_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                ni = max(ni, k)
        while ni >= 0 and dd_pct < tiers[ni][0] - cfg.dd_hysteresis_pct:
            ni -= 1
        t_idx = ni
        sz[ei] = 1.0 if t_idx < 0 else tiers[t_idx][1]

    out = []
    for i, (_, xt, col, sym, lots, net, m_base) in enumerate(ev_raw):
        out.append((xt, col, sym, lots, net, m_base * sz[i]))
    return out, idx


def main():
    _unlock()
    eff_sc = ChampionV6Scales.load_locked().effective_scales()
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    full_idx = pd.date_range("2018-01-01", "2026-07-16", freq="D")
    res = {}
    for cm in (1.0, 2.0):
        ev_h, _ = _collect_period(
            uj_all, nq_all, au_all, eff_sc,
            pd.Timestamp("2017-01-01", tz="UTC"), "2018-01-01", "2020-12-31",
            pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
            _load_pre2021, cm,
        )
        ev_dv, _ = _collect_period(
            uj_all, nq_all, au_all, eff_sc,
            pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
            pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
            _load_2020_2026, cm,
        )
        evs = ev_h + ev_dv

        # Lot-size distribution per sleeve in cent lots
        if cm == 1.0:
            print("=== $40 CENT ACCOUNT IDEAL LOT SIZES (CENT LOTS; 1.00 cent lot = 0.01 std lot) ===")
            lot_stats = {}
            by_slv: dict[str, list[float]] = {}
            for _, slv, sym, raw_lots, _, mult_t in evs:
                by_slv.setdefault(slv, []).append(raw_lots * mult_t * RATIO * 100.0)
            for slv, arr in sorted(by_slv.items()):
                a = np.array(arr)
                lot_stats[slv] = {"n": len(a), "min": round(float(a.min()), 3), "med": round(float(np.median(a)), 3), "max": round(float(a.max()), 3), "pct_lt_001": round(float((a < 0.01).mean() * 100.0), 1), "pct_lt_010": round(float((a < 0.10).mean() * 100.0), 1)}
                print(f"  {slv:<20} n={len(a):>3} | min={a.min():.3f} med={np.median(a):.3f} max={a.max():.3f} | <0.01: {(a<0.01).mean()*100:4.1f}% | <0.10: {(a<0.10).mean()*100:4.1f}%")
            res["cent_lot_distribution"] = lot_stats

        print(f"\n=== $40 USD (4,000 USC) CENT ACCOUNT RESULTS @ {cm:.1f}x REAL COSTS (2018-Jul 2026) ===")
        res[f"{cm:.1f}x"] = {}
        for nm, step, fx_au in (
            ("EXACT_THEORY", 0.0, False),
            ("CENT_STEP_0.01", 0.01, False),
            ("CENT_STEP_0.10", 0.10, False),
            ("FX_AU_ONLY_0.01", 0.01, True),
        ):
            s_usd, sk, tk = _sim_mode(evs, full_idx, nm, step, fx_au)
            st = _stats_40(s_usd, sk, tk)
            res[f"{cm:.1f}x"][nm] = st
            print(f"  {nm:<16} | taken={tk:>4} skip={sk:>3} ({st['skip_pct']:4.1f}%) | P/L=${st['total_profit_usd']:+6.2f} End=${st['ending_balance_usd']:6.2f} ({st['total_ret_pct']:+6.1f}%) | DD=${st['max_dd_usd']:.2f} ({st['max_dd_pct']:.2f}%) | Sh20Yr={st['shav20_avg_yr_pct']:+5.2f}% ShCal20={st['shav_cal_20']:.2f}")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
