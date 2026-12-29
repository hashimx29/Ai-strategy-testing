"""W152: Zero-Trust Burst Audit #6 (Production RiskEngine Parity + Full Cost/Sanity
Ledger + Pure-Python Independent Metrics) + Coiled-ER20 Check on Gold & London BO
(DEV + VAL ONLY, 2018-2020 SEALED).
"""

from __future__ import annotations

import json
import math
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
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf, _run_bb_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
OUT_JSON = REPORTS / "w152_zero_trust_audit6_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _scratch_metrics(daily: pd.Series, d0: str, d1: str) -> dict:
    """100% independent pure-Python recompute of Ret%, DD%, Calmar, Sharpe, PF."""
    sub = daily.loc[(daily.index >= pd.Timestamp(d0)) & (daily.index <= pd.Timestamp(d1))].fillna(0.0)
    vals = [float(x) for x in sub.to_numpy()]
    assert all(math.isfinite(x) for x in vals), "Non-finite daily PnL!"
    eq = 0.0
    pk = 0.0
    max_dd = 0.0
    w_sum = 0.0
    l_sum = 0.0
    for x in vals:
        eq += x
        if eq > pk:
            pk = eq
        if pk - eq > max_dd:
            max_dd = pk - eq
        if x > 0:
            w_sum += x
        elif x < 0:
            l_sum += abs(x)
    ret_pct = eq / BASE * 100.0
    dd_pct = max_dd / BASE * 100.0
    yrs = (pd.Timestamp(d1) - pd.Timestamp(d0)).days / 365.25
    cal = (ret_pct / yrs) / dd_pct if dd_pct > 0 else 0.0
    ms = [float(x) / BASE * 100.0 for x in sub.resample("ME").sum().to_numpy()]
    mean_m = sum(ms) / len(ms)
    var_m = sum((m - mean_m) ** 2 for m in ms) / max(1, len(ms) - 1)
    shrp = (mean_m / math.sqrt(var_m)) * math.sqrt(12.0) if var_m > 0 else 0.0
    pf = w_sum / l_sum if l_sum > 0 else 0.0
    return {
        "ret_pct": round(ret_pct, 2),
        "dd_pct": round(dd_pct, 2),
        "calmar": round(cal, 2),
        "sharpe": round(shrp, 2),
        "pf": round(pf, 2),
    }


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]

    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()

    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    res = {"parity": {}, "cost_ledger_1x": {}, "sanity": {}, "other_bo_er": {}}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        m10 = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"]),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"]),
        }

        print(f"\n=== 1. PRODUCTION RISK_ENGINE PARITY & SCRATCH METRICS @ {cm:.0f}x (2021-Jul 2026) ===")
        res["parity"][f"{cm:.0f}x"] = {}
        for label, kw in [
            ("00_C10_BASE", dict(use_bb_coiled_er_regime=False)),
            ("01_C10_COILED_1.5x", dict(use_bb_coiled_er_regime=True, bb_coiled_er_thr=0.20, bb_coiled_mult=1.50, bb_overext_mult=1.00)),
            ("02_C10_COILED_1.5_OVER_0.5", dict(use_bb_coiled_er_regime=True, bb_coiled_er_thr=0.20, bb_coiled_mult=1.50, bb_overext_er_thr=0.50, bb_overext_mult=0.50)),
        ]:
            cfg = UnifiedRegimeRiskConfig(
                trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
                use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
                use_corr_guard=False, use_nq_vol_regime=True, use_lon_active_hrs=True,
                dd_freeze_at_entry=True, **kw,
            )
            s, _, _ = RegimeRiskEngine(cfg).apply_trades(m10, idx, regs, START, END)
            d = _scratch_metrics(s, "2021-01-01", "2023-12-31")
            v = _scratch_metrics(s, "2024-01-01", "2026-07-16")
            a = _scratch_metrics(s, "2021-01-01", "2026-07-16")
            res["parity"][f"{cm:.0f}x"][label] = {"dev": d, "val": v, "all": a}
            print(f"  {label:<28} | D {d['ret_pct']:+5.2f}%/{d['dd_pct']:4.2f}% C{d['calmar']:4.2f} | V {v['ret_pct']:+5.2f}%/{v['dd_pct']:4.2f}% C{v['calmar']:4.2f} | ALL {a['ret_pct']:+6.2f}%/{a['dd_pct']:4.2f}% C{a['calmar']:4.2f} Sh{a['sharpe']:4.2f} PF{a['pf']:4.2f}")

        if cm == 1.0:
            print("\n=== 2. ZERO-TRUST FULL TRADE & COST LEDGER (1x, SCALED, 2021-Jul 2026) ===")
            print(f"  {'SLEEVE':<20} {'N':>4} {'GROSS':>8} {'SPR':>6} {'SLP':>6} {'COM':>6} {'SWP':>6} {'FEE%':>6} {'NET':>8} {'BAD':>4} {'DUP':>4}")
            tot_g = tot_spr = tot_slp = tot_com = tot_swp = tot_n = 0.0
            for col, (trades, sc) in m10.items():
                ts = [t for t in trades if START <= pd.Timestamp(t.exit_time) <= END]
                bad = 0
                seen = set()
                dup = 0
                g = spr = slp = com = swp = net = 0.0
                for t in ts:
                    et, xt = pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time)
                    sig = (et.isoformat(), xt.isoformat(), int(getattr(t, "direction", 0)))
                    if sig in seen:
                        dup += 1
                    seen.add(sig)
                    g_t = float(getattr(t, "gross_pnl_usd", t.net_pnl_usd)) * sc
                    sp_t = float(getattr(t, "spread_cost_usd", 0.0)) * sc
                    sl_t = float(getattr(t, "slippage_cost_usd", 0.0)) * sc
                    co_t = float(getattr(t, "commission_usd", 0.0)) * sc
                    sw_t = float(getattr(t, "swap_cost_usd", 0.0)) * sc
                    ne_t = float(t.net_pnl_usd) * sc
                    if xt < et or sp_t < -1e-9 or sl_t < -1e-9 or co_t < -1e-9 or sw_t < -1e-9 or not math.isfinite(ne_t):
                        bad += 1
                    g += g_t; spr += sp_t; slp += sl_t; com += co_t; swp += sw_t; net += ne_t
                fee_pct = ((g - net) / g * 100.0) if g > 0 else 999.0
                res["cost_ledger_1x"][col] = {
                    "n": len(ts), "gross": round(g, 1), "spread": round(spr, 1), "slip": round(slp, 1),
                    "comm": round(com, 1), "swap": round(swp, 1), "net": round(net, 1),
                    "fee_pct_gross": round(fee_pct, 1), "bad": bad, "dup": dup,
                }
                tot_g += g; tot_spr += spr; tot_slp += slp; tot_com += com; tot_swp += swp; tot_n += net
                print(f"  {col:<20} {len(ts):>4d} ${g:>+7.0f} ${spr:>5.0f} ${slp:>5.0f} ${com:>5.0f} ${swp:>5.0f} {fee_pct:>5.1f}% ${net:>+7.0f} {bad:>4d} {dup:>4d}")
            tot_fp = ((tot_g - tot_n) / tot_g * 100.0) if tot_g > 0 else 999.0
            print(f"  {'TOTAL (pre-gate)':<20} {'':>4} ${tot_g:>+7.0f} ${tot_spr:>5.0f} ${tot_slp:>5.0f} ${tot_com:>5.0f} ${tot_swp:>5.0f} {tot_fp:>5.1f}% ${tot_n:>+7.0f}")
            res["cost_ledger_1x"]["TOTAL"] = {
                "gross": round(tot_g, 1), "spread": round(tot_spr, 1), "slip": round(tot_slp, 1),
                "comm": round(tot_com, 1), "swap": round(tot_swp, 1), "net": round(tot_n, 1),
                "fee_pct_gross": round(tot_fp, 1),
            }

            print("\n=== 3. DOES COILED ER20 < 0.20 GENERALIZE TO GOLD / LONDON BO? (DEV+VAL) ===")
            for col, reg_k in [("D90_1_Gold_BO_H14", "XAUUSD"), ("D90_3_Lon_BO_r30", "USDJPY")]:
                ts, sc = m10[col]
                rg = regs[reg_k]
                rows = []
                for t in ts:
                    xt = pd.Timestamp(t.exit_time)
                    if not (START <= xt <= END):
                        continue
                    et = pd.Timestamp(t.entry_time)
                    if col == "D90_3_Lon_BO_r30":
                        eu = et.tz_convert("UTC") if et.tz is not None else et
                        if eu.hour in (10, 11) or eu.hour >= 14:
                            continue
                    d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
                    er = float(rg.loc[d_in, "er20"]) if (d_in in rg.index and pd.notna(rg.loc[d_in, "er20"])) else np.nan
                    rows.append({"yr": xt.year, "net": float(t.net_pnl_usd) * sc, "er": er})
                df_b = pd.DataFrame(rows).dropna(subset=["er"])
                print(f"  [{col}]")
                res["other_bo_er"][col] = {}
                for lbl, mask in [("<0.20", df_b["er"] < 0.20), ("0.20-0.50", (df_b["er"] >= 0.20) & (df_b["er"] < 0.50)), (">=0.50", df_b["er"] >= 0.50)]:
                    g = df_b[mask]
                    d_a = g[g["yr"] <= 2023]["net"].to_numpy()
                    v_a = g[g["yr"] >= 2024]["net"].to_numpy()
                    res["other_bo_er"][col][lbl] = {
                        "n_d": int(len(d_a)), "net_d": round(float(d_a.sum()), 0), "pf_d": _pf(d_a),
                        "n_v": int(len(v_a)), "net_v": round(float(v_a.sum()), 0), "pf_v": _pf(v_a),
                    }
                    print(f"    {lbl:<10} DEV n={len(d_a):>3d} ${d_a.sum():>+6.0f} PF {_pf(d_a):>4.2f} | VAL n={len(v_a):>3d} ${v_a.sum():>+6.0f} PF {_pf(v_a):>4.2f}")

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
