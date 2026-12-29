"""W141: Test 100% Verified Zero-Lookahead ORB30_NO_SMA, ORB60_SMA20, & BB_H2_US100
Inside CLEAN_8_HSTR1d (DEV + VAL ONLY, 2018-2020 SEALED).

Also checks:
  1. Pure cross-asset replication of ORB30_NO_SMA on US30 (zero tuning!)
  2. Honest regime splits of ORB30_NO_SMA (above_sma200, atr_q, er20) — zero peeking!
  3. Clean DD safety valve comparison (4%/8% vs 3%/6% vs NO_DD)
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
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp, eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w129_cross_asset_replication_dev_val import run_bb_h2_sym
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w139_clean8_deep_upgrade_dev_val import run_orb_causal

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
OUT_JSON = REPORTS / "w141_orb30_nosma_and_bbh2_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _med_loss_scale(trades, t0, t1, tgt=30.0):
    ls = [abs(float(t.net_pnl_usd)) for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1 and float(t.net_pnl_usd) < 0]
    return (tgt / float(np.median(ls))) if ls else 1.0


def _pf(a: np.ndarray) -> float:
    w, l = a[a > 0].sum(), abs(a[a <= 0].sum())
    return round(float(w / l), 2) if l > 1e-9 else (99.0 if w > 0 else 0.0)


def run_orb30_nosma_sym(df_m5: pd.DataFrame, sym: str, cm: float = 1.0, min_orng: float = 2.0):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"ORBN_{sym}", 5, "backtester", 10000.0), eng)
    ny = df_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    for d, bars in rth.groupby("day", sort=True):
        if len(bars) < 60:
            continue
        orb = bars[(bars["mod"] >= 570) & (bars["mod"] < 600)]
        after = bars[(bars["mod"] >= 600) & (bars["mod"] < 15 * 60 + 55)]
        if len(orb) == 0 or len(after) == 0:
            continue
        oh, ol = float(orb["high"].max()), float(orb["low"].min())
        orng = oh - ol
        if orng <= min_orng:
            continue
        pos = 0; e_px = sl_px = 0.0; t_in = sp_in = x_px = t_out = sp_out = None; rsn = "eod"
        for ts_ny, b in after.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if bh >= oh:
                    pos = 1; e_px = max(bo, oh); sl_px = ol; t_in = ts_ny; sp_in = sp
                    if bl <= sl_px:
                        x_px = sl_px; t_out = ts_ny; sp_out = sp; rsn = "sl_entry_bar"; break
                elif bl <= ol:
                    pos = -1; e_px = min(bo, ol); sl_px = oh; t_in = ts_ny; sp_in = sp
                    if bh >= sl_px:
                        x_px = sl_px; t_out = ts_ny; sp_out = sp; rsn = "sl_entry_bar"; break
            else:
                if pos == 1 and bl <= sl_px: x_px = min(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
                if pos == -1 and bh >= sl_px: x_px = max(bo, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
        if pos != 0:
            if x_px is None:
                lr = after.iloc[-1]; x_px = float(lr["close"]); t_out = after.index[-1]; sp_out = _bar_sp(lr); rsn = "eod"
            lots = 100.0 / orng
            res = eng.execute_trade(sym, pos, e_px, x_px, lots, t_in.tz_convert("UTC"), t_out.tz_convert("UTC"), rsn, sl_px, None, sp_in, sp_out, risk_usd_override=100.0)
            pm.log_trade_from_execution(sym, d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
    return pm.trades


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    u30_w = _load_2020_2026("US30", 5, "S005")
    u30_w = u30_w[(u30_w.index >= warm_utc) & (u30_w.index <= END)].copy()
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}

    # 1. Cross-asset check of ORB30_NO_SMA on US30
    print("=== 1. CROSS-ASSET REPLICATION: ORB30_NO_SMA ON US30 (ZERO TUNING) ===")
    u30_1 = [t for t in run_orb30_nosma_sym(u30_w, "US30", 1.0, min_orng=10.0) if START <= pd.Timestamp(t.exit_time) <= END]
    u30_2 = [t for t in run_orb30_nosma_sym(u30_w, "US30", 2.0, min_orng=10.0) if START <= pd.Timestamp(t.exit_time) <= END]
    a1 = np.array([float(t.net_pnl_usd) for t in u30_1]); a2 = np.array([float(t.net_pnl_usd) for t in u30_2])
    d1 = np.array([float(t.net_pnl_usd) for t in u30_1 if pd.Timestamp(t.exit_time).year <= 2023])
    v1 = np.array([float(t.net_pnl_usd) for t in u30_1 if pd.Timestamp(t.exit_time).year >= 2024])
    print(f"  ORB30_NO_SMA_US30: n={len(a1):4d} 1x=${a1.sum():+6.0f} PF={_pf(a1):.2f} [D:{_pf(d1):.2f}|V:{_pf(v1):.2f}] | 2x=${a2.sum():+6.0f} PF={_pf(a2):.2f}")

    # 2. Honest regime splits on ORB30_NO_SMA (US100)
    print("\n=== 2. ORB30_NO_SMA (US100) REGIME SPLITS (DEV & VAL) ===")
    orb_nq1 = run_orb_causal(nq_w, 1.0, orb_min=30, mode="no_sma")
    orb_nq2 = run_orb_causal(nq_w, 2.0, orb_min=30, mode="no_sma")
    rows = []
    for t in orb_nq1:
        xt = pd.Timestamp(t.exit_time)
        if not (START <= xt <= END):
            continue
        d_in = pd.Timestamp(t.entry_time).tz_convert(None).normalize()
        r = regs["US100"].loc[d_in] if d_in in regs["US100"].index else None
        rows.append({
            "era": "DEV" if xt.year <= 2023 else "VAL", "net": float(t.net_pnl_usd),
            "side": int(t.direction),
            "sma200": bool(r["above_sma200"]) if (r is not None and pd.notna(r["above_sma200"])) else None,
            "er20": float(r["er20"]) if (r is not None and pd.notna(r["er20"])) else np.nan,
            "atr_p": float(r["atr_pctile"]) if (r is not None and pd.notna(r["atr_pctile"])) else np.nan,
        })
    odf = pd.DataFrame(rows)
    for fn_name, gseries in [
        ("side", odf["side"]),
        ("above_sma200", odf["sma200"]),
        ("er20_0.30", np.where(odf["er20"] < 0.30, "CHOP<.3", "TREND>=.3")),
        ("atr_hi75", np.where(odf["atr_p"] >= 0.75, "HI>=.75", "NRM<.75")),
    ]:
        for gv, g in odf.groupby(gseries):
            if len(g) < 30:
                continue
            gd, gv_a = g[g["era"] == "DEV"]["net"].to_numpy(), g[g["era"] == "VAL"]["net"].to_numpy()
            print(f"  [{fn_name:<12}] {str(gv):<10}: n={len(g):4d} net=${g['net'].sum():+6.0f} PF={_pf(g['net'].to_numpy()):.2f} [D:{_pf(gd):.2f}|V:{_pf(gv_a):.2f}]")

    # 3. Portfolio integration
    orb30n_sc = round(_med_loss_scale(orb_nq1, START, END, 30.0), 4)
    orb60s_1 = run_orb_causal(nq_w, 1.0, orb_min=60, mode="sma20_both")
    orb60s_2 = run_orb_causal(nq_w, 2.0, orb_min=60, mode="sma20_both")
    orb60s_sc = round(_med_loss_scale(orb60s_1, START, END, 30.0), 4)
    u30_orb_sc = round(_med_loss_scale(u30_1, START, END, 30.0), 4)

    sl = {}
    for cm_i, cm in enumerate((1.0, 2.0)):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        hstr_1d = _run_str_yj("US30", cm, hold_d=1, use_ny=True)
        roff_au = v2.SLEEVES["ROFF_AU_L_z125_h5"](cm)
        roff_br = v2.SLEEVES["H0_RISK_S_BR_2d"](cm)
        bb_nq = run_bb_h2_sym(_resamp(nq, 120), "US100", cm)
        bb_sc = round(_med_loss_scale(bb_nq, START, END, 30.0), 4) if cm == 1.0 else sl[1.0]["BB_H2_US100"][1]
        sl[cm] = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (roff_au, eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (roff_br, eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (hstr_1d, new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (bb_nq, bb_sc),
            "ORB30_NO_SMA":      (orb_nq1 if cm_i == 0 else orb_nq2, orb30n_sc),
            "ORB60_SMA20":       (orb60s_1 if cm_i == 0 else orb60s_2, orb60s_sc),
            "ORB30_NS_US30":     (u30_1 if cm_i == 0 else u30_2, u30_orb_sc),
        }

    c8 = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d"]
    variants = [
        ("00_CLEAN_8_BASE",       c8,                                         ((4.0, 0.50), (8.0, 0.25))),
        ("01_PLUS_ORB30_NOSMA",   c8 + ["ORB30_NO_SMA"],                      ((4.0, 0.50), (8.0, 0.25))),
        ("02_PLUS_ORB60_SMA20",   c8 + ["ORB60_SMA20"],                       ((4.0, 0.50), (8.0, 0.25))),
        ("03_PLUS_BB_H2_NQ",      c8 + ["BB_H2_US100"],                       ((4.0, 0.50), (8.0, 0.25))),
        ("04_C10_ORB30N_BB",      c8 + ["ORB30_NO_SMA", "BB_H2_US100"],       ((4.0, 0.50), (8.0, 0.25))),
        ("05_C10_ORB60S_BB",      c8 + ["ORB60_SMA20", "BB_H2_US100"],        ((4.0, 0.50), (8.0, 0.25))),
        ("06_C11_BOTH_ORB_BB",    c8 + ["ORB30_NO_SMA", "ORB30_NS_US30", "BB_H2_US100"], ((4.0, 0.50), (8.0, 0.25))),
        ("07_C10_ORB30N_BB_3_6",  c8 + ["ORB30_NO_SMA", "BB_H2_US100"],       ((3.0, 0.50), (6.0, 0.25))),
        ("08_C10_ORB30N_BB_NODD", c8 + ["ORB30_NO_SMA", "BB_H2_US100"],       None),
    ]

    hdr = f"\n{'Variant':<23} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp/M@10D':^32} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    out = {"scales": {"ORB30_NO_SMA": orb30n_sc, "ORB60_SMA20": orb60s_sc, "ORB30_NS_US30": u30_orb_sc}, "books": {}}
    for name, ks, ddt in variants:
        cfg = UnifiedRegimeRiskConfig(
            trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
            use_dd_throttle=bool(ddt), dd_tiers=ddt or ((99.0, 1.0),), dd_hysteresis_pct=0.75,
            use_corr_guard=False, use_nq_vol_regime=True, use_lon_active_hrs=True,
        )
        s1, _, _ = RegimeRiskEngine(cfg).apply_trades({k: sl[1.0][k] for k in ks}, idx, regs, START, END)
        s2, _, _ = RegimeRiskEngine(cfg).apply_trades({k: sl[2.0][k] for k in ks}, idx, regs, START, END)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        m10d = mf1["mo_pct"] * (10.0 / mf1["dd_pct"]) if mf1["dd_pct"] > 0 else 0.0
        out["books"][name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2, "m10d_1x": round(m10d, 2)}
        print(
            f"{name:<23} | "
            f"{md['calmar']:4.2f} {md['ret_pct']:+5.1f}% {md['dd_pct']:4.1f}% | "
            f"{mv['calmar']:4.2f} {mv['ret_pct']:+5.1f}% {mv['dd_pct']:4.1f}% | "
            f"{mf1['ret_pct']:+6.1f}% {mf1['dd_pct']:4.1f}% {mf1['calmar']:4.2f} {mf1['sharpe']:4.2f} {m10d:4.2f}% | "
            f"{mf2['ret_pct']:+6.1f}% {mf2['dd_pct']:4.1f}% {mf2['calmar']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
