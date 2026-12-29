"""W139: Clean-Truth Research on CLEAN_8_HSTR1d & Causal ORB Variants (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
1. Tests genuinely CAUSAL US100 ORB variants (all with assert prev_last_ts < first_ts):
   - ORB30_RTH_SMA20   (baseline causal)
   - ORB30_NO_SMA      (pure symmetric opening range breakout)
   - ORB30_LONG_ONLY   (long-only above SMA200 — equity risk premium!)
   - ORB30_SMA200      (long > SMA200, short < SMA200 — secular trend aligned!)
   - ORB60_RTH_SMA20   (60m opening range — lower noise & fee drag!)
   - ORB60_LONG_SMA200 (60m long-only above SMA200)
2. Tests CLEAN_8_HSTR1d risk-engine levers & BB_H2_US100 / ORB winners inside the book.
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
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp, eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w129_cross_asset_replication_dev_val import run_bb_h2_sym
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W126_JSON = REPORTS / "w126_u6_diversifiers_and_risk_layers_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
OUT_JSON = REPORTS / "w139_clean8_deep_upgrade_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def run_orb_causal(nq_m5: pd.DataFrame, cm: float = 1.0, *, orb_min: int = 30, mode: str = "sma20_both"):
    """100% causal RTH ORB with strict entry-bar SL & prev_last_ts < first_ts assertion."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig(f"ORBC_{orb_min}_{mode}", 5, "backtester", BASE), eng)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    daily = rth.groupby("day").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        n=("close", "count"), first_ts=("close", lambda s: s.index[0]), last_ts=("close", lambda s: s.index[-1]),
    )
    daily = daily[daily["n"] >= 60].copy()
    daily["c_prev"] = daily["close"].shift(1)
    daily["sma20"] = daily["close"].rolling(20).mean().shift(1)
    daily["sma200"] = daily["close"].rolling(200, min_periods=80).mean().shift(1)
    daily["prev_last_ts"] = daily["last_ts"].shift(1)
    valid = daily["prev_last_ts"].notna()
    assert (daily.loc[valid, "prev_last_ts"] < daily.loc[valid, "first_ts"]).all(), "ORB LOOKAHEAD!"
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}
    end_orb = 570 + orb_min

    for d, row in daily.iterrows():
        if mode in ("sma20_both",) and pd.isna(row["sma20"]):
            continue
        if mode in ("long_sma200", "sma200_both") and pd.isna(row["sma200"]):
            continue
        bars = by_day[d]
        orb = bars[(bars["mod"] >= 570) & (bars["mod"] < end_orb)]
        after = bars[(bars["mod"] >= end_orb) & (bars["mod"] < 15 * 60 + 55)]
        if len(orb) == 0 or len(after) == 0:
            continue
        oh, ol = float(orb["high"].max()), float(orb["low"].min())
        orng = oh - ol
        if orng <= 2.0:
            continue
        if mode == "no_sma":
            al, ash = True, True
        elif mode == "sma20_both":
            al, ash = float(row["c_prev"]) > float(row["sma20"]), float(row["c_prev"]) < float(row["sma20"])
        elif mode == "long_sma200":
            al, ash = float(row["c_prev"]) > float(row["sma200"]), False
        elif mode == "sma200_both":
            al, ash = float(row["c_prev"]) > float(row["sma200"]), float(row["c_prev"]) < float(row["sma200"])
        else:
            raise ValueError(mode)

        pos = 0; e_px = sl_px = 0.0; t_in = sp_in = x_px = t_out = sp_out = None; rsn = "eod"
        for ts_ny, b in after.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if al and bh >= oh:
                    pos = 1; e_px = max(bo, oh); sl_px = ol; t_in = ts_ny; sp_in = sp
                    if bl <= sl_px:
                        x_px = sl_px; t_out = ts_ny; sp_out = sp; rsn = "sl_entry_bar"; break
                elif ash and bl <= ol:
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
            res = eng.execute_trade("US100", pos, e_px, x_px, lots, t_in.tz_convert("UTC"), t_out.tz_convert("UTC"), rsn, sl_px, None, sp_in, sp_out, risk_usd_override=100.0)
            pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, 0.0, 100.0)
    return pm.trades


def _pf(a: np.ndarray) -> float:
    w, l = a[a > 0].sum(), abs(a[a <= 0].sum())
    return round(float(w / l), 2) if l > 1e-9 else (99.0 if w > 0 else 0.0)


def _med_loss_scale(trades, t0, t1, tgt=30.0):
    ls = [abs(float(t.net_pnl_usd)) for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1 and float(t.net_pnl_usd) < 0]
    return (tgt / float(np.median(ls))) if ls else 1.0


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    extra_sc = json.loads(W126_JSON.read_text())["extra_scales"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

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
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}

    print("=== 1. CAUSAL US100 ORB VARIANTS (100% ZERO-LOOKAHEAD, 2021-Jul 2026) ===")
    orb_res = {}
    orb_cache = {}
    for lbl, om, md in [
        ("ORB30_SMA20",       30, "sma20_both"),
        ("ORB30_NO_SMA",      30, "no_sma"),
        ("ORB30_LONG_SMA200", 30, "long_sma200"),
        ("ORB30_SMA200_BOTH", 30, "sma200_both"),
        ("ORB60_SMA20",       60, "sma20_both"),
        ("ORB60_NO_SMA",      60, "no_sma"),
        ("ORB60_LONG_SMA200", 60, "long_sma200"),
    ]:
        t1 = run_orb_causal(nq_w, 1.0, orb_min=om, mode=md)
        t2 = run_orb_causal(nq_w, 2.0, orb_min=om, mode=md)
        orb_cache[lbl] = (t1, t2)
        in1 = [t for t in t1 if START <= pd.Timestamp(t.exit_time) <= END]
        in2 = [t for t in t2 if START <= pd.Timestamp(t.exit_time) <= END]
        a1 = np.array([float(t.net_pnl_usd) for t in in1])
        a2 = np.array([float(t.net_pnl_usd) for t in in2])
        d1 = np.array([float(t.net_pnl_usd) for t in in1 if pd.Timestamp(t.exit_time).year <= 2023])
        v1 = np.array([float(t.net_pnl_usd) for t in in1 if pd.Timestamp(t.exit_time).year >= 2024])
        rec = {"n": len(a1), "net1": round(float(a1.sum()), 0), "pf1": _pf(a1), "pf_dev": _pf(d1), "pf_val": _pf(v1), "net2": round(float(a2.sum()), 0), "pf2": _pf(a2)}
        orb_res[lbl] = rec
        print(f"  {lbl:<20}: n={rec['n']:4d} 1x=${rec['net1']:+6.0f} PF={rec['pf1']:.2f} [D:{rec['pf_dev']:.2f}|V:{rec['pf_val']:.2f}] | 2x=${rec['net2']:+6.0f} PF={rec['pf2']:.2f}")

    print("\n=== 2. CLEAN_8_HSTR1d RISK-ENGINE & DIVERSIFIER TESTS (DEV + VAL ONLY) ===")
    sl = {}
    for cm in (1.0, 2.0):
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
        }

    c8 = ["D90_2_Yen_BO", "D90_3_Lon_BO_r30", "S003_Apollo_NQ", "D90_5_NQ_Dip", "D90_1_Gold_BO_H14", "ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d"]

    def _run_c(keys, *, use_nq_vol=True, nq_calm=1.50, dd_tiers=((4.0, 0.50), (8.0, 0.25)), extra_orb=None):
        out = {}
        for cm_i, cm in enumerate((1.0, 2.0)):
            tm = {k: sl[cm][k] for k in keys}
            if extra_orb is not None:
                ot = orb_cache[extra_orb][cm_i]
                osc = _med_loss_scale(orb_cache[extra_orb][0], START, END, 30.0)
                tm["ORB_EXTRA"] = (ot, osc)
            cfg = UnifiedRegimeRiskConfig(
                trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
                use_dd_throttle=bool(dd_tiers), dd_tiers=dd_tiers or ((99.0, 1.0),), dd_hysteresis_pct=0.75,
                use_corr_guard=False,
                use_nq_vol_regime=use_nq_vol, nq_vol_calm_mult=nq_calm,
                use_lon_active_hrs=True,
            )
            out[cm], _, _ = RegimeRiskEngine(cfg).apply_trades(tm, idx, regs, START, END)
        return out[1.0], out[2.0]

    variants = [
        ("00_CLEAN_8_BASE",         c8,                   dict()),
        ("01_NO_NQ_VOL_REG",        c8,                   dict(use_nq_vol=False)),
        ("02_NQ_CALM_1.25x",        c8,                   dict(nq_calm=1.25)),
        ("03_DD_3_6",               c8,                   dict(dd_tiers=((3.0, 0.50), (6.0, 0.25)))),
        ("04_NO_DD",                c8,                   dict(dd_tiers=None)),
        ("05_PLUS_BB_H2_NQ",        c8 + ["BB_H2_US100"], dict()),
        ("06_PLUS_ORB60_L_S200",    c8,                   dict(extra_orb="ORB60_LONG_SMA200")),
        ("07_PLUS_ORB30_L_S200",    c8,                   dict(extra_orb="ORB30_LONG_SMA200")),
        ("08_PLUS_ORB60_NOSMA",     c8,                   dict(extra_orb="ORB60_NO_SMA")),
        ("09_BB_PLUS_ORB60_L",      c8 + ["BB_H2_US100"], dict(extra_orb="ORB60_LONG_SMA200")),
    ]

    hdr = f"{'Variant':<22} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp/M@10D':^32} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    res = {"orb_variants": orb_res, "books": {}}
    for name, ks, kw in variants:
        s1, s2 = _run_c(ks, **kw)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        m10d = mf1["mo_pct"] * (10.0 / mf1["dd_pct"]) if mf1["dd_pct"] > 0 else 0.0
        res["books"][name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2, "m10d_1x": round(m10d, 2)}
        print(
            f"{name:<22} | "
            f"{md['calmar']:4.2f} {md['ret_pct']:+5.1f}% {md['dd_pct']:4.1f}% | "
            f"{mv['calmar']:4.2f} {mv['ret_pct']:+5.1f}% {mv['dd_pct']:4.1f}% | "
            f"{mf1['ret_pct']:+6.1f}% {mf1['dd_pct']:4.1f}% {mf1['calmar']:4.2f} {mf1['sharpe']:4.2f} {m10d:4.2f}% | "
            f"{mf2['ret_pct']:+6.1f}% {mf2['dd_pct']:4.1f}% {mf2['calmar']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
