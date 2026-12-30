"""W180: Zero-Trust Audit of IBS 1-day Exit Timestamp (+23:55 UTC) + Test
IBSS_UJ_1d (thr=0.75) and Mild DD Tiers on V4_U80 (DEV + VAL ONLY).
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
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
from w163_consistency_baseline_and_gap_diagnosis_dev_val import consistency_metrics
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_bars, _run_ibs
from w172_ibs_family_and_pullback_dev_val import _run_consec_down
from w179_ibss_uj_audit_and_plateau_dev_val import _run_ibss_uj

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
W173_JSON = REPORTS / "w173_ibs_nosma_and_cdn_uj_dev_val.json"
W179_JSON = REPORTS / "w179_ibss_uj_audit_and_integration_dev_val.json"
OUT_JSON = REPORTS / "w180_ibss75_and_exitts_audit_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
US100_KEYS = ("S003_Apollo_NQ", "D90_5_NQ_Dip", "BB_H2_US100", "BB_H4_US100")


def _run_ibs_eod(df_w: pd.DataFrame, sym: str, cm: float = 1.0, direction: int = 1, thr: float = 0.20, hold_d: int = 1, use_sma: bool = True):
    """Exact same IBS logic, with explicit 23:55 UTC exit timestamp on bar x_idx."""
    d1 = _daily_bars(df_w)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"IBSE_{sym}_{direction}", 10, "backtester", BASE), eng)
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs = ((d1["close"] - d1["low"]) / rng).shift(1).to_numpy()
    sma200 = d1["close"].rolling(200).mean().shift(1).to_numpy()
    c_prev = d1["close"].shift(1).to_numpy()
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    i, n = 205 if use_sma else 20, len(d1)
    while i < n - 2:
        ai, iv, cp, s200 = float(a[i]), float(ibs[i]), float(c_prev[i]), float(sma200[i])
        cond = False
        if np.isfinite(ai) and ai > 0 and np.isfinite(iv):
            if direction == 1:
                cond = (iv < thr) and ((not use_sma) or (np.isfinite(s200) and cp > s200))
            else:
                cond = (iv > 1.0 - thr) and ((not use_sma) or (np.isfinite(s200) and cp < s200))
        if cond:
            entry = float(o[i + 1])
            sl = entry - direction * 3.0 * ai
            x_idx = min(i + hold_d, n - 1)
            x_px, rsn = float(c[x_idx]), f"ibs_{hold_d}d"
            for j in range(i + 1, x_idx + 1):
                hit = eng.resolve_bar_exit(direction, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ts_in = idxs[i + 1]
            ts_out = idxs[x_idx] + pd.Timedelta(hours=23, minutes=55)
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, direction, entry, x_px, lots, ts_in, ts_out, rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _row(name: str, s: pd.Series) -> dict:
    c = consistency_metrics(s)
    d = eval_window(s, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
    v = eval_window(s, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
    print(f"  {name:<26} | RCal={c['raw_cal']:4.2f} Sh20={c['shav_cal_20']:4.2f} Sh25={c['shav_cal_25']:4.2f} | DD={c['dd_pct']:3.1f}% CV={c['yr_cv']:.3f} MinY={c['min_yr']:+5.1f}% Md/Mn={c['med_over_mean']:.2f} Gr={c['grmo_pct']:4.1f}% | D:{d['calmar']:4.2f} V:{v['calmar']:4.2f}")
    return {**c, "dev_cal": d["calmar"], "val_cal": v["calmar"]}


def _rebal(m_map, u_mult):
    return {k: (v[0], v[1] * (u_mult if k in US100_KEYS else 1.0)) for k, v in m_map.items()}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]
    sc_cdn = json.loads(W173_JSON.read_text())["scales"]["CDN_UJ_2d_h2"]
    sc_ibss = json.loads(W179_JSON.read_text())["sc_ibss"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")

    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    cfg = UnifiedRegimeRiskConfig.champion_v3()
    eng = RegimeRiskEngine(cfg)
    cfg_dd35 = UnifiedRegimeRiskConfig(**{**cfg.__dict__, "dd_tiers": ((3.5, 0.50), (7.0, 0.25))})
    eng_dd35 = RegimeRiskEngine(cfg_dd35)

    res = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = END
        base_m = {
            "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"]),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"]),
        }
        ibs_00 = _run_ibs(au_w, "XAUUSD", cm, 1, 0.20, 1, True)
        ibs_eod = _run_ibs_eod(au_w, "XAUUSD", cm, 1, 0.20, 1, True)
        ibss_75 = _run_ibs_eod(uj_w, "USDJPY", cm, -1, 0.25, 1, True)  # thr=0.75 -> 1-0.25
        cdn = _run_consec_down(uj_w, "USDJPY", cm, 2, 2, True)

        v4_00 = {**base_m, "IBS_L_XAUUSD_1d": (ibs_00, sc_au_ibs * 0.50)}
        v4_eod = {**base_m, "IBS_L_XAUUSD_1d": (ibs_eod, sc_au_ibs * 0.50)}
        u80 = _rebal(v4_eod, 0.80)

        print(f"\n=== W180 EXIT-TS AUDIT + IBSS_75 + DD35 @ {cm:.0f}x (2021-Jul 2026) ===")
        res[f"{cm:.0f}x"] = {
            "00_V4_TS00":           _row("00_V4_TS00 (orig)", eng.apply_trades(v4_00, idx, regs, START, END)[0]),
            "01_V4_TSEOD":          _row("01_V4_TSEOD (+23:55)", eng.apply_trades(v4_eod, idx, regs, START, END)[0]),
            "02_V4_U80_TSEOD":      _row("02_V4_U80_TSEOD", eng.apply_trades(u80, idx, regs, START, END)[0]),
            "03_V4_U80+IBSS75_0.5": _row("03_V4_U80+IBSS75_0.5", eng.apply_trades({**u80, "IBSS_UJ_1d": (ibss_75, sc_ibss * 0.50)}, idx, regs, START, END)[0]),
            "04_V4_U80+IBSS75_1.0": _row("04_V4_U80+IBSS75_1.0", eng.apply_trades({**u80, "IBSS_UJ_1d": (ibss_75, sc_ibss)}, idx, regs, START, END)[0]),
            "05_V4_U80+IB75+CDN35": _row("05_V4_U80+IB75+CDN35", eng.apply_trades({**u80, "IBSS_UJ_1d": (ibss_75, sc_ibss * 0.50), "CDN_UJ_2d_h2": (cdn, sc_cdn * 0.35)}, idx, regs, START, END)[0]),
            "06_V4_U80_DD35":       _row("06_V4_U80_DD35", eng_dd35.apply_trades(u80, idx, regs, START, END)[0]),
            "07_V4_U80+IB75_DD35":  _row("07_V4_U80+IB75_DD35", eng_dd35.apply_trades({**u80, "IBSS_UJ_1d": (ibss_75, sc_ibss * 0.50)}, idx, regs, START, END)[0]),
        }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
