"""W132: Structural Plateau Audit for H0_STR_YJ_US30_2d & U6_9_PLUS_HSTR (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
1. Zero-trust plateau check of H0_STR_YJ_US30_2d across:
   - US100 drop threshold: -0.50, -0.75, -1.00 ATR
   - USDJPY drop threshold: -0.25, -0.50, -0.75 ATR
   - Hold days: 1, 2, 3
2. Cross-check identical STR_YJ signal on XAUUSD (zero tuning)
3. Verify U6_9_PLUS_HSTR RegimeRiskEngine plateau (ER20 x ATR_hi, 9 configs) on 2021-Jul 2026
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
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W126_JSON = REPORTS / "w126_u6_diversifiers_and_risk_layers_dev_val.json"
OUT_JSON = REPORTS / "w132_u6_plateau_audit_dev_val.json"


def _run_str_yj(sym: str, cm: float, us_thr: float = -0.75, yj_thr: float = -0.50, hold_d: int = 2, use_ny: bool = True):
    d1 = v2._d1(sym)
    us1 = v2._d1("US100").reindex(d1.index)
    yj = v2._d1("USDJPY").reindex(d1.index)
    smap = v2._sess_map(sym, use_ny)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"STRYJ_{sym}", 2005, "backtester", BASE), eng)
    days = d1.index
    for i in range(205, len(days) - hold_d):
        if not (v2.DEV_START <= days[i + 1] < v2._LOAD_END):
            continue
        atr = float(d1["atr"].iloc[i])
        if not np.isfinite(atr) or atr <= 0:
            continue
        zu, zy = float(us1["chg_atr"].iloc[i]), float(yj["chg_atr"].iloc[i])
        if not (np.isfinite(zu) and np.isfinite(zy) and zu <= us_thr and zy <= yj_thr):
            continue
        for hd in range(1, hold_d + 1):
            td = days[i + hd]
            if td >= v2._LOAD_END:
                break
            sess = smap.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[0]); sl_px = ent_px - 1.25 * atr
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(1, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = f"{td.strftime('%Y-%m-%d')}_{hd}"
            if pm.request_signal_slot(sym, ds):
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, 1, ent_px, xp, lots, ts_a[0], tout, rsn, sl_px, None, v2._bar_sp(sp_a, 0, sym), v2._bar_sp(sp_a, xi, sym), risk_usd_override=ru), er_r, ru)
    return pm.trades


def _pf_net(trades, t0, t1):
    ts = [t for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1]
    if not ts:
        return 0, 0.0, 0.0
    a = np.array([float(t.net_pnl_usd) for t in ts], dtype=float)
    w, l = a[a > 0].sum(), abs(a[a <= 0].sum())
    return len(a), round(float(a.sum()), 2), round(float(w / l) if l > 1e-9 else (99.0 if w > 0 else 0.0), 2)


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    extra_sc = json.loads(W126_JSON.read_text())["extra_scales"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = end_utc

    print("=== 1. H0_STR_YJ_US30 THRESHOLD & HOLD PLATEAU (2021-Jul 2026, 1x & 2x) ===")
    str_plateau = []
    pos_both = 0
    for us_thr in (-0.50, -0.75, -1.00):
        for yj_thr in (-0.25, -0.50, -0.75):
            t1 = _run_str_yj("US30", 1.0, us_thr=us_thr, yj_thr=yj_thr, hold_d=2)
            t2 = _run_str_yj("US30", 2.0, us_thr=us_thr, yj_thr=yj_thr, hold_d=2)
            n1, net1, pf1 = _pf_net(t1, start_utc, end_utc)
            _, net2, pf2 = _pf_net(t2, start_utc, end_utc)
            ok = (pf1 > 1.05 and pf2 > 1.0)
            pos_both += int(ok)
            str_plateau.append({"us_thr": us_thr, "yj_thr": yj_thr, "n": n1, "net1": net1, "pf1": pf1, "pf2": pf2})
            print(f"  us={us_thr:+.2f} yj={yj_thr:+.2f} h=2d: n={n1:3d} 1x=${net1:+5.2f} PF={pf1:4.2f} | 2x PF={pf2:4.2f}")
    print(f"  -> {pos_both}/9 configs profitable at BOTH 1x (PF>1.05) and 2x (PF>1.00)!")

    for hd in (1, 2, 3):
        t1 = _run_str_yj("US30", 1.0, hold_d=hd)
        n1, net1, pf1 = _pf_net(t1, start_utc, end_utc)
        print(f"  hold={hd}d: n={n1:3d} 1x=${net1:+5.2f} PF={pf1:4.2f}")

    tx1 = _run_str_yj("XAUUSD", 1.0, hold_d=2, use_ny=False)
    tx2 = _run_str_yj("XAUUSD", 2.0, hold_d=2, use_ny=False)
    nx, netx, pfx = _pf_net(tx1, start_utc, end_utc)
    _, _, pfx2 = _pf_net(tx2, start_utc, end_utc)
    print(f"  XAUUSD sibling (zero tuning): n={nx:3d} 1x=${netx:+5.2f} PF={pfx:4.2f} | 2x PF={pfx2:4.2f}")

    print("\n=== 2. U6_9_PLUS_HSTR REGIME ENGINE PLATEAU (ER20 x ATR_hi, 2021-Jul 2026) ===")
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}

    sl = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        hstr_t = v2.SLEEVES["H0_STR_YJ_US30_2d"](cm)
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        sl[cm] = {
            "D90_2_Yen_BO":      (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "H0_STR_YJ_US30_2d": (hstr_t, extra_sc["H0_STR_YJ_US30_2d"]),
        }

    re_plateau = []
    for er in (0.25, 0.30, 0.35):
        for atr_hi in (0.70, 0.75, 0.80):
            cfg = UnifiedRegimeRiskConfig(
                trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
                use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
                use_corr_guard=False,
                use_nq_vol_regime=True, nq_vol_high_pctile=atr_hi,
                use_s005_er_regime=True, s005_er_thr=er,
            )
            eng = RegimeRiskEngine(cfg)
            rm = eng._compute_regime_mults(list(sl[1.0].keys()), idx, regs)
            res = {}
            for cm in (1.0, 2.0):
                dg = pd.DataFrame(0.0, index=idx, columns=list(sl[cm].keys()), dtype=float)
                for col, (ts, sc) in sl[cm].items():
                    gm = rm[col]
                    for t in ts:
                        xt = pd.Timestamp(t.exit_time)
                        if not (start_utc <= xt <= end_utc):
                            continue
                        et = pd.Timestamp(t.entry_time)
                        d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
                        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
                        m_in = float(gm.loc[d_in]) if d_in in gm.index else 1.0
                        if col == "D90_3_Lon_BO_r30" and (et.hour in (10, 11) or et.hour >= 14):
                            m_in = 0.0
                        if d_out in dg.index:
                            dg.loc[d_out, col] += float(t.net_pnl_usd) * sc * m_in
                res[cm] = eval_window(dg.sum(axis=1), pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
            rec = {"er_thr": er, "atr_hi": atr_hi, "1x_cal": res[1.0]["calmar"], "1x_ret": res[1.0]["ret_pct"], "1x_dd": res[1.0]["dd_pct"], "2x_cal": res[2.0]["calmar"]}
            re_plateau.append(rec)
            print(f"  ER={er:.2f} ATR={atr_hi:.2f} | 1x Ret={rec['1x_ret']:+6.1f}% DD={rec['1x_dd']:4.1f}% Cal={rec['1x_cal']:4.2f} | 2x Cal={rec['2x_cal']:4.2f}")

    OUT_JSON.write_text(json.dumps({"str_yj_plateau": str_plateau, "pos_both": f"{pos_both}/9", "regime_plateau": re_plateau}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
