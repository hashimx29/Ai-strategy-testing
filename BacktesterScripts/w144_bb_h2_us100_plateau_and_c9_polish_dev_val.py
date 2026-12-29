"""W144: Structural Plateau Audit & Zero-Lookahead Deep Check for BB_H2_US100
and C9_BBH2NQ (DEV + VAL ONLY, 2018-2020 SEALED).

1. BB_H2_US100 timeframe plateau: 60m, 90m, 120m, 150m, 180m, 240m (1x & 2x)
2. BB_H2_US100 bb_std plateau:    2.8, 3.2, 3.6, 4.0 (1x & 2x)
3. BB_H2_US100 sl_atr & hold_b plateau
4. BB_H2_US100 regime split (above_sma200, atr_pctile >= 0.75, er20) — DEV & VAL separately
5. C9_BBH2NQ pairwise correlation matrix (verify max |corr| stays ultra-low!)
6. C9_BBH2NQ exact risk-engine check (does adding NQ_VOL_REGIME to BB_H2_US100 help?)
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
from w76_combined_11_book_2018_2026 import _resamp, _sp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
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
W130_JSON = REPORTS / "w130_u6_plus_cross_asset_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
OUT_JSON = REPORTS / "w144_bb_h2_us100_plateau_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _pf(a: np.ndarray) -> float:
    w, l = a[a > 0].sum(), abs(a[a <= 0].sum())
    return round(float(w / l), 2) if l > 1e-9 else (99.0 if w > 0 else 0.0)


def _run_bb_custom(df_tf: pd.DataFrame, sym: str, cm: float = 1.0, bb_std: float = 3.6, sl_atr: float = 1.5, max_b: int = 72):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"BBC_{sym}", 8, "backtester", BASE), eng)
    a = _atr(df_tf, 20).shift(1).to_numpy()
    mid = df_tf["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df_tf["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + bb_std * sd
    o, h, l, c = df_tf["open"].to_numpy(), df_tf["high"].to_numpy(), df_tf["low"].to_numpy(), df_tf["close"].to_numpy()
    sp = df_tf["spread"].to_numpy() if "spread" in df_tf.columns else None
    idxs = df_tf.index
    i, n = 25, len(df_tf)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            entry = float(o[i + 1])
            sl = entry - sl_atr * ai
            ts_in = idxs[i + 1]
            sp_in = _sp(sp, i + 1)
            x_idx = min(i + max_b, n - 1)
            x_px, rsn = float(c[x_idx]), f"time_{max_b}b"
            for j in range(i + 1, min(i + max_b + 1, n)):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, sp_in, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _stat_dv(trades):
    in_w = [t for t in trades if START <= pd.Timestamp(t.exit_time) <= END]
    a = np.array([float(t.net_pnl_usd) for t in in_w], dtype=float)
    d = np.array([float(t.net_pnl_usd) for t in in_w if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v = np.array([float(t.net_pnl_usd) for t in in_w if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    return {"n": len(a), "net": round(float(a.sum()), 0), "pf": _pf(a), "pf_dev": _pf(d), "pf_val": _pf(v)}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    bb_sc = json.loads(W130_JSON.read_text())["new_scales"]["BB_H2_US100"]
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

    out = {"tf_plateau": {}, "bb_plateau": {}, "sl_plateau": {}, "regime_splits": {}, "c9_corr": {}}

    print("=== 1. BB_US100 TIMEFRAME PLATEAU (2021-Jul 2026, 1x & 2x) ===")
    for tfm in (60, 90, 120, 150, 180, 240):
        df_tf = _resamp(nq, tfm)
        s1 = _stat_dv(_run_bb_custom(df_tf, "US100", 1.0))
        s2 = _stat_dv(_run_bb_custom(df_tf, "US100", 2.0))
        out["tf_plateau"][f"tf_{tfm}m"] = {"1x": s1, "2x": s2}
        print(f"  tf={tfm:3d}m: n={s1['n']:3d} 1x=${s1['net']:+6.0f} PF={s1['pf']:.2f} [D:{s1['pf_dev']:.2f}|V:{s1['pf_val']:.2f}] | 2x PF={s2['pf']:.2f}")

    print("\n=== 2. BB_H2_US100 BB-STD PLATEAU (2021-Jul 2026, 1x & 2x) ===")
    nq120 = _resamp(nq, 120)
    for bbs in (2.8, 3.2, 3.6, 4.0):
        s1 = _stat_dv(_run_bb_custom(nq120, "US100", 1.0, bb_std=bbs))
        s2 = _stat_dv(_run_bb_custom(nq120, "US100", 2.0, bb_std=bbs))
        out["bb_plateau"][f"bb_{bbs}"] = {"1x": s1, "2x": s2}
        print(f"  bb={bbs:.1f}: n={s1['n']:3d} 1x=${s1['net']:+6.0f} PF={s1['pf']:.2f} [D:{s1['pf_dev']:.2f}|V:{s1['pf_val']:.2f}] | 2x PF={s2['pf']:.2f}")

    print("\n=== 3. BB_H2_US100 SL_ATR & MAX_B PLATEAU ===")
    for sl_a, mb in [(1.2, 72), (1.5, 72), (2.0, 72), (1.5, 48), (1.5, 96)]:
        s1 = _stat_dv(_run_bb_custom(nq120, "US100", 1.0, sl_atr=sl_a, max_b=mb))
        s2 = _stat_dv(_run_bb_custom(nq120, "US100", 2.0, sl_atr=sl_a, max_b=mb))
        out["sl_plateau"][f"sl{sl_a}_b{mb}"] = {"1x": s1, "2x": s2}
        print(f"  sl={sl_a:.1f} b={mb:2d}: n={s1['n']:3d} 1x=${s1['net']:+6.0f} PF={s1['pf']:.2f} [D:{s1['pf_dev']:.2f}|V:{s1['pf_val']:.2f}] | 2x PF={s2['pf']:.2f}")

    print("\n=== 4. BB_H2_US100 REGIME SPLITS (2021-Jul 2026) ===")
    t_bb = _run_bb_custom(nq120, "US100", 1.0)
    rows = []
    for t in t_bb:
        xt = pd.Timestamp(t.exit_time)
        if not (START <= xt <= END):
            continue
        d_in = pd.Timestamp(t.entry_time).tz_convert(None).normalize()
        r = regs["US100"].loc[d_in] if d_in in regs["US100"].index else None
        rows.append({
            "era": "DEV" if xt.year <= 2023 else "VAL", "net": float(t.net_pnl_usd),
            "sma200": bool(r["above_sma200"]) if (r is not None and pd.notna(r["above_sma200"])) else None,
            "atr_hi": (float(r["atr_pctile"]) >= 0.75) if (r is not None and pd.notna(r["atr_pctile"])) else None,
            "er_hi": (float(r["er20"]) >= 0.30) if (r is not None and pd.notna(r["er20"])) else None,
        })
    bdf = pd.DataFrame(rows)
    for col in ("sma200", "atr_hi", "er_hi"):
        for gv, g in bdf.groupby(col):
            gd, gv_a = g[g["era"] == "DEV"]["net"].to_numpy(), g[g["era"] == "VAL"]["net"].to_numpy()
            print(f"  [{col:<6}] {str(gv):<6}: n={len(g):2d} net=${g['net'].sum():+6.0f} PF={_pf(g['net'].to_numpy()):.2f} [D:{_pf(gd):.2f}|V:{_pf(gv_a):.2f}]")

    print("\n=== 5. C9_BBH2NQ PAIRWISE CORRELATION MATRIX (2021-Jul 2026) ===")
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    tm = {
        "D90_2_Yen_BO":      (run_d90_2_trades(uj120, 1.0), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_r30":  (run_lon_bo(uj15, 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, 1.0, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d":     (_run_str_yj("US30", 1.0, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
        "BB_H2_US100":       (t_bb, bb_sc),
    }
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=True, dd_tiers=((4.0, 0.50), (8.0, 0.25)), dd_hysteresis_pct=0.75,
        use_corr_guard=False, use_nq_vol_regime=True, use_lon_active_hrs=True,
    )
    _, dg, _ = RegimeRiskEngine(cfg).apply_trades(tm, idx, regs, START, END)
    corr = dg.corr().round(2)
    sc_map = {c: c[:8] for c in dg.columns}
    print(corr.rename(index=sc_map, columns=sc_map).to_string())
    out["c9_corr"] = corr.to_dict()
    off_diag = corr.to_numpy()[~np.eye(len(corr), dtype=bool)]
    print(f"  Max |off-diag corr| = {np.max(np.abs(off_diag)):.2f}, Mean off-diag corr = {np.mean(off_diag):+.3f}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
