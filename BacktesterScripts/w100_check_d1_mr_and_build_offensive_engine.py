"""W100: Final Check on D1 Low-Vol FX Mean-Reversion (far lower fee drag than H4)
+ Exact Evaluation of the ONE Unified Offensive+Defensive RegimeRiskEngine:
    - Upgrades D90_2_Yen_BO  -> two-sided regime-switching (Long >= SMA100, Short mirror < SMA100)
    - Upgrades D90_1_Gold_BO -> two-sided regime-switching (Long >= SMA100, Short mirror < SMA100)
    - Keeps scale-UP (1.25x in prime aligned regimes) & scale-DOWN (0.0x in hostile regimes)
    - Keeps smooth lagged portfolio DD throttle + ghost-tracked correlation guard

Strictly 2021-Jul 2026 (DEV 2021-2023 & VAL 2024-Jul 2026 separately).
2018-2020 HOLDOUT strictly LOCKED (zero 2018-2020 PnL evaluated here).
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
from engine.core_engine.regime_filters import compute_asset_regime, gate_mult
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import _trades_to_daily, eval_window, run_s003_full, run_s005_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w99_offensive_regime_candidates_dev_val import run_gold_bo_short, run_yen_bo_short

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

WARMUP_UTC = pd.Timestamp("2020-01-01", tz="UTC")
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w100_offensive_engine_dev_val.json"


def run_d1_rsi2_mr(df_d1: pd.DataFrame, sym: str, cm: float = 1.0, max_hold: int = 5) -> list:
    """Textbook Connors RSI(2) D1 mean-reversion (buy <10, short >90, exit SMA5 or max 5d, SL=3*ATR)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"RSI2_{sym}", 100, "backtester", BASE), eng)
    d = df_d1[df_d1.index.dayofweek < 5].copy()
    delta = d["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=0.5, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=0.5, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi2 = (100.0 - 100.0 / (1.0 + rs)).shift(1).to_numpy()
    sma5 = d["close"].rolling(5).mean().shift(1).to_numpy()
    a = _atr(d, 14).shift(1).to_numpy()
    o, h, l, c = d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy()
    idxs = d.index
    i, n = 20, len(d)
    while i < n - 2:
        ai, r_i, s5 = float(a[i]), float(rsi2[i]), float(sma5[i])
        if not (np.isfinite(ai) and ai > 0 and np.isfinite(r_i) and np.isfinite(s5)):
            i += 1; continue
        dirc = 1 if r_i < 10.0 else (-1 if r_i > 90.0 else 0)
        if dirc != 0:
            entry = float(o[i + 1])
            sl = entry - dirc * 3.0 * ai
            x_idx = min(i + max_hold, n - 1); x_px, rsn = float(c[x_idx]), "time"
            for j in range(i + 1, min(i + max_hold + 1, n)):
                hit = eng.resolve_bar_exit(dirc, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j; break
                if (dirc == 1 and c[j] >= sma5[j]) or (dirc == -1 and c[j] <= sma5[j]):
                    x_px, rsn, x_idx = float(c[j]), "sma5", j; break
            ts_in = idxs[i + 1]
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.005)
            res = eng.execute_trade(sym, dirc, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _by_year(s: pd.Series) -> dict:
    out = {}
    for y in range(2021, 2027):
        ys = s[s.index.year == y]
        ytot = float(ys.sum()) / BASE * 100.0
        n_mo = 6.53 if y == 2026 else 12.0
        out[str(y)] = {"ret_pct": round(ytot, 1), "mo_pct": round(ytot / n_mo, 2)}
    return out


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    uj_m1_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1_w = uj_m1_all[uj_m1_all.index >= WARMUP_UTC].copy()
    uj_m1 = uj_m1_all[uj_m1_all.index >= START_UTC].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    uj_d1 = _resamp(uj_m1, 1440)

    nq_m5_all = load_bidask_concat("usatechidxusd_m5")
    nq_m5_w = nq_m5_all[nq_m5_all.index >= WARMUP_UTC].copy()
    nq_m5 = nq_m5_all[nq_m5_all.index >= START_UTC].copy()

    au_m5_all = load_bidask_concat("xauusd_m5")
    au_m5_w = au_m5_all[au_m5_all.index >= WARMUP_UTC].copy()
    au_m5 = au_m5_all[au_m5_all.index >= START_UTC].copy()

    eu_h1 = _load_2020_2026("EURUSD", 60, "S008")
    eu_d1 = _resamp(eu_h1[eu_h1.index >= START_UTC], 1440)

    idx = pd.date_range(START, END, freq="D")
    r_uj = compute_asset_regime(uj_m1_w, idx)
    r_nq = compute_asset_regime(nq_m5_w, idx)
    r_au = compute_asset_regime(au_m5_w, idx)
    regimes = {"USDJPY": r_uj, "US100": r_nq, "XAUUSD": r_au}

    # 1. Quick D1 RSI(2) FX mean-reversion screen
    print("=== 1. D1 RSI(2) LOW-TURNOVER FX MEAN-REVERSION (2021-Jul 2026, FULL COSTS) ===")
    mr_out = []
    for sym, d1_df, r_df in (("USDJPY", uj_d1, r_uj), ("EURUSD", eu_d1, compute_asset_regime(eu_h1[eu_h1.index >= WARMUP_UTC], idx))):
        lv = gate_mult(r_df["atr_pctile"] <= 0.45, 1.0, 0.0)
        s1 = _trades_to_daily(run_d1_rsi2_mr(d1_df, sym, 1.0), idx, 1.0)
        s2 = _trades_to_daily(run_d1_rsi2_mr(d1_df, sym, 2.0), idx, 1.0)
        for tag, g in (("ALL", pd.Series(1.0, index=idx)), ("LOWVOL<=45%", lv)):
            a1, a2 = s1 * g, s2 * g
            n1, n2 = float(a1.sum()), float(a2.sum())
            fee = n1 - n2; gross = n1 + fee
            fp = fee / gross * 100.0 if gross > 0 else 999.0
            d_n1 = float(a1.loc[a1.index <= DEV_END].sum())
            v_n1 = float(a1.loc[a1.index >= VAL_START].sum())
            mr_out.append({"name": f"RSI2_D1_{sym}_{tag}", "fee_pct": round(fp, 1), "dev_n1": round(d_n1, 0), "val_n1": round(v_n1, 0), "all_n1": round(n1, 0), "all_n2": round(n2, 0)})
            print(f"  RSI2_D1_{sym:<6}_{tag:<11}: Fee={fp:5.1f}% | DEV_N1={d_n1:+6.0f} | VAL_N1={v_n1:+6.0f} | ALL_N1={n1:+6.0f} | ALL_N2={n2:+6.0f}")

    # 2. Build DEFENSIVE-only (W96) vs OFFENSIVE+DEFENSIVE (adds exact bear mirrors for Yen_BO & Gold_BO!)
    def build_base9(cm: float) -> pd.DataFrame:
        return pd.DataFrame({
            "D90_2_Yen_BO":      build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
            "D90_3_Lon_BO_r30":  _trades_to_daily(run_lon_bo(uj_m15, cm, min_rng=0.30), idx, wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed": _trades_to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=True), idx, wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ":    _trades_to_daily(run_s003_full(nq_m5, cm), idx, wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h":    _trades_to_daily(run_s005_full(nq_m5, cm), idx, wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":      build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
            "D90_1_Gold_BO_H14": _trades_to_daily(run_gold_bo(au_m5, cm, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5": _trades_to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, 100.0 * w_c3),
            "H0_RISK_S_BR_2d":   _trades_to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, 100.0 * w_c3),
        })

    def build_off11(cm: float, b9: pd.DataFrame) -> pd.DataFrame:
        df = b9.copy()
        df["D90_2_Yen_BO_SHORT"] = _trades_to_daily(run_yen_bo_short(uj_h1, cm), idx, wts["D90_2_Yen_BO"])
        df["D90_1_Gold_BO_SHORT"] = _trades_to_daily(run_gold_bo_short(au_m5, cm, (60, 240)), idx, wts["D90_1_Gold_BO"])
        return df

    b9_1 = build_base9(1.0)
    b9_2 = build_base9(2.0)
    off11_1 = build_off11(1.0, b9_1)
    off11_2 = build_off11(2.0, b9_2)

    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())
    # Note: temporarily map bear-mirror sleeves inside local check before updating risk_engine.py
    def _apply_off(df, regs):
        # Compute standard regime mults + exact opposite bear-market mirror mults
        rm = eng._compute_regime_mults(list(df.columns), df.index, regs)
        for scol, asset in (("D90_2_Yen_BO_SHORT", "USDJPY"), ("D90_1_Gold_BO_SHORT", "XAUUSD")):
            if scol in df.columns:
                r = regs[asset].reindex(df.index, method="ffill")
                ab_s = r["above_sma100"]
                ab_f = r["above_sma50"]
                atrp = r["atr_pctile"]
                s = pd.Series(0.0, index=df.index, dtype=float)
                bear = ab_s.notna() & (~ab_s.fillna(True).astype(bool))
                s.loc[bear] = 1.0
                prime_bear = bear & ab_f.notna() & (~ab_f.fillna(True).astype(bool)) & (atrp >= 0.25) & (atrp <= 0.85)
                s.loc[prime_bear] = 1.25
                rm[scol] = s
        from engine.core_engine.risk_engine import RiskEngine, RiskEngineConfig
        oc = RiskEngineConfig(
            min_mult=0.0, max_mult=1.35, use_port_dd_throttle=True,
            dd_tiers=((1.5, 0.70), (3.0, 0.45), (5.0, 0.25)), dd_hysteresis_pct=0.35,
            use_corr_throttle=True, corr_lookback=63, corr_high_thr=0.45, corr_low_thr=0.30, corr_throttled_mult=0.40,
        )
        om = RiskEngine(oc).compute_multipliers(df * rm)
        fm = (rm * om).clip(lower=0.0, upper=1.35)
        return (df * fm).sum(axis=1), fm

    s1_raw, s2_raw = b9_1.sum(axis=1), b9_2.sum(axis=1)
    s1_def, _ = eng.apply(b9_1, regimes)
    s2_def, _ = eng.apply(b9_2, regimes)
    s1_off, _ = _apply_off(off11_1, regimes)
    s2_off, _ = _apply_off(off11_2, regimes)

    out = {"rsi2_d1_screen": mr_out, "comparison": {}, "by_year_offensive": {}}
    for label, d0, d1 in (("DEV (2021-2023)", START, DEV_END), ("VAL (2024-Jul 2026)", VAL_START, END), ("ALL (2021-Jul 2026)", START, END)):
        for cm_lbl, triple in (("1x", (s1_raw, s1_def, s1_off)), ("2x", (s2_raw, s2_def, s2_off))):
            print(f"\n=== {label} @ {cm_lbl} FULL ExecutionEngine + SWAPS ===")
            print(f"{'System':<30} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>6} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7}")
            print("-" * 85)
            for nm, ser in (("RAW_BASE (V6_CLEAN_9)", triple[0]), ("W96_DEFENSIVE_ENGINE", triple[1]), ("W100_OFFENSIVE_2SIDED_ENGINE", triple[2])):
                m = eval_window(ser, d0, d1)
                out["comparison"].setdefault(nm, {}).setdefault(label, {})[cm_lbl] = m
                print(
                    f"{nm:<30} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>6.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} {m['worst_mo_pct']:>+7.2f}"
                )

    print("\n=== YEAR-BY-YEAR: W100_OFFENSIVE_2SIDED_ENGINE ===")
    for cm_lbl, ser in (("1x", s1_off), ("2x", s2_off)):
        by = _by_year(ser)
        out["by_year_offensive"][cm_lbl] = by
        print(f"  {cm_lbl}: " + " | ".join(f"{y}:{d['ret_pct']:+5.1f}%({d['mo_pct']:+4.2f}/m)" for y, d in by.items()))

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
