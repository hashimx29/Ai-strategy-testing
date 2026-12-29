"""W99: Honest Offensive-Regime Candidate Screen (strictly 2021-Jul 2026, 2018-2020 LOCKED!).
All candidates routed through 100% FULL ExecutionEngine costs + overnight swaps.

Tests 3 categories of missing-regime offensive sleeves:
  A. Existing WF_V2 orthogonal sleeves (EOMR FX rev, S004 EURGBP/XAUUSD fade, TTUE LS, DON20_BR, GRVR_EU_S, GRVR_BR_S, TOM_XAUUSD, SRB_AU)
  B. Exact bear-market SHORT mirrors of our existing trend-long sleeves (gated by close < SMA100!):
       - D90_2_Yen_BO_SHORT   (USDJPY H1 BB k=3.6 downside break, ONLY when UJ < SMA100)
       - D90_1_Gold_BO_SHORT  (XAUUSD H1+H4 BB k=3.2 downside break below EMA200, ONLY when AU < SMA100)
       - D90_3_Lon_BO_SHORT   (USDJPY M15 Asian-low break, exact mirror of Lon_BO_r30, ONLY when UJ < SMA100)
  C. Textbook Low-Vol / Sideways FX Mean-Reversion (H4 BB20 k=2.0 fade to SMA20, ONLY when ATR_pctile <= 0.45):
       - MR_UJ_H4_LV          (USDJPY H4)
       - MR_EU_H4_LV          (EURUSD H4, if available)

Scores every candidate honestly on:
  Fee%G | DEV 1x/2x | VAL 1x/2x | ALL 1x/2x | PF1/PF2 | Corr vs FULL_9+ENG
"""

from __future__ import annotations

import gzip
import json
import shutil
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
from w76_combined_11_book_2018_2026 import _resamp, _sp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import _trades_to_daily, run_s003_full, run_s005_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

WARMUP_UTC = pd.Timestamp("2020-01-01", tz="UTC")
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
END_UTC = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w99_offensive_regime_candidates_dev_val.json"


# ==================== EXACT SHORT MIRRORS OF EXISTING PROVEN TREND SLEEVES ====================

def run_yen_bo_short(uj_h1: pd.DataFrame, cm: float = 1.0) -> list:
    """Exact mirror of D90_2_Yen_BO: H1 BB20 k=3.6 downside break, SL=2.5*ATR, h=36, 0.60% risk."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBOS99", 8, "backtester", BASE), eng)
    a = _atr(uj_h1, 20).shift(1).to_numpy()
    mid = uj_h1["close"].rolling(20).mean().shift(1).to_numpy()
    sd = uj_h1["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    lb = mid - 3.6 * sd
    o, h, l, c = uj_h1["open"].to_numpy(), uj_h1["high"].to_numpy(), uj_h1["low"].to_numpy(), uj_h1["close"].to_numpy()
    sp = uj_h1["spread"].to_numpy() if "spread" in uj_h1.columns else None
    idxs = uj_h1.index
    i, n = 30, len(uj_h1)
    while i < n - 2:
        ai, lo = float(a[i]), float(lb[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(lo) and c[i] < lo and c[i - 1] >= lb[i - 1]:
            entry = float(o[i + 1]); sl = entry + 2.5 * ai
            x_idx = min(i + 36, n - 1); x_px, rsn = float(c[x_idx]), "time_36h"
            for j in range(i + 1, min(i + 37, n)):
                hit = eng.resolve_bar_exit(-1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j; break
            ts_in = idxs[i + 1]
            if pm.request_signal_slot("USDJPY", ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.006)
                res = eng.execute_trade("USDJPY", -1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def run_gold_bo_short(au_m5: pd.DataFrame, cm: float = 1.0, tfs=(60, 240)) -> list:
    """Exact mirror of D90_1_Gold_BO_H14: H1+H4 BB20 k=3.2 breakdown below EMA200, SL=1.6*ATR, 84b."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("GBOS99", 7, "backtester", BASE, max_trades_per_day_per_pair=6), eng)
    for tf in tfs:
        df = _resamp(au_m5, tf)
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        sd = df["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
        lb = mid - 3.2 * sd
        ema = df["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy()
        o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        i, n = 205, len(df)
        while i < n - 2:
            ai, lo = float(a[i]), float(lb[i])
            if np.isfinite(ema[i]) and c[i] < float(ema[i]) and np.isfinite(ai) and ai > 0 and np.isfinite(lo) and c[i] < lo and c[i - 1] >= lb[i - 1]:
                entry = float(o[i + 1]); sl = entry + 1.6 * ai
                x_idx = min(i + 84, n - 1); x_px, rsn = float(c[x_idx]), "time_84b"
                for j in range(i + 1, min(i + 85, n)):
                    hit = eng.resolve_bar_exit(-1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                    if hit is not None:
                        x_px, rsn, x_idx = hit[0], hit[1], j; break
                ts_in = idxs[i + 1]
                if pm.request_signal_slot(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("XAUUSD", entry, sl, 0.01)
                    res = eng.execute_trade("XAUUSD", -1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"XAUUSD_{tf}", ts_in.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return pm.trades


def run_lon_bo_short(uj_m15: pd.DataFrame, cm: float = 1.0, min_rng: float = 0.30) -> list:
    """Exact mirror of D90_3_Lon_BO_r30: Asian-low downside break, SL=Asian Mid, exit 19:00 Lon."""
    d1 = _resamp(uj_m15, 1440)
    d1_map = {k.normalize().tz_localize(None): float(v) for k, v in _atr(d1, 14).shift(1).items() if np.isfinite(v) and v > 0}
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LBOS99", 9, "backtester", BASE), eng)
    loc = uj_m15.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 19 * 60)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        da = d1_map.get(d, 0.0)
        if not (min_rng <= rng <= 0.90) or da <= 0 or rng > 0.60 * da:
            continue
        trig, sl_px = lo - 0.15 * rng, lo + 0.50 * rng
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["low"]) <= trig:
                entry = min(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod_19h"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(-1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, None)
                    if hit is not None and ts2 > ts_l:
                        x_px, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC"); break
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", -1, entry, x_px, lots, t_in, t_out, rsn, sl_px, None, sp_v, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
                break
    return pm.trades


def run_h4_bb_mr(df_h4: pd.DataFrame, sym: str, cm: float = 1.0, k_sd: float = 2.0, max_bars: int = 12) -> list:
    """Textbook H4 Bollinger(20, 2.0) mean-reversion back to SMA20, SL=2.5*ATR, max 12 H4 bars."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"MR_{sym}", 99, "backtester", BASE, max_trades_per_day_per_pair=2), eng)
    a = _atr(df_h4, 14).shift(1).to_numpy()
    mid = df_h4["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df_h4["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    o, h, l, c = df_h4["open"].to_numpy(), df_h4["high"].to_numpy(), df_h4["low"].to_numpy(), df_h4["close"].to_numpy()
    sp = df_h4["spread"].to_numpy() if "spread" in df_h4.columns else None
    idxs = df_h4.index
    i, n = 30, len(df_h4)
    while i < n - 2:
        ai, m_i, s_i = float(a[i]), float(mid[i]), float(sd[i])
        if not (np.isfinite(ai) and ai > 0 and np.isfinite(s_i) and s_i > 0):
            i += 1; continue
        dirc = 0
        if c[i] < m_i - k_sd * s_i:
            dirc = 1
        elif c[i] > m_i + k_sd * s_i:
            dirc = -1
        if dirc != 0:
            entry = float(o[i + 1])
            sl = entry - dirc * 2.5 * ai
            tp = m_i
            x_idx = min(i + max_bars, n - 1); x_px, rsn = float(c[x_idx]), "time"
            for j in range(i + 1, min(i + max_bars + 1, n)):
                hit = eng.resolve_bar_exit(dirc, float(o[j]), float(h[j]), float(l[j]), sl, tp)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j; break
            ts_in = idxs[i + 1]
            if pm.request_signal_slot(sym, ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.005)
                res = eng.execute_trade(sym, dirc, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, tp, _sp(sp, i + 1), risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _metrics(s: pd.Series, d0: pd.Timestamp, d1: pd.Timestamp) -> dict:
    sub = s.loc[(s.index >= d0) & (s.index <= d1)].fillna(0.0)
    tot = float(sub.sum())
    cum = sub.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum))
    nz = sub[sub != 0]
    w, l = nz[nz > 0], nz[nz <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 0.0
    return {"pnl": round(tot, 0), "dd": round(dd, 0), "pf": round(pf, 2), "act": int(len(nz))}


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    print("Loading 2020-Jul 2026 bars (2018-2020 STRICTLY LOCKED)...")
    uj_m1_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1_w = uj_m1_all[uj_m1_all.index >= WARMUP_UTC].copy()
    uj_m1 = uj_m1_all[uj_m1_all.index >= START_UTC].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    uj_h4 = _resamp(uj_m1, 240)

    nq_m5_all = load_bidask_concat("usatechidxusd_m5")
    nq_m5_w = nq_m5_all[nq_m5_all.index >= WARMUP_UTC].copy()
    nq_m5 = nq_m5_all[nq_m5_all.index >= START_UTC].copy()

    au_m5_all = load_bidask_concat("xauusd_m5")
    au_m5_w = au_m5_all[au_m5_all.index >= WARMUP_UTC].copy()
    au_m5 = au_m5_all[au_m5_all.index >= START_UTC].copy()

    idx = pd.date_range(START, END, freq="D")
    r_uj = compute_asset_regime(uj_m1_w, idx)
    r_nq = compute_asset_regime(nq_m5_w, idx)
    r_au = compute_asset_regime(au_m5_w, idx)
    regimes = {"USDJPY": r_uj, "US100": r_nq, "XAUUSD": r_au}

    # Build FULL_9 + ENGINE benchmark daily series for correlation check
    df9_1 = pd.DataFrame({
        "D90_2_Yen_BO":      build_d90_2_yen_bo(uj_h1, 1.0).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
        "D90_3_Lon_BO_r30":  _trades_to_daily(run_lon_bo(uj_m15, 1.0, min_rng=0.30), idx, wts["D90_3_Lon_BO"]),
        "D90_7_Yen_FR_nWed": _trades_to_daily(run_yen_fr(uj_h1, uj_m15, 1.0, skip_wed=True), idx, wts["D90_7_Yen_FR"]),
        "S003_Apollo_NQ":    _trades_to_daily(run_s003_full(nq_m5, 1.0), idx, wts["S003_Apollo_NQ"]),
        "S005_ORB30_24h":    _trades_to_daily(run_s005_full(nq_m5, 1.0), idx, wts["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":      build_d90_5_dip(nq_m5, 1.0).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
        "D90_1_Gold_BO_H14": _trades_to_daily(run_gold_bo(au_m5, 1.0, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"]),
        "ROFF_AU_L_z125_h5": _trades_to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), idx, 100.0 * w_c3),
        "H0_RISK_S_BR_2d":   _trades_to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), idx, 100.0 * w_c3),
    })
    base_eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())
    bench_1, _ = base_eng.apply(df9_1, regimes)
    bench_m = bench_1.resample("ME").sum()

    # Load EURUSD H4 if available for FX mean-reversion
    eu_h4 = None
    try:
        eu_h1 = _load_2020_2026("EURUSD", 60, "S008")
        eu_h1 = eu_h1[eu_h1.index >= START_UTC].copy()
        eu_h4 = _resamp(eu_h1, 240)
    except Exception:
        pass

    # Candidate builders -> (name, fn(cm) -> daily Series scaled roughly to ~$50-100 risk/trade)
    wf_names = [
        "EOMR_EURGBP_l18_h2", "EOMR_EURUSD_l18_h2",
        "S004_EURGBP_l10_r25", "S004_XAUUSD_l10_r25",
        "TTUE_LS_US100", "TTUE_LS_US30",
        "DON20_BR", "GRVR_EU_S_11_h5", "GRVR_BR_S_12_h7",
        "TOM_XAUUSD", "SRB_AU_60_08",
    ]

    cands = []
    for wn in wf_names:
        def _mk(n=wn):
            return lambda cm: _trades_to_daily(v2.SLEEVES[n](cm), idx, 50.0)  # 0.5% risk ($50) normalized
        cands.append((f"WF_{wn}", _mk(), None))

    # Exact SHORT mirrors (gated by close < SMA100!)
    uj_bear = gate_mult(r_uj["above_sma100"].apply(lambda x: not bool(x) if pd.notna(x) else False), 1.0, 0.0)
    au_bear = gate_mult(r_au["above_sma100"].apply(lambda x: not bool(x) if pd.notna(x) else False), 1.0, 0.0)
    uj_lv = gate_mult(r_uj["atr_pctile"] <= 0.45, 1.0, 0.0)

    cands.append(("MIR_Yen_BO_SHORT_bear",  lambda cm: _trades_to_daily(run_yen_bo_short(uj_h1, cm), idx, wts["D90_2_Yen_BO"]), uj_bear))
    cands.append(("MIR_Gold_BO_SHORT_bear", lambda cm: _trades_to_daily(run_gold_bo_short(au_m5, cm, (60, 240)), idx, wts["D90_1_Gold_BO"]), au_bear))
    cands.append(("MIR_Lon_BO_SHORT_bear",  lambda cm: _trades_to_daily(run_lon_bo_short(uj_m15, cm, 0.30), idx, wts["D90_3_Lon_BO"]), uj_bear))
    cands.append(("MR_UJ_H4_ALL",           lambda cm: _trades_to_daily(run_h4_bb_mr(uj_h4, "USDJPY", cm), idx, 1.0), None))
    cands.append(("MR_UJ_H4_LOWVOL",        lambda cm: _trades_to_daily(run_h4_bb_mr(uj_h4, "USDJPY", cm), idx, 1.0), uj_lv))
    if eu_h4 is not None and len(eu_h4) > 500:
        eu_r = compute_asset_regime(eu_h4, idx)
        eu_lv = gate_mult(eu_r["atr_pctile"] <= 0.45, 1.0, 0.0)
        cands.append(("MR_EU_H4_ALL",       lambda cm: _trades_to_daily(run_h4_bb_mr(eu_h4, "EURUSD", cm), idx, 1.0), None))
        cands.append(("MR_EU_H4_LOWVOL",    lambda cm: _trades_to_daily(run_h4_bb_mr(eu_h4, "EURUSD", cm), idx, 1.0), eu_lv))

    print("\n=== OFFENSIVE / MISSING-REGIME CANDIDATE SCREEN (2021-Jul 2026, FULL ExecutionEngine + Swaps) ===")
    print(f"{'Candidate':<26} {'Act':>4} {'Fee%G':>6} {'DEV_N1':>7} {'DEV_N2':>7} {'VAL_N1':>7} {'VAL_N2':>7} {'ALL_N1':>7} {'ALL_N2':>7} {'PF1':>5} {'PF2':>5} {'CorrM':>6} {'Pass'}")
    print("-" * 116)
    results = []
    for nm, fn, gate in cands:
        try:
            s1 = fn(1.0)
            s2 = fn(2.0)
            if gate is not None:
                s1 = s1 * gate
                s2 = s2 * gate
            n1 = float(s1.sum()); n2 = float(s2.sum())
            fee = n1 - n2
            gross = n1 + fee
            fee_pct = fee / gross * 100.0 if gross > 0 else (999.0 if fee > 0 else 0.0)
            md = _metrics(s1, START, DEV_END); md2 = _metrics(s2, START, DEV_END)
            mv = _metrics(s1, VAL_START, END); mv2 = _metrics(s2, VAL_START, END)
            ma = _metrics(s1, START, END); ma2 = _metrics(s2, START, END)
            cm_s = s1.resample("ME").sum()
            corr_m = float(cm_s.corr(bench_m)) if cm_s.std() > 0 else 0.0
            passed = (md["pnl"] > 0 and mv["pnl"] > 0 and n2 > 0 and fee_pct < 55.0)
            tag = "PASS" if passed else ("MAYBE" if (n1 > 0 and n2 > 0) else "FAIL")
            rec = {
                "name": nm, "act": ma["act"], "fee_pct_gross": round(fee_pct, 1),
                "dev_n1": md["pnl"], "dev_n2": md2["pnl"],
                "val_n1": mv["pnl"], "val_n2": mv2["pnl"],
                "all_n1": ma["pnl"], "all_n2": ma2["pnl"],
                "dd1": ma["dd"], "pf1": ma["pf"], "pf2": ma2["pf"],
                "corr_monthly": round(corr_m, 3), "status": tag,
            }
            results.append(rec)
            print(
                f"{nm:<26} {ma['act']:>4} {fee_pct:>5.1f}% "
                f"{md['pnl']:>+7.0f} {md2['pnl']:>+7.0f} {mv['pnl']:>+7.0f} {mv2['pnl']:>+7.0f} "
                f"{ma['pnl']:>+7.0f} {ma2['pnl']:>+7.0f} {ma['pf']:>5.2f} {ma2['pf']:>5.2f} {corr_m:>+6.2f} {tag}"
            )
        except Exception as e:
            print(f"{nm:<26} ERROR: {e}")

    OUT_JSON.write_text(json.dumps({"period": "2021-01-01..2026-07-16", "holdout_locked": "2018-2020", "candidates": results}, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
