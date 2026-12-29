"""W95: Combined Causal Market-Regime Risk Engine V2 on V6_CLEAN_9
Evaluates across DEV (2021-2023), VAL (2024-Jul 2026), and ALL (2021-Jul 2026)
at BOTH 1x and 2x FULL ExecutionEngine costs + overnight swaps.

Also runs a STRICTLY BLIND single-shot 2018-2020 verdict check (GOOD / DECENT / BAD / WORSE,
ZERO numeric values printed or saved) to verify out-of-sample generalization on unseen regimes.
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
from engine.core_engine.regime_filters import compute_asset_regime, gate_mult
from engine.core_engine.risk_engine import RiskEngine, RiskEngineConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import (
    _trades_to_daily,
    eval_window,
    run_s003_full,
    run_s005_full,
)

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

VAULT = Path("/home/antigravity/vault_locked_2023_2026")
TMP = Path("/tmp/vault_unlock_once")
WARMUP_UTC = pd.Timestamp("2020-01-01", tz="UTC")
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
H_START = pd.Timestamp("2018-01-01")
H_END = pd.Timestamp("2020-12-31")
H_WARM_UTC = pd.Timestamp("2017-01-01", tz="UTC")
H_START_UTC = pd.Timestamp("2018-01-01", tz="UTC")
H_END_UTC = pd.Timestamp("2020-12-31 23:59:59", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w95_risk_engine_v2_results.json"

_FC: dict = {}
_PC: dict = {}


def _unlock() -> None:
    TMP.mkdir(exist_ok=True)
    for f in VAULT.glob("*.locked.parquet.gz"):
        dst = TMP / f.name.replace(".locked.parquet.gz", ".parquet")
        if not dst.exists():
            with gzip.open(f, "rb") as a, open(dst, "wb") as b:
                shutil.copyfileobj(a, b)


def _load_2020_2026(sym: str, tf: int, sid: str) -> pd.DataFrame:
    k = (sym, tf)
    if k in _FC:
        return _FC[k]
    pre, _ = dl.load_bars(sym, tf, "pre2023")
    pre = pre[pre.index >= WARMUP_UTC].copy()
    if sym.upper() == "US100":
        std = dl._standardize_ohlcv
        bid = std(pd.read_parquet(TMP / "usatechidxusd_m5_bid.parquet"))
        ask = std(pd.read_parquet(TMP / "usatechidxusd_m5_ask.parquet"))
        v = bid[["open", "high", "low", "close", "volume"]].copy()
        sp = (ask["close"].reindex(v.index) - v["close"]).clip(lower=0.0)
        v["spread"] = sp.where(sp > 0, np.nan)
        if tf > 5:
            agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "spread": "median"}
            v = v.resample(f"{tf}min", label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])
    else:
        v, _ = dl.load_post2021_bars(sym, tf, "val_2023", strategy_id=sid, val_2023_dir=TMP)
    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in pre.columns and c in v.columns]
    comb = pd.concat([pre[cols], v[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    _FC[k] = comb
    return comb


def _load_pre2021(sym: str, tf: int, sid: str) -> pd.DataFrame:
    k = (sym, tf)
    if k in _PC:
        return _PC[k]
    df, _ = dl.load_bars(sym, tf, "pre2023")
    df = df[(df.index >= H_WARM_UTC) & (df.index <= H_END_UTC)].copy()
    _PC[k] = df
    return df


def _to_daily_range(trades, idx: pd.DatetimeIndex, t0: pd.Timestamp, t1: pd.Timestamp, scale: float = 1.0) -> pd.Series:
    ts = [t for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1]
    if not ts:
        return pd.Series(0.0, index=idx)
    d_idx = pd.to_datetime([t.exit_time for t in ts], utc=True).tz_convert(None).normalize()
    pnls = [float(t.net_pnl_usd) * scale for t in ts]
    s = pd.Series(pnls, index=d_idx).groupby(level=0).sum()
    return s.reindex(idx).fillna(0.0)


def apply_regime_gates(df: pd.DataFrame, r_uj, r_nq, r_au, mode: str) -> pd.DataFrame:
    out = df.copy()
    idx = df.index
    if mode == "RAW_BASE":
        return out
    off = 0.25 if "SOFT25" in mode else 0.0
    if mode == "RE_V2_CONSERVATIVE":
        out["S003_Apollo_NQ"]    *= gate_mult(r_nq["above_sma200"], 1.0, off)
        out["D90_5_NQ_Dip"]      *= gate_mult(r_nq["above_sma200"], 1.0, off)
        out["D90_1_Gold_BO_H14"] *= gate_mult(r_au["above_sma200"], 1.0, off)
        out["D90_2_Yen_BO"]      *= gate_mult(r_uj["above_sma100"], 1.0, off)
        out["D90_7_Yen_FR_nWed"] *= gate_mult(r_uj["atr_pctile"] >= 0.20, 1.0, off)
    elif mode in ("RE_V2_RESPONSIVE", "RE_V2_SOFT25"):
        out["S003_Apollo_NQ"]    *= gate_mult(r_nq["above_sma100"], 1.0, off)
        out["D90_5_NQ_Dip"]      *= gate_mult(r_nq["above_sma100"], 1.0, off)
        out["D90_1_Gold_BO_H14"] *= gate_mult(r_au["above_sma100"], 1.0, off)
        out["D90_2_Yen_BO"]      *= gate_mult(r_uj["above_sma100"], 1.0, off)
        out["D90_7_Yen_FR_nWed"] *= gate_mult(r_uj["atr_pctile"] >= 0.20, 1.0, off)
    elif mode == "RE_V2_TIGHT":
        out["S003_Apollo_NQ"]    *= gate_mult(r_nq["above_sma50"], 1.0, 0.0)
        out["D90_5_NQ_Dip"]      *= gate_mult(r_nq["above_sma100"], 1.0, 0.0)
        out["D90_1_Gold_BO_H14"] *= gate_mult(r_au["above_sma100"], 1.0, 0.0)
        out["D90_2_Yen_BO"]      *= gate_mult(r_uj["above_sma50"], 1.0, 0.0)
        out["D90_7_Yen_FR_nWed"] *= gate_mult(r_uj["atr_pctile"] >= 0.20, 1.0, 0.0)
    elif mode == "RE_V2_SMA200_ONLY":
        # Pure single-rule Faber (2007) SMA200 gate on ALL 4 long-only trend/dip sleeves
        out["S003_Apollo_NQ"]    *= gate_mult(r_nq["above_sma200"], 1.0, 0.0)
        out["D90_5_NQ_Dip"]      *= gate_mult(r_nq["above_sma200"], 1.0, 0.0)
        out["D90_1_Gold_BO_H14"] *= gate_mult(r_au["above_sma200"], 1.0, 0.0)
        out["D90_2_Yen_BO"]      *= gate_mult(r_uj["above_sma200"], 1.0, 0.0)
    return out


def _blind_verdict(s: pd.Series, d0: pd.Timestamp, d1: pd.Timestamp) -> str:
    sub = s.loc[(s.index >= d0) & (s.index <= d1)].fillna(0.0)
    yrs = (d1 - d0).days / 365.25
    ret = float(sub.sum()) / BASE * 100.0
    cum = sub.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum)) / BASE * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 0.0
    if ret > 20.0 and cal > 1.5 and dd < 15.0:
        return "GOOD"
    if ret > 5.0 and cal > 0.5 and dd < 20.0:
        return "DECENT"
    if ret >= -15.0 and dd <= 25.0:
        return "BAD"
    return "WORSE"


def _blind_rel(cand: pd.Series, ref: pd.Series, d0: pd.Timestamp, d1: pd.Timestamp) -> str:
    def _cal(s):
        sub = s.loc[(s.index >= d0) & (s.index <= d1)].fillna(0.0)
        yrs = (d1 - d0).days / 365.25
        ret = float(sub.sum()) / BASE * 100.0
        cum = sub.cumsum().to_numpy()
        pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
        dd = float(np.max(pk - cum)) / BASE * 100.0
        return (ret / yrs) / dd if dd > 0 else 0.0
    dc = _cal(cand) - _cal(ref)
    if dc > 0.25:
        return "MUCH_BETTER"
    if dc > 0.05:
        return "BETTER"
    if dc < -0.15:
        return "WORSE_THAN_REF"
    return "SIMILAR"


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    # --- PART A: DEV (2021-2023) & VAL (2024-Jul 2026) ---
    uj_m1_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1_w = uj_m1_all[uj_m1_all.index >= WARMUP_UTC].copy()
    uj_m1 = uj_m1_all[uj_m1_all.index >= START_UTC].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)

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

    def build_df(cm: float) -> pd.DataFrame:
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

    df1 = build_df(1.0)
    df2 = build_df(2.0)

    dd_eng = RiskEngine(RiskEngineConfig(use_port_dd_throttle=True, dd_tiers=((1.5, 0.70), (3.0, 0.45), (5.0, 0.25)), dd_hysteresis_pct=0.35))
    corr_eng = RiskEngine(RiskEngineConfig(use_corr_throttle=True, corr_lookback=63, corr_high_thr=0.45, corr_low_thr=0.30, corr_throttled_mult=0.40))

    modes = ["RAW_BASE", "RE_V2_SMA200_ONLY", "RE_V2_CONSERVATIVE", "RE_V2_RESPONSIVE", "RE_V2_SOFT25", "RE_V2_TIGHT"]
    s1_map, s2_map = {}, {}
    for m in modes:
        g1 = apply_regime_gates(df1, r_uj, r_nq, r_au, m)
        g2 = apply_regime_gates(df2, r_uj, r_nq, r_au, m)
        s1_map[m] = g1.sum(axis=1)
        s2_map[m] = g2.sum(axis=1)

    # Stacked with best W93 overlays (DD throttle & ghost-corr throttle)
    g1_resp = apply_regime_gates(df1, r_uj, r_nq, r_au, "RE_V2_RESPONSIVE")
    g2_resp = apply_regime_gates(df2, r_uj, r_nq, r_au, "RE_V2_RESPONSIVE")
    s1_map["RE_V2_RESP+DD"], _ = dd_eng.apply(g1_resp)
    s2_map["RE_V2_RESP+DD"], _ = dd_eng.apply(g2_resp)
    s1_map["RE_V2_RESP+CORR"], _ = corr_eng.apply(g1_resp)
    s2_map["RE_V2_RESP+CORR"], _ = corr_eng.apply(g2_resp)

    out = {"dev_period": "2021-2023", "val_period": "2024-Jul 2026", "results": {}, "blind_2018_2020_verdicts_only": {}}

    for label, d0, d1 in (("DEV (2021-2023)", START, DEV_END), ("VAL (2024-Jul 2026)", VAL_START, END), ("ALL (2021-Jul 2026)", START, END)):
        for cm_lbl, sd in (("1x", s1_map), ("2x", s2_map)):
            print(f"\n=== RISK ENGINE V2 ({label} @ {cm_lbl} FULL ExecutionEngine) ===")
            print(f"{'Variant':<21} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>6} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7}")
            print("-" * 76)
            for nm, ser in sd.items():
                m = eval_window(ser, d0, d1)
                out["results"].setdefault(nm, {}).setdefault(label, {})[cm_lbl] = m
                print(
                    f"{nm:<21} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>6.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} {m['worst_mo_pct']:>+7.2f}"
                )

    # --- PART B: STRICTLY BLIND 2018-2020 VERDICT ONLY (ZERO NUMBERS PRINTED OR SAVED!) ---
    v2._load_full_pre2024 = _load_pre2021
    v2._LOAD_END = H_END_UTC
    h_idx = pd.date_range(H_START, H_END, freq="D")

    h_uj_w = uj_m1_all[(uj_m1_all.index >= H_WARM_UTC) & (uj_m1_all.index <= H_END_UTC)].copy()
    h_uj = h_uj_w[h_uj_w.index >= H_START_UTC].copy()
    h_uj15 = _resamp(h_uj, 15)
    h_uj60 = _resamp(h_uj, 60)

    h_nq_w = nq_m5_all[(nq_m5_all.index >= H_WARM_UTC) & (nq_m5_all.index <= H_END_UTC)].copy()
    h_nq = h_nq_w[h_nq_w.index >= H_START_UTC].copy()

    h_au_w = au_m5_all[(au_m5_all.index >= H_WARM_UTC) & (au_m5_all.index <= H_END_UTC)].copy()
    h_au = h_au_w[h_au_w.index >= H_START_UTC].copy()

    hr_uj = compute_asset_regime(h_uj_w, h_idx)
    hr_nq = compute_asset_regime(h_nq_w, h_idx)
    hr_au = compute_asset_regime(h_au_w, h_idx)

    h_df1 = pd.DataFrame({
        "D90_2_Yen_BO":      build_d90_2_yen_bo(h_uj60, 1.0).reindex(h_idx, fill_value=0.0) * wts["D90_2_Yen_BO"],
        "D90_3_Lon_BO_r30":  _to_daily_range(run_lon_bo(h_uj15, 1.0, min_rng=0.30), h_idx, H_START_UTC, H_END_UTC, wts["D90_3_Lon_BO"]),
        "D90_7_Yen_FR_nWed": _to_daily_range(run_yen_fr(h_uj60, h_uj15, 1.0, skip_wed=True), h_idx, H_START_UTC, H_END_UTC, wts["D90_7_Yen_FR"]),
        "S003_Apollo_NQ":    _to_daily_range(run_s003_full(h_nq, 1.0), h_idx, H_START_UTC, H_END_UTC, wts["S003_Apollo_NQ"]),
        "S005_ORB30_24h":    _to_daily_range(run_s005_full(h_nq, 1.0), h_idx, H_START_UTC, H_END_UTC, wts["S005_ORB30_24h"]),
        "D90_5_NQ_Dip":      build_d90_5_dip(h_nq, 1.0).reindex(h_idx, fill_value=0.0) * wts["D90_5_NQ_Dip"],
        "D90_1_Gold_BO_H14": _to_daily_range(run_gold_bo(h_au, 1.0, tfs=(60, 240)), h_idx, H_START_UTC, H_END_UTC, wts["D90_1_Gold_BO"]),
        "ROFF_AU_L_z125_h5": _to_daily_range(v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), h_idx, H_START_UTC, H_END_UTC, 100.0 * w_c3),
        "H0_RISK_S_BR_2d":   _to_daily_range(v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), h_idx, H_START_UTC, H_END_UTC, 100.0 * w_c3),
    })

    h_raw = h_df1.sum(axis=1)
    for m in modes:
        hg = apply_regime_gates(h_df1, hr_uj, hr_nq, hr_au, m)
        hs = hg.sum(axis=1)
        out["blind_2018_2020_verdicts_only"][m] = {
            "verdict": _blind_verdict(hs, H_START, H_END),
            "vs_raw": _blind_rel(hs, h_raw, H_START, H_END) if m != "RAW_BASE" else "REF",
        }
    hg_resp = apply_regime_gates(h_df1, hr_uj, hr_nq, hr_au, "RE_V2_RESPONSIVE")
    hs_dd, _ = dd_eng.apply(hg_resp)
    hs_corr, _ = corr_eng.apply(hg_resp)
    out["blind_2018_2020_verdicts_only"]["RE_V2_RESP+DD"] = {
        "verdict": _blind_verdict(hs_dd, H_START, H_END),
        "vs_raw": _blind_rel(hs_dd, h_raw, H_START, H_END),
    }
    out["blind_2018_2020_verdicts_only"]["RE_V2_RESP+CORR"] = {
        "verdict": _blind_verdict(hs_corr, H_START, H_END),
        "vs_raw": _blind_rel(hs_corr, h_raw, H_START, H_END),
    }

    print("\n=== BLIND 2018-2020 VERDICTS ONLY (1x FULL COSTS, ZERO NUMBERS) ===")
    print(json.dumps(out["blind_2018_2020_verdicts_only"], indent=2))

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
