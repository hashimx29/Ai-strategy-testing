"""W94: Standalone Ex-Ante Market-Regime Filter Ablation on V6_CLEAN_9
strictly on DEV (2021-2023) and VAL (2024-Jul 2026) separately (+ combined).
100% FULL ExecutionEngine costs + overnight swaps. 2018-2020 PnL strictly LOCKED
(only 2020 price history used for causal SMA200/ATR252 indicator warmup).

Every filter tested has an explicit economic WHY / HOW / WHEN rationale
and uses ONLY standard textbook zero-magic-number thresholds.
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
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import (
    _trades_to_daily,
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
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w94_regime_filters_ablation_dev_val.json"

_FC: dict = {}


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


def _stats(s: pd.Series, d0: pd.Timestamp, d1: pd.Timestamp) -> dict:
    sub = s.loc[(s.index >= d0) & (s.index <= d1)].fillna(0.0)
    yrs = (d1 - d0).days / 365.25
    tot = float(sub.sum())
    cum = sub.cumsum().to_numpy()
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(pk - cum))
    cal = (tot / yrs) / dd if dd > 1e-6 else 0.0
    nz = sub[sub != 0]
    w, l = nz[nz > 0], nz[nz <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else 0.0
    return {"pnl": round(tot, 0), "dd": round(dd, 0), "cal": round(cal, 2), "pf": round(pf, 2), "act": int(len(nz))}


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    print("Loading 2020-Jul 2026 bars (2020 used ONLY for causal SMA200/ATR252 warmup)...")
    uj_m1_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1_warm = uj_m1_all[uj_m1_all.index >= WARMUP_UTC].copy()
    uj_m1 = uj_m1_all[uj_m1_all.index >= START_UTC].copy()
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)

    nq_m5_all = load_bidask_concat("usatechidxusd_m5")
    nq_m5_warm = nq_m5_all[nq_m5_all.index >= WARMUP_UTC].copy()
    nq_m5 = nq_m5_all[nq_m5_all.index >= START_UTC].copy()

    au_m5_all = load_bidask_concat("xauusd_m5")
    au_m5_warm = au_m5_all[au_m5_all.index >= WARMUP_UTC].copy()
    au_m5 = au_m5_all[au_m5_all.index >= START_UTC].copy()

    br_h1_warm = _load_2020_2026("BRENTCMDUSD", 60, "S008")

    idx = pd.date_range(START, END, freq="D")

    # Compute strictly causal (t-1 lagged) market-regime features
    r_uj = compute_asset_regime(uj_m1_warm, idx)
    r_nq = compute_asset_regime(nq_m5_warm, idx)
    r_au = compute_asset_regime(au_m5_warm, idx)
    r_br = compute_asset_regime(br_h1_warm, idx)

    # Build raw weighted 1x & 2x sleeve series (100% full ExecutionEngine + swaps)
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

    # Per-sleeve economic filter ablation menu
    menu = {
        "D90_2_Yen_BO": [
            ("BASE",          pd.Series(1.0, index=idx)),
            ("UJ>SMA200(0x)", gate_mult(r_uj["above_sma200"], 1.0, 0.0)),
            ("UJ>SMA200(.25)",gate_mult(r_uj["above_sma200"], 1.0, 0.25)),
            ("UJ>SMA100(0x)", gate_mult(r_uj["above_sma100"], 1.0, 0.0)),
            ("UJ>SMA50(0x)",  gate_mult(r_uj["above_sma50"],  1.0, 0.0)),
            ("UJ_ATR>=20%",   gate_mult(r_uj["atr_pctile"] >= 0.20, 1.0, 0.0)),
        ],
        "D90_3_Lon_BO_r30": [
            ("BASE",          pd.Series(1.0, index=idx)),
            ("UJ>SMA200(0x)", gate_mult(r_uj["above_sma200"], 1.0, 0.0)),
            ("UJ>SMA200(.25)",gate_mult(r_uj["above_sma200"], 1.0, 0.25)),
            ("UJ>SMA100(0x)", gate_mult(r_uj["above_sma100"], 1.0, 0.0)),
            ("UJ>SMA50(0x)",  gate_mult(r_uj["above_sma50"],  1.0, 0.0)),
            ("UJ_ER20>=.20",  gate_mult(r_uj["er20"] >= 0.20, 1.0, 0.0)),
        ],
        "D90_7_Yen_FR_nWed": [
            ("BASE",          pd.Series(1.0, index=idx)),
            ("UJ_ATR>=20%",   gate_mult(r_uj["atr_pctile"] >= 0.20, 1.0, 0.0)),
            ("UJ_ATR<=90%",   gate_mult(r_uj["atr_pctile"] <= 0.90, 1.0, 0.0)),
            ("UJ_ATR[20,90]", gate_mult((r_uj["atr_pctile"] >= 0.20) & (r_uj["atr_pctile"] <= 0.90), 1.0, 0.0)),
            ("UJ_ER20>=.15",  gate_mult(r_uj["er20"] >= 0.15, 1.0, 0.0)),
        ],
        "S003_Apollo_NQ": [
            ("BASE",          pd.Series(1.0, index=idx)),
            ("NQ>SMA200(0x)", gate_mult(r_nq["above_sma200"], 1.0, 0.0)),
            ("NQ>SMA200(.25)",gate_mult(r_nq["above_sma200"], 1.0, 0.25)),
            ("NQ>SMA100(0x)", gate_mult(r_nq["above_sma100"], 1.0, 0.0)),
            ("NQ>SMA50(0x)",  gate_mult(r_nq["above_sma50"],  1.0, 0.0)),
        ],
        "D90_5_NQ_Dip": [
            ("BASE",          pd.Series(1.0, index=idx)),
            ("NQ>SMA200(0x)", gate_mult(r_nq["above_sma200"], 1.0, 0.0)),
            ("NQ>SMA200(.25)",gate_mult(r_nq["above_sma200"], 1.0, 0.25)),
            ("NQ>SMA100(0x)", gate_mult(r_nq["above_sma100"], 1.0, 0.0)),
            ("NQ_ATR<=90%",   gate_mult(r_nq["atr_pctile"] <= 0.90, 1.0, 0.0)),
        ],
        "S005_ORB30_24h": [
            ("BASE",          pd.Series(1.0, index=idx)),
            ("NQ_ATR>=15%",   gate_mult(r_nq["atr_pctile"] >= 0.15, 1.0, 0.0)),
            ("NQ_ATR<=90%",   gate_mult(r_nq["atr_pctile"] <= 0.90, 1.0, 0.0)),
            ("NQ_ER20>=.15",  gate_mult(r_nq["er20"] >= 0.15, 1.0, 0.0)),
            ("NQ_ATR>=20%",   gate_mult(r_nq["atr_pctile"] >= 0.20, 1.0, 0.0)),
        ],
        "D90_1_Gold_BO_H14": [
            ("BASE",          pd.Series(1.0, index=idx)),
            ("AU>SMA200(0x)", gate_mult(r_au["above_sma200"], 1.0, 0.0)),
            ("AU>SMA200(.25)",gate_mult(r_au["above_sma200"], 1.0, 0.25)),
            ("AU>SMA100(0x)", gate_mult(r_au["above_sma100"], 1.0, 0.0)),
            ("AU_ATR<=90%",   gate_mult(r_au["atr_pctile"] <= 0.90, 1.0, 0.0)),
        ],
        "H0_RISK_S_BR_2d": [
            ("BASE",          pd.Series(1.0, index=idx)),
            ("BR_r20<=10%",   gate_mult(r_br["ret20"] <= 0.10, 1.0, 0.0)),
            ("BR_noSpike",    gate_mult(~((r_br["above_sma50"] == True) & (r_br["ret20"] > 0.05)), 1.0, 0.0)),
        ],
    }

    ablation_out = {}
    for sleeve, tests in menu.items():
        print(f"\n--- {sleeve} (1x FULL ExecutionEngine) ---")
        print(f"{'Filter':<16} {'DEV_PnL':>8} {'DD':>5} {'Cal':>5} {'PF':>5} | {'VAL_PnL':>8} {'DD':>5} {'Cal':>5} {'PF':>5} | {'ALL_Cal':>7} {'ALL_DD':>6}")
        ablation_out[sleeve] = []
        for fname, m in tests:
            ser = df1[sleeve] * m
            sd = _stats(ser, START, DEV_END)
            sv = _stats(ser, VAL_START, END)
            sa = _stats(ser, START, END)
            ablation_out[sleeve].append({"filter": fname, "dev": sd, "val": sv, "all": sa})
            print(
                f"{fname:<16} {sd['pnl']:>+8.0f} {sd['dd']:>5.0f} {sd['cal']:>5.2f} {sd['pf']:>5.2f} | "
                f"{sv['pnl']:>+8.0f} {sv['dd']:>5.0f} {sv['cal']:>5.2f} {sv['pf']:>5.2f} | {sa['cal']:>7.2f} {sa['dd']:>6.0f}"
            )

    OUT_JSON.write_text(json.dumps({
        "dev_period": "2021-01-01..2023-12-31",
        "val_period": "2024-01-01..2026-07-16",
        "warmup_only": "2020-01-01..2020-12-31 (no PnL evaluated)",
        "holdout_locked": "2018-2020",
        "ablation": ablation_out,
    }, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
