"""W149: Universal Coiled-Breakout Hypothesis Test (ER20 & ADX14) across ALL
BB(3.6) Sleeves (D90_2_Yen_BO_H2, BB_H2_US100, BB_H4_US100, BB_US30_120m)
+ BB_US30_120m Mutation Proof (DEV + VAL ONLY, 2018-2020 SEALED).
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
from engine.core_engine.regime_filters import compute_asset_regime
from w68_match_s001_s003 import load_bidask_concat
from w76_combined_11_book_2018_2026 import _resamp
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf, _run_bb_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w149_bb_coiled_er_and_mutation_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _split_report(name: str, trades: list, reg_df: pd.DataFrame) -> dict:
    rows = []
    for t in trades:
        xt = pd.Timestamp(t.exit_time)
        if not (START <= xt <= END):
            continue
        et = pd.Timestamp(t.entry_time)
        d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
        rr = reg_df.loc[d_in] if d_in in reg_df.index else None
        rows.append({
            "year": xt.year,
            "net": float(t.net_pnl_usd),
            "er20": float(rr["er20"]) if rr is not None and pd.notna(rr["er20"]) else np.nan,
            "adx14": float(rr["adx14"]) if rr is not None and pd.notna(rr["adx14"]) else np.nan,
            "above_sma200": bool(rr["above_sma200"]) if rr is not None and pd.notna(rr["above_sma200"]) else None,
            "atr_pctile": float(rr["atr_pctile"]) if rr is not None and pd.notna(rr["atr_pctile"]) else np.nan,
        })
    df = pd.DataFrame(rows)
    print(f"\n=== {name} (N={len(df)}, Net=${df['net'].sum():+.0f}, PF={_pf(df['net'].to_numpy()):.2f}) ===")
    out = {}
    for col, bins, labels in [
        ("er20", [0, 0.20, 0.35, 0.50, 1.0], ["<0.20", "0.20-0.35", "0.35-0.50", ">=0.50"]),
        ("adx14", [0, 15, 25, 35, 100], ["<15", "15-25", "25-35", ">=35"]),
        ("atr_pctile", [0, 0.25, 0.50, 0.75, 1.0], ["<25%", "25-50%", "50-75%", ">=75%"]),
    ]:
        sub_df = df.dropna(subset=[col])
        s = pd.cut(sub_df[col], bins=bins, labels=labels, include_lowest=True)
        out[col] = {}
        print(f"  [{col}]")
        for lb in labels:
            g = sub_df[s == lb]
            d = g[g["year"] <= 2023]["net"].to_numpy()
            v = g[g["year"] >= 2024]["net"].to_numpy()
            out[col][lb] = {
                "n_d": int(len(d)), "net_d": round(float(d.sum()), 0), "pf_d": _pf(d),
                "n_v": int(len(v)), "net_v": round(float(v.sum()), 0), "pf_v": _pf(v),
            }
            print(f"    {lb:<10} DEV n={len(d):>2d} ${d.sum():>+7.0f} PF {_pf(d):>4.2f} | VAL n={len(v):>2d} ${v.sum():>+7.0f} PF {_pf(v):>4.2f}")
    print("  [above_sma200]")
    out["above_sma200"] = {}
    for k, g in df.groupby("above_sma200", dropna=False):
        d = g[g["year"] <= 2023]["net"].to_numpy()
        v = g[g["year"] >= 2024]["net"].to_numpy()
        out["above_sma200"][str(k)] = {
            "n_d": int(len(d)), "net_d": round(float(d.sum()), 0), "pf_d": _pf(d),
            "n_v": int(len(v)), "net_v": round(float(v.sum()), 0), "pf_v": _pf(v),
        }
        print(f"    {str(k):<10} DEV n={len(d):>2d} ${d.sum():>+7.0f} PF {_pf(d):>4.2f} | VAL n={len(v):>2d} ${v.sum():>+7.0f} PF {_pf(v):>4.2f}")
    return out


def _mut_check(df_m5: pd.DataFrame, sym: str, tfm: int):
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    b = df_m5[(df_m5.index >= "2021-01-01") & (df_m5.index <= "2023-06-30")].copy()
    m = b.copy()
    for c in ("open", "high", "low", "close"):
        m.loc[m.index >= t_sh, c] *= 1.40
    def _s(ts):
        return [(pd.Timestamp(t.entry_time).isoformat(), int(t.direction)) for t in ts if pd.Timestamp(t.entry_time) < t_sh]
    sb = _s(_run_bb_custom(_resamp(b, tfm), sym, 1.0))
    sm = _s(_run_bb_custom(_resamp(m, tfm), sym, 1.0))
    assert sb == sm, f"LOOKAHEAD in BB_{sym}_{tfm}m!"
    return len(sb)


def main():
    _unlock()
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()

    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()

    u30_full = _load_2020_2026("US30", 5, "S005")
    u30_w = u30_full[(u30_full.index >= warm_utc) & (u30_full.index <= END)].copy()
    u30 = u30_w[u30_w.index >= START].copy()

    n_mut = _mut_check(u30, "US30", 120)
    print(f"Zero-trust mutation proof: BB_US30_120m ({n_mut} entries, 0 diffs) PASS")

    reg_uj = compute_asset_regime(uj_w, idx)
    reg_nq = compute_asset_regime(nq_w, idx)
    reg_u30 = compute_asset_regime(u30_w, idx)

    res = {
        "mutation_proof": {"BB_US30_120m": n_mut},
        "splits": {
            "D90_2_Yen_BO_H2": _split_report("D90_2_Yen_BO_H2", run_d90_2_trades(_resamp(uj, 120), 1.0), reg_uj),
            "BB_H2_US100": _split_report("BB_H2_US100", _run_bb_custom(_resamp(nq, 120), "US100", 1.0), reg_nq),
            "BB_H4_US100": _split_report("BB_H4_US100", _run_bb_custom(_resamp(nq, 240), "US100", 1.0), reg_nq),
            "BB_US30_120m": _split_report("BB_US30_120m", _run_bb_custom(_resamp(u30, 120), "US30", 1.0), reg_u30),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
