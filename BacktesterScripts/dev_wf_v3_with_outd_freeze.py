"""WF_V3 PRE-REGISTRATION ADDON: WF_V2_24 + 3 Zero-Swap Two-Sided OUTD_FADE Sleeves (STRICTLY 2018-2021 DEV).

Adds ONLY the 3 rock-solid, zero-swap ($0.00!), two-sided, non-US100 exhaustion-bar fades
verified across 6/6 (US30), 6/6 (XAUUSD), and 3/3 h1 (EURGBP) plateaus in Wave 16:
  - OUTD_US30_s10_h1   : PF1=1.53 PF2=1.43 YP=4/4 L2=+3.5 S2=+4.8 Fr1=13.4% Swap=0.0%
  - OUTD_XAUUSD_s10_h2 : PF1=1.38 PF2=1.19         L2=+2.9 S2=+4.6 Fr1=32.1% Swap=0.0%
  - OUTD_EURGBP_s10_h1 : PF1=1.51 PF2=1.23 YP=3/4 L2=+3.0 S2=+1.4 Fr1=33.3% Swap=0.0%

Runs:
  - 3/3 Future-Mutation Zero-Leak Proofs (+50% OHLC >= 2021-01-01 -> 0 changed pre-2020-12-15 trades!)
  - Head-to-head vs WF_V2_24 on MAX(fresh-$100 yrDD2)<=9.95%, 70%-excess-shaved return, Swap%,
    4/4 internal expanding walk-forward folds, and Drop_US100 robustness!
  - Saves reports/dev_frozen_wf_v3_pre_val.json (does NOT alter frozen WF_V2 eff85f4!).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import load_bars
from engine.research.walk_forward import (
    compute_normalized_return,
    cost_decomposition,
    deflated_sharpe_ratio,
    make_walk_forward_folds,
    true_daily_drawdown_pct,
)
from BacktesterScripts.goal_holdout_2022_2023 import STARTING_EQ, _clip
from BacktesterScripts.promax_holdout_2022_2023 import REAL_SPREAD_FLOOR, _trade_metrics
from BacktesterScripts.dev_build_and_wf_v2_2018_2021 import (
    DAYS_DEV, DEV_END, DEV_START, SLEEVES, _daily,
)

N_CUM_TRIALS_V3 = 1350  # honest cumulative count incl. Waves 12-16
OUT_JSON = REPO_ROOT / "reports" / "dev_frozen_wf_v3_pre_val.json"

_MUT_CUT: pd.Timestamp | None = None
_MUT_FAC: float = 1.0


def _load_m15_h1(sym: str, tf: int) -> pd.DataFrame:
    df, _ = load_bars(sym, tf, "pre2023")
    df = df[(df.index >= pd.Timestamp("2017-06-01", tz="UTC")) & (df.index < DEV_END)].copy()
    if _MUT_CUT is not None and _MUT_FAC != 1.0:
        m = df.index >= _MUT_CUT
        for col in ("open", "high", "low", "close"):
            if col in df.columns:
                df.loc[m, col] = df.loc[m, col].astype(float) * _MUT_FAC
    return df


def slv_outd_fade(sym: str, cm: float, sl_atr: float = 1.0, hold_d: int = 1, end_limit: pd.Timestamp = DEV_END) -> list:
    df60 = _load_m15_h1(sym, 60)
    df15 = _load_m15_h1(sym, 15)
    d1 = df60.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    bc = df60["close"].resample("1D").count().reindex(d1.index).fillna(0)
    d1 = d1[bc >= 4].copy()
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()], axis=1).max(axis=1)
    d1["atr"] = tr.rolling(14).mean()
    d1["is_outside"] = (d1["high"] > d1["high"].shift(1)) & (d1["low"] < d1["low"].shift(1))
    sub = df15[(df15.index.hour >= 7) & (df15.index.hour < 20)]
    sp_col = "spread" in sub.columns
    smap = {d: (g.index, g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float), g["spread"].to_numpy(float) if sp_col else np.full(len(g), np.nan)) for d, g in sub.groupby(sub.index.normalize(), sort=True) if len(g) >= 6}

    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"OUTD_{sym}", 2101, "backtester", STARTING_EQ), eng)
    days = d1.index
    for i in range(20, len(days) - hold_d):
        if not (DEV_START <= days[i + 1] < end_limit):
            continue
        atr = float(d1["atr"].iloc[i])
        if not (np.isfinite(atr) and atr > 0 and bool(d1["is_outside"].iloc[i])):
            continue
        dr = -1 if float(d1["close"].iloc[i]) > float(d1["open"].iloc[i]) else 1
        for hd in range(1, hold_d + 1):
            td = days[i + hd]
            if td >= end_limit:
                break
            sess = smap.get(td)
            if sess is None:
                continue
            ts_a, op_a, hi_a, lo_a, cl_a, sp_a = sess
            ent_px = float(op_a[0]); sl_px = ent_px - dr * sl_atr * atr
            xp, tout, rsn, xi = float(cl_a[-1]), ts_a[-1], "eod", len(cl_a) - 1
            for k in range(len(op_a)):
                hit = eng.resolve_bar_exit(dr, float(op_a[k]), float(hi_a[k]), float(lo_a[k]), sl_px, None)
                if hit is not None:
                    xp, rsn, tout, xi = hit[0], hit[1], ts_a[k], k
                    break
            ds = f"{td.strftime('%Y-%m-%d')}_{hd}"
            if pm.request_signal_slot(sym, ds):
                sp0 = float(sp_a[0]) if (np.isfinite(sp_a[0]) and sp_a[0] > 0) else REAL_SPREAD_FLOOR.get(sym)
                spx = float(sp_a[xi]) if (np.isfinite(sp_a[xi]) and sp_a[xi] > 0) else REAL_SPREAD_FLOOR.get(sym)
                lots, ru, er_r = pm.calculate_position_size(sym, ent_px, sl_px, 0.01)
                pm.log_trade_from_execution(sym, ds, eng.execute_trade(sym, dr, ent_px, xp, lots, ts_a[0], tout, rsn, sl_px, None, sp0, spx, risk_usd_override=ru), er_r, ru)
    return pm.trades


OUTD_SLEEVES = {
    "OUTD_US30_s10_h1":   lambda cm: slv_outd_fade("US30", cm, 1.0, 1),
    "OUTD_XAUUSD_s10_h2": lambda cm: slv_outd_fade("XAUUSD", cm, 1.0, 2),
    "OUTD_EURGBP_s10_h1": lambda cm: slv_outd_fade("EURGBP", cm, 1.0, 1),
}


def _max_yr_dd(dser: pd.Series) -> float:
    return max(true_daily_drawdown_pct(dser[dser.index.year == y], STARTING_EQ) for y in (2018, 2019, 2020, 2021))


def _scale_yrdd(dser: pd.Series, cap: float = 9.95) -> float:
    lo, hi = 0.05, 80.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _max_yr_dd(dser * mid) <= cap:
            lo = mid
        else:
            hi = mid
    return round(lo, 4)


def _combine(df: pd.DataFrame, w: dict[str, float]) -> pd.Series:
    cols = list(w.keys()); mu = float(np.mean(list(w.values())))
    out = pd.Series(0.0, index=df.index)
    for c in cols:
        out += df[c] * (w[c] / (len(cols) * mu))
    return out


def _invvol_w(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    iv = {c: 1.0 / max(float(df[c].resample("ME").sum().std(ddof=1)), 0.10) for c in cols}
    mu = float(np.mean(list(iv.values())))
    return {c: round(iv[c] / mu, 4) for c in cols}


def main() -> None:
    global _MUT_CUT, _MUT_FAC
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT FAILED")

    # 3/3 Future-mutation zero-leak proofs on the 3 new OUTD sleeves
    cut_chk = pd.Timestamp("2020-12-15", tz="UTC")
    def _sig(trades):
        return [(getattr(t, "instrument", getattr(t, "pair", "")), int(t.direction), pd.Timestamp(t.entry_time).isoformat(), pd.Timestamp(t.exit_time).isoformat(), round(float(t.net_pnl_usd), 5))
                for t in trades if (pd.Timestamp(t.exit_time).tz_localize("UTC") if pd.Timestamp(t.exit_time).tzinfo is None else pd.Timestamp(t.exit_time).tz_convert("UTC")) < cut_chk]
    base_s = {nm: _sig(_clip(fn(2.0), DEV_START, DEV_END, True)) for nm, fn in OUTD_SLEEVES.items()}
    _MUT_CUT = pd.Timestamp("2021-01-01", tz="UTC"); _MUT_FAC = 1.50
    leaks = {}
    for nm, fn in OUTD_SLEEVES.items():
        mut_s = _sig(_clip(fn(2.0), DEV_START, DEV_END, True))
        leaks[nm] = f"PASS ({len(base_s[nm])} trades)" if mut_s == base_s[nm] else "LEAK_FAIL"
    _MUT_CUT = None; _MUT_FAC = 1.0
    print(f"OUTD ZERO-LEAK PROOFS: {leaks}")
    if any(not v.startswith("PASS") for v in leaks.values()):
        raise RuntimeError("OUTD LEAK DETECTED!")

    # Load all 24 WF_V2 sleeves + 3 OUTD sleeves
    cols24 = [k for k, v in SLEEVES.items() if v[0] != "Anchor"]
    cols_zsw12 = [k for k, v in SLEEVES.items() if v[2]]
    all_fns = {c: SLEEVES[c][4] for c in cols24}
    all_fns.update(OUTD_SLEEVES)

    t1_all = {c: _clip(fn(1.0), DEV_START, DEV_END, True) for c, fn in all_fns.items()}
    t2_all = {c: _clip(fn(2.0), DEV_START, DEV_END, True) for c, fn in all_fns.items()}
    df1 = pd.DataFrame({c: _daily(t1_all[c]) for c in all_fns}, index=DAYS_DEV)
    df2 = pd.DataFrame({c: _daily(t2_all[c]) for c in all_fns}, index=DAYS_DEV)

    cols_zsw15 = cols_zsw12 + list(OUTD_SLEEVES.keys())
    cols_27 = cols24 + list(OUTD_SLEEVES.keys())
    specs = [
        ("WF_V3_ZERO_SWAP_15", {c: 1.0 for c in cols_zsw15}),
        ("WF_V3_EW_27",        {c: 1.0 for c in cols_27}),
        ("WF_V3_IV_27",        _invvol_w(df2, cols_27)),
        ("WF_V3_NO_US100_22",  {c: 1.0 for c in cols_27 if "US100" not in c}),
    ]
    folds = make_walk_forward_folds("2018-01-01", "2022-01-01", train_months=24, test_months=6, expanding=True)
    ports = {}
    print("\n=== WF_V3 (+3 ZERO-SWAP OUTD_FADE) vs MAX(FRESH-$100 yrDD2)<=9.95% (2018-2021 DEV) ===")
    print(f"{'Portfolio':<20} {'Sc':>5} {'Raw2%':>6} {'ShM2%':>6} {'ShG2%':>6} {'ShM1%':>6} {'yrDD2':>5} {'dDD2':>5} {'Sh2':>5} {'DSR':>5} {'Swp%':>5} {'WF'}")
    for lbl, w in specs:
        b2 = _combine(df2, w); sc = _scale_yrdd(b2, 9.95)
        d2 = b2 * sc; d1 = _combine(df1, w) * sc
        nr2 = compute_normalized_return(d2, 3.0, STARTING_EQ, 0.70)
        nr1 = compute_normalized_return(d1, 3.0, STARTING_EQ, 0.70)
        m2 = d2.resample("ME").sum().to_numpy(dtype=float)
        sh2, dsr2 = deflated_sharpe_ratio(m2, N_CUM_TRIALS_V3)
        cols = list(w.keys()); mu = float(np.mean(list(w.values())))
        eff_m = {c: round((w[c] / (len(cols) * mu)) * sc, 4) for c in cols}
        swp = sum(cost_decomposition(t1_all[c])["swap_usd"] * eff_m[c] for c in cols)
        totf = sum(cost_decomposition(t1_all[c])["total_fric_usd"] * eff_m[c] for c in cols)
        fp = sum(1 for _, _, ts, te in folds if float(d2[(d2.index >= ts) & (d2.index < te)].sum()) > 0)
        ports[lbl] = {
            "cols": cols, "weights": w, "eff_mults": eff_m, "scale": sc,
            "raw_m2": nr2.raw_monthly_pct, "sh_med_m2": nr2.shaved_above_median_mo_pct, "sh_g36_m2": nr2.shaved_above_goal_mo_pct,
            "sh_med_m1": nr1.shaved_above_median_mo_pct, "raw_m1": nr1.raw_monthly_pct,
            "max_yrDD2": _max_yr_dd(d2), "dDD2": true_daily_drawdown_pct(d2, STARTING_EQ),
            "yr2": nr2.annual_pnl, "sh2": sh2, "dsr2_p": dsr2,
            "swap_pct_fric": round(swp / max(totf, 1e-6) * 100.0, 1),
            "wf_pos_folds": fp,
            "parity_2x": {c: {"n": len(t2_all[c]), "net2": round(float(df2[c].sum()), 4)} for c in list(OUTD_SLEEVES.keys())},
        }
        print(f"{lbl:<20} {sc:>5.2f} {nr2.raw_monthly_pct:>6.2f} {nr2.shaved_above_median_mo_pct:>6.2f} {nr2.shaved_above_goal_mo_pct:>6.2f} {nr1.shaved_above_median_mo_pct:>6.2f} {ports[lbl]['max_yrDD2']:>5.2f} {ports[lbl]['dDD2']:>5.2f} {sh2:>5.2f} {dsr2:>5.3f} {ports[lbl]['swap_pct_fric']:>5.1f} {fp}/4")

    raw_txt = json.dumps({"period": "DEV_ONLY_2018_2021", "n_cum_trials": N_CUM_TRIALS_V3, "outd_zero_leak_proofs": leaks, "portfolios": ports}, indent=2)
    OUT_JSON.write_text(raw_txt)
    print(f"\nSAVED WF_V3 PRE-REG: {OUT_JSON} (sha256={hashlib.sha256(raw_txt.encode()).hexdigest()[:16]})", flush=True)


if __name__ == "__main__":
    main()
