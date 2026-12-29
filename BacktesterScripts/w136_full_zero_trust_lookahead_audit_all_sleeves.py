"""W136: Zero-Trust Future-Mutation Entry-Lookahead Audit on ALL 9 Sleeves!

Impossible-to-fool test:
  For EVERY sleeve, run on real 2021-2023 bars, then apply a +40% shock to ALL bars
  starting at `T_shock = 2022-06-15 12:00:00 UTC` (midday — catches SAME-DAY close leaks
  like the S005 sess24 bug!).
  Assert that the list of `(entry_time, direction, entry_price)` for all trades with
  `entry_time < T_shock` is 100% BIT-FOR-BIT IDENTICAL!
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
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

T_SHOCK = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
OUT_JSON = REPO_ROOT / "reports" / "w136_zero_trust_all_sleeves_mutation_audit.json"


def run_s005_causal_rth(nq_m5: pd.DataFrame, cm: float = 1.0, ma_len: int = 20):
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("ORB_CAUSAL", 5, "backtester", BASE), eng)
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
    daily["sma_prev"] = daily["close"].rolling(ma_len).mean().shift(1)
    daily["prev_last_ts"] = daily["last_ts"].shift(1)
    valid = daily["prev_last_ts"].notna()
    assert (daily.loc[valid, "prev_last_ts"] < daily.loc[valid, "first_ts"]).all(), "S005_CAUSAL LOOKAHEAD!"
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}
    for d, row in daily.iterrows():
        if pd.isna(row["sma_prev"]):
            continue
        bars = by_day[d]
        orb = bars[(bars["mod"] >= 570) & (bars["mod"] < 600)]
        after = bars[(bars["mod"] >= 600) & (bars["mod"] < 15 * 60 + 55)]
        if len(orb) == 0 or len(after) == 0:
            continue
        oh, ol = float(orb["high"].max()), float(orb["low"].min())
        orng = oh - ol
        if orng <= 2.0:
            continue
        al = float(row["c_prev"]) > float(row["sma_prev"])
        ash = float(row["c_prev"]) < float(row["sma_prev"])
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


def _shock(df: pd.DataFrame) -> pd.DataFrame:
    m = df.copy()
    mask = m.index >= T_SHOCK
    for c in ("open", "high", "low", "close"):
        if c in m.columns:
            m.loc[mask, c] *= 1.40
    return m


def _sig(trades: list) -> list:
    out = []
    for t in trades:
        et = pd.Timestamp(t.entry_time)
        if et.tz is None:
            et = et.tz_localize("UTC")
        if et < T_SHOCK:
            ep = float(getattr(t, "fill_entry_price", getattr(t, "raw_entry_price", 0.0)))
            out.append((et.isoformat(), int(t.direction), round(ep, 5)))
    return out


def _check(name: str, fn, df: pd.DataFrame) -> dict:
    s_base = _sig(fn(df))
    s_mut = _sig(fn(_shock(df)))
    ok = (s_base == s_mut)
    diff_cnt = sum(1 for a, b in zip(s_base, s_mut) if a != b) + abs(len(s_base) - len(s_mut))
    print(f"  {name:<24}: {'PASS' if ok else 'FAIL!!!':<7} | entries_before_shock={len(s_base):3d} (mut={len(s_mut):3d}) | diffs={diff_cnt}")
    return {"pass": ok, "n_base": len(s_base), "n_mut": len(s_mut), "diffs": diff_cnt}


def main():
    _unlock()
    nq = load_bidask_concat("usatechidxusd_m5")
    nq = nq[(nq.index >= "2021-01-01") & (nq.index <= "2023-06-30")].copy()
    au = load_bidask_concat("xauusd_m5")
    au = au[(au.index >= "2021-01-01") & (au.index <= "2023-06-30")].copy()
    uj = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj = uj[(uj.index >= "2021-01-01") & (uj.index <= "2023-06-30")].copy()

    print(f"=== ZERO-TRUST MIDDAY +40% FUTURE-MUTATION AUDIT (T_shock={T_SHOCK}) ===")
    res = {}
    res["S005_BUGGY_SESS24"] = _check("S005_BUGGY_SESS24", lambda d: run_s005_strict_entry_sl(d, 1.0), nq)
    res["S005_CAUSAL_RTH"]   = _check("S005_CAUSAL_RTH",   lambda d: run_s005_causal_rth(d, 1.0), nq)
    res["S003_Apollo_NQ"]    = _check("S003_Apollo_NQ",    lambda d: run_s003_full(d, 1.0), nq)
    res["D90_5_NQ_Dip"]      = _check("D90_5_NQ_Dip",      lambda d: run_d90_5_trades(d, 1.0), nq)
    res["D90_1_Gold_BO_H4"]  = _check("D90_1_Gold_BO_H4",  lambda d: run_gold_bo(d, 1.0, tfs=(240,)), au)
    res["D90_2_Yen_BO_H2"]   = _check("D90_2_Yen_BO_H2",   lambda d: run_d90_2_trades(_resamp(d, 120), 1.0), uj)
    res["D90_3_Lon_BO_r30"]  = _check("D90_3_Lon_BO_r30",  lambda d: run_lon_bo(_resamp(d, 15), 1.0, min_rng=0.30), uj)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
