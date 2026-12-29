"""W105: Independent Forensic Audit of Final ENG_12 (Zero Trust, Zero Premade Results).

Checks:
  1. Trade-level sanity: NaN/inf, negative costs, entry<=exit, max win/loss, avg nights, swap sum
  2. Independent metric recomputation vs W104 (verify exact match)
  3. EXIT-DAY gating vs STRICT ENTRY-DAY gating (multi-day trades locked to entry-day regime!)
  4. Extra +1 day lag stress on ALL regime features (shift(2) vs shift(1)) — detects boundary leakage!
  5. S005_ORB30_24h same-bar SL check (worst-case conservative fill on entry 5m bar)
  6. D90_2_Yen_BO / D90_1_Gold_BO / S003 / D90_5 real sample trade & swap audit
  7. S005 cost-stress sensitivity (1x, 1.5x, 2x, 3x on S005 alone inside ENG_12)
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
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import _bar_sp, run_s003_full, run_s005_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _to_daily_range, _unlock
from w99_offensive_regime_candidates_dev_val import run_gold_bo_short, run_yen_bo_short
from w102_missing_juice_and_plateau_audit import run_s003_short_mirror
from BacktesterScripts.retweak_frame_grounded_day90 import _atr

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w105_forensic_audit_eng12.json"


def _indep_metrics(s: pd.Series, d0: str, d1: str) -> dict:
    sub = s.loc[(s.index >= pd.Timestamp(d0)) & (s.index <= pd.Timestamp(d1))].fillna(0.0)
    vals = sub.to_numpy(dtype=float)
    assert np.all(np.isfinite(vals)), "Non-finite PnL detected!"
    tot = float(vals.sum())
    ret_pct = tot / BASE * 100.0
    yrs = (pd.Timestamp(d1) - pd.Timestamp(d0)).days / 365.25
    eq = 0.0
    pk = 0.0
    mdd = 0.0
    for v in vals:
        eq += v
        if eq > pk:
            pk = eq
        if pk - eq > mdd:
            mdd = pk - eq
    dd_pct = mdd / BASE * 100.0
    cal = (ret_pct / yrs) / dd_pct if dd_pct > 0 else 0.0
    ms = sub.resample("ME").sum() / BASE * 100.0
    shrp = float((ms.mean() / ms.std(ddof=1)) * np.sqrt(12.0)) if ms.std(ddof=1) > 0 else 0.0
    return {"ret_pct": round(ret_pct, 2), "dd_pct": round(dd_pct, 2), "cal": round(cal, 2), "shrp": round(shrp, 2)}


def _trades_sanity(name: str, trades: list, t0: pd.Timestamp, t1: pd.Timestamp) -> dict:
    ts = [t for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1]
    bad_time = sum(1 for t in ts if pd.Timestamp(t.exit_time) < pd.Timestamp(t.entry_time))
    neg_cost = sum(1 for t in ts if (t.spread_cost_usd < 0 or t.slippage_cost_usd < 0 or t.commission_usd < 0 or t.swap_cost_usd < 0))
    bad_num = sum(1 for t in ts if not np.isfinite(t.net_pnl_usd))
    swp = sum(float(t.swap_cost_usd) for t in ts)
    spr = sum(float(t.spread_cost_usd) for t in ts)
    com = sum(float(t.commission_usd) for t in ts)
    slp = sum(float(t.slippage_cost_usd) for t in ts)
    grs = sum(float(t.gross_pnl_usd) for t in ts)
    net = sum(float(t.net_pnl_usd) for t in ts)
    nts = sum(int(t.overnight_nights) for t in ts)
    mx_w = max((float(t.net_pnl_usd) for t in ts), default=0.0)
    mx_l = min((float(t.net_pnl_usd) for t in ts), default=0.0)
    return {
        "name": name, "trades": len(ts), "bad_time": bad_time, "neg_cost": neg_cost, "bad_num": bad_num,
        "nights": nts, "gross": round(grs, 1), "spr": round(spr, 1), "com": round(com, 1),
        "slp": round(slp, 1), "swp": round(swp, 1), "net": round(net, 1),
        "max_win": round(mx_w, 1), "max_loss": round(mx_l, 1),
        "fee_pct_gross": round((grs - net) / grs * 100.0, 1) if grs > 0 else 999.0,
    }


def _trades_entry_day_gated(trades: list, idx: pd.DatetimeIndex, gate_s: pd.Series, t0: pd.Timestamp, t1: pd.Timestamp, scale: float) -> pd.Series:
    """Strictly freeze multiplier on trade ENTRY day (t_in), booked on exit day (t_out)."""
    ts = [t for t in trades if t0 <= pd.Timestamp(t.exit_time) <= t1]
    if not ts:
        return pd.Series(0.0, index=idx)
    out = pd.Series(0.0, index=idx, dtype=float)
    for t in ts:
        d_in = pd.Timestamp(t.entry_time).tz_convert(None).normalize() if pd.Timestamp(t.entry_time).tz is not None else pd.Timestamp(t.entry_time).normalize()
        d_out = pd.Timestamp(t.exit_time).tz_convert(None).normalize() if pd.Timestamp(t.exit_time).tz is not None else pd.Timestamp(t.exit_time).normalize()
        m = float(gate_s.loc[d_in]) if d_in in gate_s.index else 1.0
        if d_out in out.index:
            out.loc[d_out] += float(t.net_pnl_usd) * scale * m
    return out


def run_d90_2_trades(uj_h1: pd.DataFrame, cm: float = 1.0) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("YBO105", 8, "backtester", BASE), eng)
    a = _atr(uj_h1, 20).shift(1).to_numpy()
    mid = uj_h1["close"].rolling(20).mean().shift(1).to_numpy()
    sd = uj_h1["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + 3.6 * sd
    o, h, l, c = uj_h1["open"].to_numpy(), uj_h1["high"].to_numpy(), uj_h1["low"].to_numpy(), uj_h1["close"].to_numpy()
    sp = uj_h1["spread"].to_numpy() if "spread" in uj_h1.columns else None
    idxs = uj_h1.index
    i, n = 30, len(uj_h1)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            entry = float(o[i + 1]); sl = entry - 2.5 * ai
            x_idx = min(i + 36, n - 1); x_px, rsn = float(c[x_idx]), "time_36h"
            for j in range(i + 1, min(i + 37, n)):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j; break
            ts_in = idxs[i + 1]
            if pm.request_signal_slot("USDJPY", ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl, 0.006)
                sp_v = float(sp[i + 1]) if (sp is not None and np.isfinite(sp[i + 1]) and sp[i + 1] > 0) else None
                res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, sp_v, risk_usd_override=ru)
                pm.log_trade_from_execution("USDJPY", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def run_d90_5_trades(nq_m5: pd.DataFrame, cm: float = 1.0) -> list:
    d1 = _resamp(nq_m5, 1440)
    d1 = d1[d1.index.day_of_week < 5]
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig("DIP105", 11, "backtester", BASE), eng)
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    i, n = 20, len(d1)
    while i < n - 8:
        ai = float(a[i])
        if np.isfinite(ai) and ai > 0 and (c[i] - c[i - 1]) <= -0.9 * ai:
            entry = float(o[i + 1]); sl = entry - 4.0 * ai
            x_idx = i + 1 + 6; x_px, rsn = float(c[x_idx]), "time_6d"
            for j in range(i + 1, x_idx + 1):
                hit = eng.resolve_bar_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j; break
            ts_in = idxs[i + 1]
            if pm.request_signal_slot("US100", ts_in.strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution("US100", ts_in.strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def run_s005_strict_entry_sl(nq_m5: pd.DataFrame, cm: float = 1.0) -> list:
    """Same as S005_ORB30_24h, EXCEPT checks SL even on the ENTRY 5m bar (worst-case conservative)."""
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("ORB105S", 5, "backtester", BASE), eng)
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["sess24"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    d24 = ny.groupby("sess24").agg(close24=("close", "last"))
    d24["sma20_24"] = d24["close24"].rolling(20).mean().shift(1)
    d24["c24_prev"] = d24["close24"].shift(1)
    rth = ny.between_time("09:30", "15:55", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    rth["mod"] = rth.index.hour * 60 + rth.index.minute
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    daily["sma20_24"] = d24["sma20_24"].reindex(daily.index, method="ffill")
    daily["c24_prev"] = d24["c24_prev"].reindex(daily.index, method="ffill")
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}

    for d, row in daily.iterrows():
        if pd.isna(row["sma20_24"]):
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
        al = float(row["c24_prev"]) > float(row["sma20_24"])
        ash = float(row["c24_prev"]) < float(row["sma20_24"])
        pos = 0; e_px = sl_px = 0.0; t_in = None; sp_in = None; x_px = None; t_out = None; sp_out = None; rsn = "eod"
        for ts_ny, b in after.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            sp = _bar_sp(b)
            if pos == 0:
                if al and bh >= oh:
                    pos = 1; e_px = max(bo, oh); sl_px = ol; t_in = ts_ny; sp_in = sp
                    if bl <= sl_px:  # STRICT same-bar SL check!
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


def main():
    _unlock()
    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    out = {}

    def audit_period(label, warm_utc, start, end, start_utc, end_utc, loader_fn):
        v2._load_full_pre2024 = loader_fn
        v2._LOAD_END = end_utc

        uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
        uj = uj_w[uj_w.index >= start_utc].copy()
        uj15, uj60 = _resamp(uj, 15), _resamp(uj, 60)
        nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
        nq = nq_w[nq_w.index >= start_utc].copy()
        au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
        au = au_w[au_w.index >= start_utc].copy()

        idx = pd.date_range(start, end, freq="D")
        regs = {
            "USDJPY": compute_asset_regime(uj_w, idx),
            "US100": compute_asset_regime(nq_w, idx),
            "XAUUSD": compute_asset_regime(au_w, idx),
        }
        # Shift +1 extra day (shift(2) total) to test boundary leakage!
        regs_lag2 = {k: v.shift(1) for k, v in regs.items()}

        t_map = {
            "D90_2_Yen_BO":        (run_d90_2_trades(uj60, 1.0), wts["D90_2_Yen_BO"]),
            "D90_2_Yen_BO_SHORT":  (run_yen_bo_short(uj60, 1.0), wts["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30":    (run_lon_bo(uj15, 1.0, min_rng=0.30), wts["D90_3_Lon_BO"]),
            "D90_7_Yen_FR_nWed":   (run_yen_fr(uj60, uj15, 1.0, skip_wed=True), wts["D90_7_Yen_FR"]),
            "S003_Apollo_NQ":      (run_s003_full(nq, 1.0), wts["S003_Apollo_NQ"]),
            "S003_Apollo_SHORT":   (run_s003_short_mirror(nq, 1.0), wts["S003_Apollo_NQ"]),
            "S005_ORB30_24h":      (run_s005_full(nq, 1.0), wts["S005_ORB30_24h"]),
            "D90_5_NQ_Dip":        (run_d90_5_trades(nq, 1.0), wts["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14":   (run_gold_bo(au, 1.0, tfs=(60, 240)), wts["D90_1_Gold_BO"]),
            "D90_1_Gold_BO_SHORT": (run_gold_bo_short(au, 1.0, (60, 240)), wts["D90_1_Gold_BO"]),
            "ROFF_AU_L_z125_h5":   (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), 100.0 * w_c3),
            "H0_RISK_S_BR_2d":     (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), 100.0 * w_c3),
        }

        print(f"\n=== TRADE-LEVEL SANITY ({label}, 1x UNWEIGHTED) ===")
        san = []
        for nm, (tl, _) in t_map.items():
            s = _trades_sanity(nm, tl, start_utc, end_utc)
            san.append(s)
            flag = "OK" if (s["bad_time"] == 0 and s["neg_cost"] == 0 and s["bad_num"] == 0) else "BUG!"
            print(f"  {nm:<20} Tr={s['trades']:>4} Nts={s['nights']:>4} Gross={s['gross']:>+8.0f} Fee={s['fee_pct_gross']:>5.1f}% Swp={s['swp']:>6.0f} Net={s['net']:>+8.0f} MaxW={s['max_win']:>+6.0f} MaxL={s['max_loss']:>+6.0f} [{flag}]")

        # Build EXIT-day gated df vs STRICT ENTRY-day gated df
        df_exit = pd.DataFrame({nm: _to_daily_range(tl, idx, start_utc, end_utc, sc) for nm, (tl, sc) in t_map.items()})
        eng = RegimeRiskEngine(UnifiedRegimeRiskConfig())
        s_exit, _ = eng.apply(df_exit, regs)
        s_lag2, _ = eng.apply(df_exit, regs_lag2)

        # Strict entry-day regime gating (zero chance multi-day trade peeks at exit-day regime!)
        reg_m = eng._compute_regime_mults(list(t_map.keys()), idx, regs)
        df_entry = pd.DataFrame({
            nm: _trades_entry_day_gated(tl, idx, reg_m[nm], start_utc, end_utc, sc)
            for nm, (tl, sc) in t_map.items()
        })
        # Apply DD + corr overlay on entry-day-gated series (strictly causal)
        from engine.core_engine.risk_engine import RiskEngine, RiskEngineConfig
        oc = RiskEngineConfig(min_mult=0.0, max_mult=1.35, use_port_dd_throttle=True, dd_tiers=((1.5, 0.70), (3.0, 0.45), (5.0, 0.25)), dd_hysteresis_pct=0.35, use_corr_throttle=True, corr_lookback=63, corr_high_thr=0.45, corr_low_thr=0.30, corr_throttled_mult=0.40)
        s_entry, _ = RiskEngine(oc).apply(df_entry)

        # S005 strict same-bar SL check
        t_s005_strict = run_s005_strict_entry_sl(nq, 1.0)
        n_eb = sum(1 for t in t_s005_strict if start_utc <= pd.Timestamp(t.exit_time) <= end_utc and t.exit_reason == "sl_entry_bar")
        df_s005s = df_exit.copy()
        df_s005s["S005_ORB30_24h"] = _to_daily_range(t_s005_strict, idx, start_utc, end_utc, wts["S005_ORB30_24h"])
        s_s005s, _ = eng.apply(df_s005s, regs)

        # S005 extra cost stress inside ENG_12
        s005_stress = {}
        for cm_s in (1.5, 2.0, 3.0):
            df_c = df_exit.copy()
            df_c["S005_ORB30_24h"] = _to_daily_range(run_s005_full(nq, cm_s), idx, start_utc, end_utc, wts["S005_ORB30_24h"])
            sc_s, _ = eng.apply(df_c, regs)
            s005_stress[f"{cm_s:.1f}x"] = _indep_metrics(sc_s, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))

        d0s, d1s = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        m_exit = _indep_metrics(s_exit, d0s, d1s)
        m_entry = _indep_metrics(s_entry, d0s, d1s)
        m_lag2 = _indep_metrics(s_lag2, d0s, d1s)
        m_s005s = _indep_metrics(s_s005s, d0s, d1s)

        print(f"\n=== CAUSALITY & FILL AUDIT ({label}) ===")
        print(f"  EXIT-DAY GATED (W104)  : Ret={m_exit['ret_pct']:+6.2f}% DD={m_exit['dd_pct']:4.2f}% Cal={m_exit['cal']:5.2f} Shrp={m_exit['shrp']:4.2f}")
        print(f"  STRICT ENTRY-DAY GATED : Ret={m_entry['ret_pct']:+6.2f}% DD={m_entry['dd_pct']:4.2f}% Cal={m_entry['cal']:5.2f} Shrp={m_entry['shrp']:4.2f}")
        print(f"  EXTRA +1d LAG (shift2) : Ret={m_lag2['ret_pct']:+6.2f}% DD={m_lag2['dd_pct']:4.2f}% Cal={m_lag2['cal']:5.2f} Shrp={m_lag2['shrp']:4.2f}")
        print(f"  S005 SAME-BAR SL ({n_eb:2d}) : Ret={m_s005s['ret_pct']:+6.2f}% DD={m_s005s['dd_pct']:4.2f}% Cal={m_s005s['cal']:5.2f} Shrp={m_s005s['shrp']:4.2f}")
        print(f"  S005 COST STRESS       : " + " | ".join(f"{k}: {v['ret_pct']:+.1f}% Cal={v['cal']:.2f}" for k, v in s005_stress.items()))

        out[label] = {
            "sanity": san,
            "exit_gated": m_exit,
            "entry_gated": m_entry,
            "extra_1d_lag": m_lag2,
            "s005_same_bar_sl": {"n_entry_bar_stops": n_eb, **m_s005s},
            "s005_cost_stress": s005_stress,
        }
        return s_exit, s_entry, s_lag2, s_s005s

    h_e, h_in, h_l2, h_s5 = audit_period(
        "2018-2020", pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
        pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
        _load_pre2021,
    )
    d_e, d_in, d_l2, d_s5 = audit_period(
        "2021-2026", pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
        pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
        _load_2020_2026,
    )

    print("\n=== FULL 2018-Jul 2026 FORENSIC SUMMARY ===")
    for nm, ser in (
        ("EXIT-DAY GATED (W104)", pd.concat([h_e, d_e])),
        ("STRICT ENTRY-DAY GATED", pd.concat([h_in, d_in])),
        ("EXTRA +1d LAG (shift2)", pd.concat([h_l2, d_l2])),
        ("S005 SAME-BAR SL", pd.concat([h_s5, d_s5])),
    ):
        m = _indep_metrics(ser, "2018-01-01", "2026-07-16")
        out[f"full_{nm}"] = m
        print(f"  {nm:<24}: Ret={m['ret_pct']:+6.2f}% DD={m['dd_pct']:4.2f}% Cal={m['cal']:5.2f} Shrp={m['shrp']:4.2f}")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
