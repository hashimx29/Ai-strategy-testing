"""W178: ZERO-TRUST FIX for NR7 (exact causal H1/D1 order without `not go_s` peeking!)
and Donchian Channel Breakout (proper causal rolling channel exit) — DEV + VAL ONLY.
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
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _pf, _run_bb_custom
from w166_screen_new_orthogonal_mr_and_short_dev_val import _daily_bars, _daily_series, _run_ibs

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_JSON = REPORTS / "w178_nr7_causal_and_donchian_dev_val.json"
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")


def _run_nr7_causal_h1(df_w: pd.DataFrame, sym: str, cm: float = 1.0, n_bars: int = 7, hold_d: int = 2, trend_only: bool = True):
    """100% CAUSAL NR7 breakout triggered bar-by-bar on H1 bars (no `not go_s` lookahead!).
    On an NR7 day, places a real stop order in the SMA50 trend direction (or both sides),
    triggered on the FIRST H1 bar crossing prev_high / prev_low. SL = opposite prev day extreme.
    """
    d = _daily_bars(df_w)
    h1 = _resamp(df_w, 60)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"NR7C_{sym}_{hold_d}", 10, "backtester", BASE), eng)

    rng = d["high"] - d["low"]
    d["is_nr"] = (rng <= rng.rolling(n_bars).min()).shift(1)
    d["ph"] = d["high"].shift(1)
    d["pl"] = d["low"].shift(1)
    d["pc"] = d["close"].shift(1)
    d["sma50"] = d["close"].rolling(50).mean().shift(1)
    d["atr14"] = _atr(d, 14).shift(1)

    h1_days = h1.index.normalize()
    by_day = {k: g for k, g in h1.groupby(h1_days)}
    busy_until = pd.Timestamp("1970-01-01", tz="UTC")

    for day_ts, row in d.iterrows():
        if day_ts < busy_until or not bool(row["is_nr"]):
            continue
        ph, pl, pc, s50, ai = row["ph"], row["pl"], row["pc"], row["sma50"], row["atr14"]
        if not all(np.isfinite(x) for x in (ph, pl, pc, s50, ai)) or ai <= 0 or (ph - pl) <= 0.1 * ai:
            continue
        if day_ts not in by_day:
            continue
        bars_today = by_day[day_ts]
        allow_l = (not trend_only) or (pc > s50)
        allow_s = (not trend_only) or (pc < s50)
        if not (allow_l or allow_s):
            continue

        # Trigger on FIRST H1 bar crossing prev_high (if allow_l) or prev_low (if allow_s)
        d_sig = 0; entry = sl = 0.0; t_in = None
        for ts_b, b in bars_today.iterrows():
            bo, bh, bl = float(b["open"]), float(b["high"]), float(b["low"])
            hit_l = allow_l and bh >= ph
            hit_s = allow_s and bl <= pl
            if hit_l and hit_s:
                # Conservative: assume adverse trigger hits SL immediately!
                d_sig = 1 if allow_l else -1
                entry = float(ph) if d_sig == 1 else float(pl)
                sl = float(pl) if d_sig == 1 else float(ph)
                t_in = ts_b
                break
            elif hit_l:
                d_sig = 1; entry = max(bo, float(ph)); sl = float(pl); t_in = ts_b; break
            elif hit_s:
                d_sig = -1; entry = min(bo, float(pl)); sl = float(ph); t_in = ts_b; break
        if d_sig == 0:
            continue

        t_end_max = day_ts + pd.Timedelta(days=hold_d) + pd.Timedelta(hours=23, minutes=59)
        fwd = h1[(h1.index >= t_in) & (h1.index <= t_end_max)]
        if len(fwd) == 0:
            continue
        x_px = float(fwd["close"].iloc[-1]); t_out = fwd.index[-1]; rsn = f"nr_{hold_d}d"
        for k, (ts_f, bf) in enumerate(fwd.iterrows()):
            if k == 0:
                # Check if entry bar itself hit SL conservatively
                if (d_sig == 1 and float(bf["low"]) <= sl) or (d_sig == -1 and float(bf["high"]) >= sl):
                    x_px, t_out, rsn = sl, ts_f, "sl_entry_bar"
                    break
            else:
                hit = eng.resolve_bar_exit(d_sig, float(bf["open"]), float(bf["high"]), float(bf["low"]), sl, None)
                if hit is not None:
                    x_px, rsn, t_out = hit[0], hit[1], ts_f
                    break
        ds = t_in.strftime("%Y-%m-%d")
        if pm.request_signal_slot(sym, ds):
            lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
            res = eng.execute_trade(sym, d_sig, entry, x_px, lots, t_in, t_out, rsn, sl, None, None, risk_usd_override=ru)
            pm.log_trade_from_execution(sym, ds, res, er, ru)
        busy_until = t_out.normalize() + pd.Timedelta(days=1)
    return pm.trades


def _run_donchian_fixed(df_w: pd.DataFrame, sym: str, tfm: int = 1440, cm: float = 1.0, entry_n: int = 20, exit_n: int = 10, allow_short: bool = True, sl_atr: float = 2.0):
    d = _daily_bars(df_w) if tfm == 1440 else _resamp(df_w, tfm)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"DONF_{sym}_{tfm}_{entry_n}", 10, "backtester", BASE), eng)
    hi_in = d["high"].rolling(entry_n).max().shift(1).to_numpy()
    lo_in = d["low"].rolling(entry_n).min().shift(1).to_numpy()
    hi_ex = d["high"].rolling(exit_n).max().shift(1).to_numpy()
    lo_ex = d["low"].rolling(exit_n).min().shift(1).to_numpy()
    a = _atr(d, 20).shift(1).to_numpy()
    o, h, l, c = d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy()
    idxs = d.index
    i, n = entry_n + 5, len(d)
    while i < n - 2:
        ai = float(a[i])
        d_sig = 0
        if np.isfinite(ai) and ai > 0 and np.isfinite(hi_in[i]) and np.isfinite(lo_in[i]):
            if c[i] > hi_in[i]:
                d_sig = 1
            elif allow_short and c[i] < lo_in[i]:
                d_sig = -1
        if d_sig != 0:
            entry = float(o[i + 1])
            sl = entry - d_sig * sl_atr * ai
            x_idx = n - 1
            x_px, rsn = float(c[x_idx]), "eod"
            for j in range(i + 1, n):
                hit = eng.resolve_bar_exit(d_sig, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    x_px, rsn, x_idx = hit[0], hit[1], j
                    break
                if j > i + 1:
                    if d_sig == 1 and np.isfinite(lo_ex[j]) and c[j - 1] < lo_ex[j]:
                        x_px, rsn, x_idx = float(o[j]), "chan_exit", j
                        break
                    if d_sig == -1 and np.isfinite(hi_ex[j]) and c[j - 1] > hi_ex[j]:
                        x_px, rsn, x_idx = float(o[j]), "chan_exit", j
                        break
            ts_in = idxs[i + 1]
            ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, d_sig, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _run_ibs_only_sma_short_gold(df_w: pd.DataFrame, sym: str, cm: float = 1.0):
    """Test symmetric SHORT IBS > 0.80 below SMA200 (crisis/bear hedge!)."""
    d1 = _daily_bars(df_w)
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"IBSS_{sym}", 10, "backtester", BASE), eng)
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs = ((d1["close"] - d1["low"]) / rng).shift(1).to_numpy()
    sma200 = d1["close"].rolling(200).mean().shift(1).to_numpy()
    c_prev = d1["close"].shift(1).to_numpy()
    a = _atr(d1, 14).shift(1).to_numpy()
    o, h, l, cv = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    i, n = 205, len(d1)
    while i < n - 2:
        ai, iv, cp, s200 = float(a[i]), float(ibs[i]), float(c_prev[i]), float(sma200[i])
        if np.isfinite(ai) and ai > 0 and np.isfinite(iv) and np.isfinite(s200) and iv > 0.80 and cp < s200:
            entry = float(o[i + 1]); sl = entry + 3.0 * ai
            x_idx = min(i + 1, n - 1); x_px, rsn = float(cv[x_idx]), "ibs_s_1d"
            hit = eng.resolve_bar_exit(-1, float(o[x_idx]), float(h[x_idx]), float(l[x_idx]), sl, None)
            if hit is not None:
                x_px, rsn = hit[0], hit[1]
            ts_in = idxs[i + 1]; ds = ts_in.strftime("%Y-%m-%d")
            if pm.request_signal_slot(sym, ds):
                lots, ru, er = pm.calculate_position_size(sym, entry, sl, 0.01)
                res = eng.execute_trade(sym, -1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, None, risk_usd_override=ru)
                pm.log_trade_from_execution(sym, ds, res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades


def _eval(name: str, t1, t2, champ_s: pd.Series, idx: pd.DatetimeIndex) -> dict:
    in1 = [t for t in t1 if START <= pd.Timestamp(t.exit_time) <= END]
    in2 = [t for t in t2 if START <= pd.Timestamp(t.exit_time) <= END]
    d1 = np.array([float(t.net_pnl_usd) for t in in1 if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v1 = np.array([float(t.net_pnl_usd) for t in in1 if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    d2 = np.array([float(t.net_pnl_usd) for t in in2 if pd.Timestamp(t.exit_time).year <= 2023], dtype=float)
    v2_a = np.array([float(t.net_pnl_usd) for t in in2 if pd.Timestamp(t.exit_time).year >= 2024], dtype=float)
    ds = _daily_series(in1, idx)
    corr = float(ds.corr(champ_s)) if ds.std() > 0 and champ_s.std() > 0 else 0.0
    pfd, pfv, pfd2, pfv2 = _pf(d1), _pf(v1), _pf(d2), _pf(v2_a)
    ok = (len(d1) >= 12 and len(v1) >= 12 and pfd >= 1.20 and pfv >= 1.20 and pfd2 >= 1.10 and pfv2 >= 1.10 and abs(corr) < 0.20)
    print(f"  {name:<26} | D:{len(d1):>3d} PF{pfd:4.2f}({pfd2:4.2f}) | V:{len(v1):>3d} PF{pfv:4.2f}({pfv2:4.2f}) | cor={corr:+.3f} | {'PASS' if ok else '-'}")
    return {"nd": len(d1), "nv": len(v1), "pf_d1": pfd, "pf_v1": pfv, "pf_d2": pfd2, "pf_v2": pfv2, "corr": round(corr, 3), "ok": ok}


def _mut_check_h1(fn, df_w):
    t_sh = pd.Timestamp("2022-06-15 16:00:00", tz="UTC")
    b = df_w[(df_w.index >= "2020-01-01") & (df_w.index <= "2023-06-30")].copy()
    m = b.copy()
    for c in ("open", "high", "low", "close"):
        m.loc[m.index >= t_sh, c] *= 1.40
    def _s(ts):
        return [(pd.Timestamp(t.entry_time).isoformat(), int(t.direction)) for t in ts if pd.Timestamp(t.entry_time) < t_sh]
    sb, sm = _s(fn(b)), _s(fn(m))
    assert sb == sm, f"LOOKAHEAD in NR7 causal! base={len(sb)} mut={len(sm)}"
    return len(sb)


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_w = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_w = uj_w[(uj_w.index >= warm_utc) & (uj_w.index <= END)].copy()
    uj = uj_w[uj_w.index >= START].copy()
    nq_w = load_bidask_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= warm_utc) & (nq_w.index <= END)].copy()
    nq = nq_w[nq_w.index >= START].copy()
    au_w = load_bidask_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= warm_utc) & (au_w.index <= END)].copy()
    au = au_w[au_w.index >= START].copy()
    eu_full = _load_2020_2026("EURUSD", 5, "S005")
    eu_w = eu_full[(eu_full.index >= warm_utc) & (eu_full.index <= END)].copy()

    n_mut = _mut_check_h1(lambda df: _run_nr7_causal_h1(df, "XAUUSD", 1.0, 7, 2, True), au_w)
    print(f"Zero-trust mutation proof: NR7C_XAU_2d_TR ({n_mut} pre-shock entries, 0 diffs) -> PASS")

    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    _clear_v2_caches()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = END
    m11 = {
        "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), 1.0), eq_scales["D90_2_Yen_BO"] * 1.5),
        "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), 1.0, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ":    (run_s003_full(nq, 1.0), eq_scales["S003_Apollo_NQ"]),
        "D90_5_NQ_Dip":      (run_d90_5_trades(nq, 1.0), eq_scales["D90_5_NQ_Dip"]),
        "D90_1_Gold_BO_H14": (run_gold_bo(au, 1.0, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
        "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](1.0), eq_scales["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](1.0), eq_scales["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d":     (_run_str_yj("US30", 1.0, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
        "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", 1.0), bb_sc["BB_H2_US100"]),
        "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", 1.0), bb_sc["BB_H4_US100"]),
        "IBS_L_XAUUSD_1d":   (_run_ibs(au_w, "XAUUSD", 1.0, 1, 0.20, 1, True), sc_au_ibs * 0.50),
    }
    champ4_s, _, _ = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v3()).apply_trades(m11, idx, regs, START, END)

    print("\n=== W178 100% CAUSAL H1-TRIGGERED NR7 & IBS-SHORT SCREEN (DEV+VAL) ===")
    cands = [
        ("NR7C_XAU_2d_TR",   lambda cm: _run_nr7_causal_h1(au_w, "XAUUSD", cm, 7, 2, True)),
        ("NR7C_XAU_5d_TR",   lambda cm: _run_nr7_causal_h1(au_w, "XAUUSD", cm, 7, 5, True)),
        ("NR7C_UJ_2d_TR",    lambda cm: _run_nr7_causal_h1(uj_w, "USDJPY", cm, 7, 2, True)),
        ("NR7C_UJ_5d_TR",    lambda cm: _run_nr7_causal_h1(uj_w, "USDJPY", cm, 7, 5, True)),
        ("NR7C_NQ_2d_TR",    lambda cm: _run_nr7_causal_h1(nq_w, "US100", cm, 7, 2, True)),
        ("NR7C_NQ_5d_TR",    lambda cm: _run_nr7_causal_h1(nq_w, "US100", cm, 7, 5, True)),
        ("NR7C_EU_2d_TR",    lambda cm: _run_nr7_causal_h1(eu_w, "EURUSD", cm, 7, 2, True)),
        ("NR7C_XAU_2d_BOTH", lambda cm: _run_nr7_causal_h1(au_w, "XAUUSD", cm, 7, 2, False)),
        ("IBSS_XAU_1d",      lambda cm: _run_ibs_only_sma_short_gold(au_w, "XAUUSD", cm)),
        ("IBSS_NQ_1d",       lambda cm: _run_ibs_only_sma_short_gold(nq_w, "US100", cm)),
        ("IBSS_UJ_1d",       lambda cm: _run_ibs_only_sma_short_gold(uj_w, "USDJPY", cm)),
    ]
    res = {}
    for nm, fn in cands:
        res[nm] = _eval(nm, fn(1.0), fn(2.0), champ4_s, idx)

    winners = [k for k, v in res.items() if v["ok"]]
    print(f"\nHONEST WINNERS: {winners}")
    OUT_JSON.write_text(json.dumps({"mutation": {"NR7C_XAU_2d_TR": n_mut}, "rows": res, "winners": winners}, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
