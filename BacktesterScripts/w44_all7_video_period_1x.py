"""WAVE 44: Full 7-Strategy Day 90 Book on EXACT Video Period (2021-01-01 .. 2026-07-16) at 1x Normal Costs.

Strict HOLDOUT (2018-01-01 .. 2020-12-31) is NEVER loaded (enforced by day90_replication_loader).
Tests every strategy side-by-side against Day 90 video metrics (Tr/Yr, Ret%, PF, MaxDD%, WR%, W/L, Hold).
Also reports GROSS PF/WR so friction vs signal edge is 100% transparent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from BacktesterScripts.day90_replication_loader import load_video_bars
from BacktesterScripts.retweak_frame_grounded_day90 import _atr
from BacktesterScripts.w43b_fr_video_sweep import run_fr

STARTING_EQ = 10000.0
OUT_JSON = REPO_ROOT / "reports" / "w44_all7_video_period_1x.json"


def _summarize(label: str, tr: list, df_ref: pd.DataFrame) -> dict:
    yrs = (df_ref.index.max() - df_ref.index.min()).days / 365.25
    days = pd.date_range(df_ref.index.min().normalize(), df_ref.index.max().normalize(), freq="D", tz="UTC")
    s = pd.Series(0.0, index=days)
    for t in tr:
        d = pd.Timestamp(t.exit_time).tz_convert("UTC").normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    pnls = np.array([float(t.net_pnl_usd) for t in tr], dtype=float)
    gpnls = np.array([float(t.gross_pnl_usd) for t in tr], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    gw, gl = gpnls[gpnls > 0], gpnls[gpnls <= 0]
    ms = s.resample("ME").sum()
    return {
        "label": label,
        "n": len(tr),
        "tr_yr": round(len(tr) / yrs, 1),
        "ret_pct": round(float(pnls.sum()) / STARTING_EQ * 100.0, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "g_pf": round(float(gw.sum()) / float(-gl.sum()), 2) if len(gl) and gl.sum() < 0 else 99.9,
        "dd_pct": round(dd, 2),
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "gr_mo": round(float((ms > 0).mean() * 100), 1),
        "_daily": s,
    }


def _sp(arr, i: int) -> float | None:
    if arr is None:
        return None
    v = arr[i]
    return float(v) if np.isfinite(v) and v > 0 else None


def run_bo(sym: str, sid: int, tfs: tuple[int, ...], k_band: float, sl_m: float, hold_h: int, trail_m30: bool, ema_n: int = 0) -> tuple[list, pd.DataFrame]:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig(f"BO_{sym}", sid, "backtester", STARTING_EQ, max_trades_per_day_per_pair=6), eng)
    risk = 0.01 / len(tfs)
    ref_df = None
    for tf in tfs:
        df = load_video_bars(sym, tf)
        if ref_df is None:
            ref_df = df
        a = _atr(df, 20).shift(1).to_numpy()
        mid = df["close"].rolling(20).mean().shift(1).to_numpy()
        ub = mid + k_band * a
        ema = df["close"].ewm(span=ema_n, adjust=False).mean().shift(1).to_numpy() if ema_n > 0 else None
        opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        sp = df["spread"].to_numpy() if "spread" in df.columns else None
        idxs = df.index
        max_bars = max(4, int(round(hold_h * 60 / tf)))
        i, n = max(45, ema_n + 5), len(df)
        while i < n - 2:
            ai, u = float(a[i]), float(ub[i])
            ok_e = ema is None or (np.isfinite(ema[i]) and closes[i] > float(ema[i]))
            if ok_e and np.isfinite(ai) and ai > 0 and np.isfinite(u) and closes[i] > u and closes[i - 1] <= ub[i - 1]:
                entry = float(opens[i + 1])
                sl = entry - sl_m * ai
                cur_sl, peak = sl, entry
                x_idx = min(i + max_bars, n - 1)
                x_px, rsn = float(closes[x_idx]), "time_exit"
                for j in range(i + 1, min(i + max_bars + 1, n)):
                    hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), cur_sl, None)
                    if hit is not None:
                        x_px, rsn = hit
                        x_idx = j
                        break
                    if trail_m30 and tf == 30:
                        peak = max(peak, float(highs[j]))
                        cur_sl = max(cur_sl, peak - 2.0 * ai)
                ts_in = idxs[i + 1]
                if pm.request_signal_slot(f"{sym}_{tf}", ts_in.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size(sym, entry, sl, risk)
                    res = eng.execute_trade(sym, 1, entry, x_px, lots, ts_in, idxs[x_idx], rsn, sl, None, _sp(sp, i + 1), risk_usd_override=ru)
                    pm.log_trade_from_execution(f"{sym}_{tf}", ts_in.strftime("%Y-%m-%d"), res, er, ru)
                i = x_idx + 1
            else:
                i += 1
    return pm.trades, ref_df


def run_london_bo(buf_rng: float = 0.15, tp_r: float | None = 2.0) -> tuple[list, pd.DataFrame]:
    df = load_video_bars("USDJPY", 15)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("LonBO_UJ", 9, "backtester", STARTING_EQ), eng)
    loc = df.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 8 * 60)]
        lon = g[(g["mod"] >= 8 * 60) & (g["mod"] < 16 * 60)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        if not (0.10 <= rng <= 1.20):
            continue
        trig = hi + buf_rng * rng
        sl_px = lo
        tp_px = (trig + tp_r * (trig - sl_px)) if tp_r else None
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                entry = max(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                x_px, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod_1600"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = eng.resolve_bar_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl_px, tp_px)
                    if hit is not None and ts2 > ts_l:
                        x_px, rsn = hit
                        t_out = ts2.tz_convert("UTC")
                        break
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                if pm.request_signal_slot("USDJPY", d.strftime("%Y-%m-%d")):
                    lots, ru, er = pm.calculate_position_size("USDJPY", entry, sl_px, 0.01)
                    res = eng.execute_trade("USDJPY", 1, entry, x_px, lots, t_in, t_out, rsn, sl_px, tp_px, sp_v, risk_usd_override=ru)
                    pm.log_trade_from_execution("USDJPY", d.strftime("%Y-%m-%d"), res, er, ru)
                break
    return pm.trades, df


def run_ny_open_mom(or_mins: int = 20, z_lo: float = 1.5, z_hi: float = 2.8, sl_atr_m: float = 0.50, tp_r: float | None = 2.0) -> tuple[list, pd.DataFrame]:
    df = load_video_bars("US100", 5)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM_US100", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    hist_or: list[float] = []
    day_ranges: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
        if len(sess) < 20:
            continue
        op = sess[(sess["mod"] >= 9 * 60 + 30) & (sess["mod"] < 9 * 60 + 30 + or_mins)]
        rest = sess[(sess["mod"] >= 9 * 60 + 30 + or_mins) & (sess["mod"] <= 15 * 60 + 55)]
        rth_rng = float(sess["high"].max() - sess["low"].min())
        if len(op) >= max(2, or_mins // 5 - 1):
            mv = float(op["close"].iloc[-1]) - float(op["open"].iloc[0])
            if len(hist_or) >= 20 and len(day_ranges) >= 14 and len(rest) >= 10:
                sd_or = float(np.std(hist_or[-20:], ddof=1))
                atr_d = float(np.mean(day_ranges[-14:]))
                z = abs(mv) / sd_or if sd_or > 0 else 0.0
                if z_lo <= z <= z_hi and atr_d > 0:
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    sl = entry - dr * sl_atr_m * atr_d
                    tp = (entry + dr * tp_r * sl_atr_m * atr_d) if tp_r else None
                    t_in = rest.index[0].tz_convert("UTC")
                    x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod_flat"
                    for ts2, r2 in rest.iterrows():
                        hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl, tp)
                        if hit is not None:
                            x_px, rsn = hit
                            t_out = ts2.tz_convert("UTC")
                            break
                    sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
                    if pm.request_signal_slot("US100", d.strftime("%Y-%m-%d")):
                        lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                        res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, tp, sp_v, risk_usd_override=ru)
                        pm.log_trade_from_execution("US100", d.strftime("%Y-%m-%d"), res, er, ru)
            hist_or.append(abs(mv))
        day_ranges.append(rth_rng)
    return pm.trades, df


def run_nasdaq_dip(drop1_atr: float = 0.9, hold_d: int = 6, ema_n: int = 200) -> tuple[list, pd.DataFrame]:
    df = load_video_bars("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("NasdaqDip", 11, "backtester", STARTING_EQ), eng)
    a14 = _atr(df, 14).shift(1).to_numpy()
    drop1 = (df["close"].shift(1) - df["close"].shift(2)).to_numpy()
    ema = df["close"].ewm(span=ema_n, adjust=False).mean().shift(1).to_numpy() if ema_n > 0 else None
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 25, len(df)
    while i < n - hold_d - 1:
        ok_e = ema is None or (np.isfinite(ema[i]) and closes[i - 1] > float(ema[i]))
        if ok_e and np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(drop1[i]) and drop1[i] <= -drop1_atr * a14[i]:
            entry = float(opens[i])
            sl = entry - 3.0 * float(a14[i])
            x_idx = min(i + hold_d, n - 1)
            x_px, rsn = float(closes[x_idx]), f"time_{hold_d}d"
            for j in range(i, min(i + hold_d + 1, n)):
                hit = eng.resolve_bar_exit(1, float(opens[j]), float(highs[j]), float(lows[j]), sl, None)
                if hit is not None:
                    x_px, rsn = hit
                    x_idx = j
                    break
            if pm.request_signal_slot("US100", idxs[i].strftime("%Y-%m-%d")):
                lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
                res = eng.execute_trade("US100", 1, entry, x_px, lots, idxs[i], idxs[x_idx], rsn, sl, None, _sp(sp, i), risk_usd_override=ru)
                pm.log_trade_from_execution("US100", idxs[i].strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return pm.trades, df


def main() -> None:
    results = {}
    for lbl, fn in (
        ("1_Gold_BO_k28_h48_e0", lambda: run_bo("XAUUSD", 7, (30, 60, 240), 2.8, 2.5, 48, True, 0)),
        ("1_Gold_BO_k25_h36_e0", lambda: run_bo("XAUUSD", 7, (30, 60, 240), 2.5, 2.5, 36, True, 0)),
        ("1_Gold_BO_k28_h72_e100", lambda: run_bo("XAUUSD", 7, (30, 60, 240), 2.8, 2.5, 72, True, 100)),
        ("2_Yen_BO_k25_sl25_h43", lambda: run_bo("USDJPY", 8, (60,), 2.5, 2.5, 43, False, 0)),
        ("2_Yen_BO_k28_sl25_h43", lambda: run_bo("USDJPY", 8, (60,), 2.8, 2.5, 43, False, 0)),
        ("3_London_BO_buf015_eod", lambda: run_london_bo(0.15, None)),
        ("3_London_BO_buf015_2R", lambda: run_london_bo(0.15, 2.0)),
        ("3_London_BO_buf010_2R", lambda: run_london_bo(0.10, 2.0)),
        ("4_NY_OM_20m_z15_28_2R", lambda: run_ny_open_mom(20, 1.5, 2.8, 0.50, 2.0)),
        ("4_NY_OM_20m_z18_30_eod", lambda: run_ny_open_mom(20, 1.8, 3.0, 0.50, None)),
        ("4_NY_OM_30m_z16_28_eod", lambda: run_ny_open_mom(30, 1.6, 2.8, 0.50, None)),
        ("5_Dip_1d_09_h6_e200", lambda: run_nasdaq_dip(0.9, 6, 200)),
        ("5_Dip_1d_08_h6_e0", lambda: run_nasdaq_dip(0.8, 6, 0)),
        ("5_Dip_1d_10_h6_e0", lambda: run_nasdaq_dip(1.0, 6, 0)),
    ):
        tr, ref = fn()
        r = _summarize(lbl, tr, ref)
        r.pop("_daily")
        results[lbl] = r
        print(f"{lbl:<25} Tr/Yr={r['tr_yr']:>5.1f} Ret={r['ret_pct']:>+7.2f}% PF={r['pf']:.2f} (g{r['g_pf']:.2f}) DD={r['dd_pct']:>5.2f}% WR={r['wr']:>4.1f}% W/L={r['wl']:.2f} GrMo={r['gr_mo']:>4.1f}%")

    # Add best Front-Runners from w43c
    fr_xau = run_fr("XAUUSD", 12, 4, 2, 0.25, 5.0, 0.80, 0.45, 0.80, 168)
    fr_uj = run_fr("USDJPY", 13, 5, 3, 0.25, 5.0, 0.80, 0.45, 0.80, 168)
    results["6_Gold_FR_p42_sl5_a08"] = fr_xau
    results["7_Yen_FR_p53_sl5_a08"] = fr_uj
    print(f"{'6_Gold_FR_p42_sl5_a08':<25} Tr/Yr={fr_xau['tr_yr']:>5.1f} Ret={fr_xau['ret_pct']:>+7.2f}% PF={fr_xau['pf']:.2f} (g{fr_xau['g_pf']:.2f}) DD={fr_xau['dd_pct']:>5.2f}% WR={fr_xau['wr']:>4.1f}% W/L={fr_xau['wl']:.2f}")
    print(f"{'7_Yen_FR_p53_sl5_a08':<25} Tr/Yr={fr_uj['tr_yr']:>5.1f} Ret={fr_uj['ret_pct']:>+7.2f}% PF={fr_uj['pf']:.2f} (g{fr_uj['g_pf']:.2f}) DD={fr_uj['dd_pct']:>5.2f}% WR={fr_uj['wr']:>4.1f}% W/L={fr_uj['wl']:.2f}")

    OUT_JSON.write_text(json.dumps({"period": "2021-01-01..2026-07-16", "holdout_sealed": "2018-2020", "results": results}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
