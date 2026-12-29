"""WAVE 46: Push #4 NY OpenMom (Calmar 3.32, PF 2.88, WR 70%) and #5 Nasdaq Dip (PF 1.69, Ret +12%) on 2021-2026 (1x costs).

Strict HOLDOUT (2018-2020) is NEVER loaded.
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

STARTING_EQ = 10000.0
OUT_JSON = REPO_ROOT / "reports" / "w46_push_openmom_dip_vid.json"


def _sp(arr, i: int) -> float | None:
    if arr is None:
        return None
    v = arr[i]
    return float(v) if np.isfinite(v) and v > 0 else None


def _summ(label: str, tr: list, ref: pd.DataFrame) -> dict:
    yrs = (ref.index.max() - ref.index.min()).days / 365.25
    days = pd.date_range(ref.index.min().normalize(), ref.index.max().normalize(), freq="D", tz="UTC")
    s = pd.Series(0.0, index=days)
    for t in tr:
        d = pd.Timestamp(t.exit_time).tz_convert("UTC").normalize()
        if d in s.index:
            s.loc[d] += float(t.net_pnl_usd)
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max()) / STARTING_EQ * 100.0
    ret = float(s.sum()) / STARTING_EQ * 100.0
    cal = (ret / yrs) / dd if dd > 0 else 0.0
    pnls = np.array([float(t.net_pnl_usd) for t in tr], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    ms = s.resample("ME").sum()
    return {
        "label": label,
        "tr_yr": round(len(tr) / yrs, 1),
        "ret_pct": round(ret, 2),
        "dd_pct": round(dd, 2),
        "calmar": round(cal, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "gr_mo": round(float((ms > 0).mean() * 100), 1),
    }


def run_nyom(or_mins: int, z_lo: float, z_hi: float, body_min: float, sl_m: float, tp_r: float | None, gap_align: bool = False) -> dict:
    df = load_video_bars("US100", 5)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM46", 10, "backtester", STARTING_EQ), eng)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    hist_or: list[float] = []
    day_ranges: list[float] = []
    prev_close: float | None = None
    for d, g in ny.groupby("day", sort=True):
        sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
        if len(sess) < 20:
            continue
        op = sess[(sess["mod"] >= 9 * 60 + 30) & (sess["mod"] < 9 * 60 + 30 + or_mins)]
        rest = sess[(sess["mod"] >= 9 * 60 + 30 + or_mins) & (sess["mod"] <= 15 * 60 + 55)]
        rth_rng = float(sess["high"].max() - sess["low"].min())
        if len(op) >= max(2, or_mins // 5 - 1):
            op_o = float(op["open"].iloc[0])
            op_c = float(op["close"].iloc[-1])
            op_r = float(op["high"].max() - op["low"].min())
            mv = op_c - op_o
            body = abs(mv) / op_r if op_r > 0 else 0.0
            if len(hist_or) >= 20 and len(day_ranges) >= 14 and len(rest) >= 10:
                sd_or = float(np.std(hist_or[-20:], ddof=1))
                atr_d = float(np.mean(day_ranges[-14:]))
                z = abs(mv) / sd_or if sd_or > 0 else 0.0
                gap_ok = True
                if gap_align and prev_close is not None:
                    gap_ok = (op_o - prev_close) * mv >= 0
                if gap_ok and body >= body_min and z_lo <= z <= z_hi and atr_d > 0:
                    dr = 1 if mv > 0 else -1
                    entry = float(rest["open"].iloc[0])
                    sl = entry - dr * sl_m * atr_d
                    tp = (entry + dr * tp_r * sl_m * atr_d) if tp_r else None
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
        prev_close = float(sess["close"].iloc[-1])
        day_ranges.append(rth_rng)
    return _summ(f"NYOM_{or_mins}m_z{z_lo}_{z_hi}_b{body_min}_sl{sl_m}_tp{tp_r}_{'gap' if gap_align else 'all'}", pm.trades, df)


def run_dip(drop_atr: float, hold_d: int, ema_n: int, sl_m: float = 3.0) -> dict:
    df = load_video_bars("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("DIP46", 11, "backtester", STARTING_EQ), eng)
    a14 = _atr(df, 14).shift(1).to_numpy()
    drop1 = (df["close"].shift(1) - df["close"].shift(2)).to_numpy()
    ema = df["close"].ewm(span=ema_n, adjust=False).mean().shift(1).to_numpy() if ema_n > 0 else None
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 25, len(df)
    while i < n - hold_d - 1:
        ok_e = ema is None or (np.isfinite(ema[i]) and closes[i - 1] > float(ema[i]))
        if ok_e and np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(drop1[i]) and drop1[i] <= -drop_atr * a14[i]:
            entry = float(opens[i])
            sl = entry - sl_m * float(a14[i])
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
    return _summ(f"DIP_d{drop_atr}_h{hold_d}_e{ema_n}_sl{sl_m}", pm.trades, df)


def main() -> None:
    rows = [
        run_nyom(20, 1.5, 2.8, 0.65, 0.50, None, False),
        run_nyom(20, 1.5, 2.8, 0.70, 0.50, None, False),
        run_nyom(20, 1.4, 2.8, 0.70, 0.60, None, False),
        run_nyom(30, 1.4, 2.8, 0.65, 0.60, None, False),
        run_nyom(30, 1.5, 3.0, 0.70, 0.60, None, False),
        run_nyom(20, 1.5, 3.0, 0.65, 0.60, None, True),
        run_nyom(20, 1.4, 2.8, 0.70, 0.60, 2.5, False),
        run_nyom(30, 1.4, 3.0, 0.70, 0.60, 2.5, False),
        run_dip(0.7, 6, 0, 3.0),
        run_dip(0.8, 6, 0, 3.5),
        run_dip(0.9, 6, 0, 3.5),
        run_dip(0.7, 6, 200, 3.5),
        run_dip(0.8, 6, 200, 3.5),
    ]
    print(f"{'Label':<34} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'GrMo%':>5}")
    for r in rows:
        print(f"{r['label']:<34} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.2f} {r['dd_pct']:>5.2f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['gr_mo']:>5.1f}")
    OUT_JSON.write_text(json.dumps({"period": "2021-01-01..2026-07-16", "rows": rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
