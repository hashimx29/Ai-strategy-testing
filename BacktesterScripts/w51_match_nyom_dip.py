"""WAVE 51: Match #4 NY OpenMom (Calmar 3.32 [2.99-3.65], PF 2.88, WR 70%, Tr/Yr 37, W/L 1.26) & #5 Nasdaq Dip (PF 1.69, Ret +12%, Tr/Yr 22).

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
OUT_JSON = REPO_ROOT / "reports" / "w51_match_nyom_dip.json"


def _metrics(label: str, tr: list, ref: pd.DataFrame) -> dict:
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
    mid = pd.Timestamp("2024-01-01", tz="UTC")
    return {
        "label": label,
        "tr_yr": round(len(tr) / yrs, 1),
        "ret_pct": round(ret, 2),
        "dd_pct": round(dd, 2),
        "calmar": round(cal, 2),
        "pf": round(float(wins.sum()) / float(-losses.sum()), 2) if len(losses) and losses.sum() < 0 else 99.9,
        "wr": round(float((pnls > 0).mean() * 100) if len(pnls) else 0.0, 1),
        "wl": round(float(wins.mean() / (-losses.mean())), 2) if len(wins) and len(losses) else 0.0,
        "h1_ret": round(float(s[s.index < mid].sum()) / STARTING_EQ * 100.0, 1),
        "h2_ret": round(float(s[s.index >= mid].sum()) / STARTING_EQ * 100.0, 1),
    }


def _prep_us100() -> list[dict]:
    df = load_video_bars("US100", 5)
    ny = df.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["day"] = ny.index.normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute
    recs = []
    hist_or: dict[int, list[float]] = {m: [] for m in (15, 20, 30, 45, 60)}
    day_rngs: list[float] = []
    prev_c = None
    prev_rets: list[float] = []
    for d, g in ny.groupby("day", sort=True):
        sess = g[(g["mod"] >= 9 * 60 + 30) & (g["mod"] < 16 * 60)]
        if len(sess) < 20:
            continue
        rth_rng = float(sess["high"].max() - sess["low"].min())
        rec = {"d": d, "sess": sess, "prev_c": prev_c, "atr_d": float(np.mean(day_rngs[-14:])) if len(day_rngs) >= 14 else 0.0, "or": {}, "trend": float(np.mean(prev_rets[-5:])) if len(prev_rets) >= 5 else 0.0}
        for m in (15, 20, 30, 45, 60):
            op = sess[(sess["mod"] >= 9 * 60 + 30) & (sess["mod"] < 9 * 60 + 30 + m)]
            rest = sess[(sess["mod"] >= 9 * 60 + 30 + m) & (sess["mod"] <= 15 * 60 + 55)]
            if len(op) >= max(2, m // 5 - 1) and len(rest) >= 10:
                mv = float(op["close"].iloc[-1]) - float(op["open"].iloc[0])
                op_r = float(op["high"].max() - op["low"].min())
                sd = float(np.std(hist_or[m][-20:], ddof=1)) if len(hist_or[m]) >= 20 else 0.0
                rec["or"][m] = (mv, mv / sd if sd > 0 else 0.0, abs(mv) / op_r if op_r > 0 else 0.0, op_r, rest)
                hist_or[m].append(abs(mv))
        if prev_c is not None and prev_c > 0:
            prev_rets.append((float(sess["close"].iloc[-1]) - prev_c) / prev_c)
        prev_c = float(sess["close"].iloc[-1])
        day_rngs.append(rth_rng)
        recs.append(rec)
    return recs, df


def test_nyom(recs, ref, m: int, z_lo: float, z_hi: float, bmin: float, sl_m: float, tp_r: float | None, gap_on: bool, max_ext_atr: float, mom_align: bool = False) -> dict:
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=False)
    pm = PositionManager(PositionManagerConfig("NYOM51", 10, "backtester", STARTING_EQ), eng)
    for rec in recs:
        if m not in rec["or"] or rec["atr_d"] <= 0:
            continue
        mv, z_s, body, op_r, rest = rec["or"][m]
        z = abs(z_s)
        if not (z_lo <= z <= z_hi and body >= bmin):
            continue
        if max_ext_atr > 0 and (op_r / rec["atr_d"]) > max_ext_atr:
            continue
        op_o = float(rec["sess"]["open"].iloc[0])
        if gap_on and rec["prev_c"] is not None and (op_o - rec["prev_c"]) * mv < 0:
            continue
        if mom_align and rec["trend"] * mv < 0:
            continue
        dr = 1 if mv > 0 else -1
        entry = float(rest["open"].iloc[0])
        sl = entry - dr * sl_m * rec["atr_d"]
        tp = (entry + dr * tp_r * sl_m * rec["atr_d"]) if tp_r else None
        t_in = rest.index[0].tz_convert("UTC")
        x_px, t_out, rsn = float(rest["close"].iloc[-1]), rest.index[-1].tz_convert("UTC"), "eod_flat"
        for ts2, r2 in rest.iterrows():
            hit = eng.resolve_bar_exit(dr, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl, tp)
            if hit is not None:
                x_px, rsn = hit
                t_out = ts2.tz_convert("UTC")
                break
        sp_v = float(rest["spread"].iloc[0]) if "spread" in rest.columns and np.isfinite(rest["spread"].iloc[0]) else None
        if pm.request_signal_slot("US100", rec["d"].strftime("%Y-%m-%d")):
            lots, ru, er = pm.calculate_position_size("US100", entry, sl, 0.01)
            res = eng.execute_trade("US100", dr, entry, x_px, lots, t_in, t_out, rsn, sl, tp, sp_v, risk_usd_override=ru)
            pm.log_trade_from_execution("US100", rec["d"].strftime("%Y-%m-%d"), res, er, ru)
    return _metrics(f"N_{m}m_z{z_lo}-{z_hi}_b{bmin}_sl{sl_m}_e{max_ext_atr}_{'g' if gap_on else ''}{'m' if mom_align else ''}", pm.trades, ref)


def test_dip(drop_atr: float, hold_d: int, sl_m: float, drop_days: int = 1) -> dict:
    df = load_video_bars("US100", 1440)
    eng = ExecutionEngine(cost_multiplier=1.0, include_swap=True)
    pm = PositionManager(PositionManagerConfig("DIP51", 11, "backtester", STARTING_EQ), eng)
    a14 = _atr(df, 14).shift(1).to_numpy()
    drop = (df["close"].shift(1) - df["close"].shift(1 + drop_days)).to_numpy()
    opens, highs, lows, closes = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    idxs = df.index
    i, n = 25, len(df)
    while i < n - hold_d - 1:
        if np.isfinite(a14[i]) and a14[i] > 0 and np.isfinite(drop[i]) and drop[i] <= -drop_atr * a14[i]:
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
                sp_v = float(sp[i]) if sp is not None and np.isfinite(sp[i]) and sp[i] > 0 else None
                res = eng.execute_trade("US100", 1, entry, x_px, lots, idxs[i], idxs[x_idx], rsn, sl, None, sp_v, risk_usd_override=ru)
                pm.log_trade_from_execution("US100", idxs[i].strftime("%Y-%m-%d"), res, er, ru)
            i = x_idx + 1
        else:
            i += 1
    return _metrics(f"DIP_{drop_days}d_{drop_atr}_h{hold_d}_sl{sl_m}", pm.trades, df)


def main() -> None:
    recs, ref = _prep_us100()
    ny_rows = []
    for m, zlo, zhi, bm, slm, ex, gap, ma in [
        (15, 1.5, 2.8, 0.65, 0.60, 0.60, False, False),
        (15, 1.6, 2.8, 0.70, 0.60, 0.60, True,  False),
        (15, 1.5, 3.0, 0.70, 0.75, 0.55, False, True),
        (20, 1.5, 2.8, 0.65, 0.60, 0.60, True,  False),
        (20, 1.5, 3.0, 0.70, 0.60, 0.60, False, True),
        (20, 1.5, 3.0, 0.65, 0.60, 0.65, True,  True),
        (20, 1.4, 2.8, 0.65, 0.75, 0.60, True,  True),
        (20, 1.6, 3.0, 0.60, 0.50, 0.60, True,  False),
        (20, 1.6, 3.0, 0.65, 0.50, 0.60, False, True),
        (30, 1.5, 3.0, 0.65, 0.60, 0.65, True,  True),
        (30, 1.5, 3.0, 0.70, 0.75, 0.65, True,  False),
        (20, 1.5, 2.8, 0.75, 0.60, 0.55, False, False),
    ]:
        ny_rows.append(test_nyom(recs, ref, m, zlo, zhi, bm, slm, None, gap, ex, ma))

    dip_rows = [
        test_dip(0.9, 6, 3.5, 1),
        test_dip(0.9, 6, 4.0, 1),
        test_dip(1.0, 6, 4.0, 1),
        test_dip(1.5, 6, 4.0, 2),
        test_dip(1.8, 6, 4.0, 2),
        test_dip(1.6, 5, 4.0, 2),
    ]

    print("=== NY OPENMOM (target Cal 3.32 [2.99-3.65], PF 2.88, WR 70%, Tr/Yr 37) ===")
    print(f"{'Label':<38} {'Tr/Yr':>5} {'Ret%':>7} {'DD%':>5} {'Cal':>5} {'PF':>5} {'WR%':>5} {'W/L':>5} {'H1/H2':>11}")
    for r in sorted(ny_rows, key=lambda x: -x["calmar"])[:10]:
        hit = " <= MATCH" if abs(r["calmar"] - 3.32) <= 0.332 else ""
        print(f"{r['label']:<38} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")

    print("\n=== NASDAQ DIP (target PF 1.69, Ret +12%, Tr/Yr 22) ===")
    for r in sorted(dip_rows, key=lambda x: abs(x["pf"] - 1.69)):
        hit = " <= MATCH" if abs(r["pf"] - 1.69) <= 0.169 else ""
        print(f"{r['label']:<38} {r['tr_yr']:>5.1f} {r['ret_pct']:>+7.1f} {r['dd_pct']:>5.1f} {r['calmar']:>5.2f} {r['pf']:>5.2f} {r['wr']:>5.1f} {r['wl']:>5.2f} {r['h1_ret']:>+5.0f}/{r['h2_ret']:>+5.0f}{hit}")

    OUT_JSON.write_text(json.dumps({"nyom": ny_rows, "dip": dip_rows}, indent=2))
    print(f"SAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
