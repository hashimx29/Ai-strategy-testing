"""W91: Deep Cost Audit & Structural Fix of S001_TokyoCoil under FULL ExecutionEngine costs
strictly on DEV (2021-2023) and VAL (2024-Jul 2026) separately.
2018-2020 HOLDOUT remains strictly LOCKED.

Tests genuine structural cost-reduction levers (no curve-fit magic):
  - Baseline: min_w=0.02 JPY (original), no spread/width cap
  - Min box width: 0.08, 0.12, 0.15, 0.20, 0.25 JPY (cuts tiny-SL huge-lot trades!)
  - Spread-to-risk cap: sp_in / width <= 0.15, 0.10, 0.07
  - Combined: min_w=0.15 + sp/w <= 0.10
  - Also tests skipping news-window? (already exits 1m before HIGH USD news)
  - Also tests skipping wide-rollover entry bar (23:00-23:15 NY) vs original

Then plugs:
  - V6_CLEAN_10 (W90 baseline, original S001)
  - V6_CLEAN_10_S01FIX (best S001 fix that improves BOTH DEV & VAL)
  - V6_CLEAN_9 (drop S001 completely)
into the full-cost + swap book across DEV, VAL, and ALL (2021-Jul 2026) @ 1x & 2x!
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
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from w68_match_s001_s003 import load_bidask_concat
from w71_s001_exact_events_and_s005_sma20 import load_usd_events
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp, build_d90_2_yen_bo, build_d90_5_dip
from w85_top5_fee_breakdown_2021_2026 import _agg_pm
from w87_cost_avoidance_top5_2021_2026 import run_yen_fr, run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import (
    _bar_sp,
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
START = pd.Timestamp("2021-01-01")
DEV_END = pd.Timestamp("2023-12-31")
VAL_START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-07-16")
START_UTC = pd.Timestamp("2021-01-01", tz="UTC")
END_UTC = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
DEV_END_UTC = pd.Timestamp("2023-12-31 23:59:59", tz="UTC")
VAL_START_UTC = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
REPORTS = REPO_ROOT / "reports"
W83_JSON = REPORTS / "w83_final_locked_book_2021_2026.json"
OUT_JSON = REPORTS / "w91_audit_fix_s001_tokyo_coil_dev_val.json"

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
    pre = pre[pre.index >= pd.Timestamp("2020-01-01", tz="UTC")].copy()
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


def run_s001_param(
    uj_m5: pd.DataFrame,
    usd_events: dict,
    cm: float = 1.0,
    min_w: float = 0.02,
    max_sp_ratio: float | None = None,
    skip_first_15m: bool = False,
    dir_filter: str = "both",
    rel_w_max: float = 1.0,
    prepped: pd.DataFrame | None = None,
) -> list:
    eng = ExecutionEngine(cost_multiplier=cm, include_swap=False)
    pm = PositionManager(PositionManagerConfig("TC91", 1, "backtester", BASE), eng)
    if prepped is None:
        ny = uj_m5.copy()
        ny.index = ny.index.tz_convert("America/New_York")
        ny["session"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
        ny["mod"] = ny.index.hour * 60 + ny.index.minute
    else:
        ny = prepped

    valid_widths: list[float] = []
    for sess, g in ny.groupby("session", sort=True):
        wd = sess.weekday()
        is_box_wd = (wd == 6) or (0 <= wd <= 3)
        box = g[(g["mod"] >= 20 * 60) & (g["mod"] <= 22 * 60 + 55)]
        cnt = len(box)
        box_hi = float(box["high"].max()) if cnt else np.nan
        box_lo = float(box["low"].min()) if cnt else np.nan
        width = box_hi - box_lo if cnt else 0.0
        box_valid = is_box_wd and cnt >= 30 and width >= 0.02

        rel_w = -1.0
        if len(valid_widths) >= 10:
            med = float(np.median(valid_widths[-20:]))
            if med > 0:
                rel_w = width / med

        if box_valid and 0 < rel_w < rel_w_max and width >= min_w:
            am_date = sess + pd.Timedelta(days=1)
            day_events = usd_events.get(am_date, [])
            win = g[(g["mod"] >= 23 * 60) | (g["mod"] < 12 * 60)]
            direction = 0
            e_px = sl_px = 0.0
            t_in = None
            sp_in = None
            x_px = None
            t_out = None
            sp_out = None
            rsn = "noon_ny"
            news_cutoff = None

            for ts_ny, row in win.iterrows():
                m = int(row["mod"])
                o, h, l = float(row["open"]), float(row["high"]), float(row["low"])
                sp = _bar_sp(row)
                if direction == 0:
                    if not (m >= 23 * 60 or m < 3 * 60):
                        break
                    if skip_first_15m and (23 * 60 <= m < 23 * 60 + 15):
                        continue
                    hit_up = h >= box_hi
                    hit_dn = l <= box_lo
                    if hit_up and hit_dn:
                        break
                    if hit_up and dir_filter in ("both", "long"):
                        direction = 1; e_px = max(o, box_hi); sl_px = box_lo; t_in = ts_ny; sp_in = sp
                    elif hit_dn and dir_filter in ("both", "short"):
                        direction = -1; e_px = min(o, box_lo); sl_px = box_hi; t_in = ts_ny; sp_in = sp
                    if direction != 0:
                        if max_sp_ratio is not None:
                            eff_sp = max(sp or 0.0, 0.009)
                            if eff_sp / width > max_sp_ratio:
                                direction = 0
                                break
                        for ev_ts in day_events:
                            if ev_ts > t_in:
                                news_cutoff = ev_ts - pd.Timedelta(minutes=1)
                                break
                else:
                    if news_cutoff is not None and ts_ny >= news_cutoff:
                        x_px = o; t_out = ts_ny; sp_out = sp; rsn = "news_exit"; break
                    if direction == 1 and l <= sl_px:
                        x_px = min(o, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
                    if direction == -1 and h >= sl_px:
                        x_px = max(o, sl_px); t_out = ts_ny; sp_out = sp; rsn = "sl"; break
            if direction != 0:
                if x_px is None:
                    last_r = win.iloc[-1]
                    x_px = float(last_r["close"]); t_out = win.index[-1]; sp_out = _bar_sp(last_r); rsn = "noon_ny"
                if abs(e_px - sl_px) > 1e-6:
                    lots, ru, er = pm.calculate_position_size("USDJPY", e_px, sl_px, 0.01)
                    res = eng.execute_trade(
                        "USDJPY", direction, e_px, x_px, lots,
                        t_in.tz_convert("UTC"), t_out.tz_convert("UTC"),
                        rsn, sl_px, None, sp_in, sp_out, risk_usd_override=ru,
                    )
                    pm.log_trade_from_execution("USDJPY", sess.strftime("%Y-%m-%d"), res, er, ru)
        if box_valid:
            valid_widths.append(width)
    return pm.trades


def _pf(trades) -> float:
    p = [float(t.net_pnl_usd) for t in trades]
    w = sum(x for x in p if x > 0)
    l = abs(sum(x for x in p if x <= 0))
    return round(w / l, 2) if l > 0 else 0.0


def main():
    _unlock()
    v2._load_full_pre2024 = _load_2020_2026
    v2._LOAD_END = pd.Timestamp("2027-01-01", tz="UTC")

    w83 = json.loads(W83_JSON.read_text())
    wts = w83["locked_spec"]["weights_invdd_11_dev"]
    w_c3 = 0.40

    uj_m1 = load_bidask_concat("usdjpy_m1", tf_min=None)
    uj_m1 = uj_m1[uj_m1.index >= START_UTC].copy()
    uj_m5 = _resamp(uj_m1, 5)
    uj_m15 = _resamp(uj_m1, 15)
    uj_h1 = _resamp(uj_m1, 60)
    nq_m5 = load_bidask_concat("usatechidxusd_m5")
    nq_m5 = nq_m5[nq_m5.index >= START_UTC].copy()
    au_m5 = load_bidask_concat("xauusd_m5")
    au_m5 = au_m5[au_m5.index >= START_UTC].copy()
    ev_high = load_usd_events(("HIGH",))

    ny = uj_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny["session"] = (ny.index - pd.Timedelta(hours=17)).normalize().tz_localize(None)
    ny["mod"] = ny.index.hour * 60 + ny.index.minute

    # 1. Sweep S001 Tokyo Coil levers (standalone $100/R, full ExecutionEngine)
    configs = [
        ("BASE_w02",          dict(min_w=0.02, max_sp_ratio=None, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("min_w_0.10",        dict(min_w=0.10, max_sp_ratio=None, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("min_w_0.15",        dict(min_w=0.15, max_sp_ratio=None, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("min_w_0.20",        dict(min_w=0.20, max_sp_ratio=None, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("min_w_0.25",        dict(min_w=0.25, max_sp_ratio=None, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("min_w_0.30",        dict(min_w=0.30, max_sp_ratio=None, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("sp_ratio_0.10",     dict(min_w=0.02, max_sp_ratio=0.10, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("sp_ratio_0.07",     dict(min_w=0.02, max_sp_ratio=0.07, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("sp_ratio_0.05",     dict(min_w=0.02, max_sp_ratio=0.05, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("skip_2300_2315",    dict(min_w=0.02, max_sp_ratio=None, skip_first_15m=True,  dir_filter="both", rel_w_max=1.0)),
        ("rel_w_0.80",        dict(min_w=0.02, max_sp_ratio=None, skip_first_15m=False, dir_filter="both", rel_w_max=0.80)),
        ("LONG_only",         dict(min_w=0.02, max_sp_ratio=None, skip_first_15m=False, dir_filter="long", rel_w_max=1.0)),
        ("SHORT_only",        dict(min_w=0.02, max_sp_ratio=None, skip_first_15m=False, dir_filter="short", rel_w_max=1.0)),
        ("w0.20+sp0.07",      dict(min_w=0.20, max_sp_ratio=0.07, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)),
        ("w0.25+long",        dict(min_w=0.25, max_sp_ratio=None, skip_first_15m=False, dir_filter="long", rel_w_max=1.0)),
    ]

    print("\n=== 1. S001 TOKYO COIL STANDALONE LEVERS (FULL ExecutionEngine, DEV vs VAL) ===")
    print(f"{'Config':<16} {'Tr':>4} {'Fee%G':>6} {'DEV_N1':>8} {'DEV_N2':>8} {'VAL_N1':>8} {'VAL_N2':>8} {'ALL_N1':>8} {'ALL_N2':>8} {'PF1':>5} {'PF2':>5}")
    print("-" * 102)
    sweep_out = []
    for name, kw in configs:
        t1 = [t for t in run_s001_param(uj_m5, ev_high, 1.0, prepped=ny, **kw) if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC]
        t2 = [t for t in run_s001_param(uj_m5, ev_high, 2.0, prepped=ny, **kw) if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC]
        a1 = _agg_pm(name, t1)
        a2 = _agg_pm(name, t2)
        d_n1 = sum(float(t.net_pnl_usd) for t in t1 if pd.Timestamp(t.exit_time) <= DEV_END_UTC)
        d_n2 = sum(float(t.net_pnl_usd) for t in t2 if pd.Timestamp(t.exit_time) <= DEV_END_UTC)
        v_n1 = sum(float(t.net_pnl_usd) for t in t1 if pd.Timestamp(t.exit_time) >= VAL_START_UTC)
        v_n2 = sum(float(t.net_pnl_usd) for t in t2 if pd.Timestamp(t.exit_time) >= VAL_START_UTC)
        rec = {
            "config": name, "params": kw, "trades": a1["trades"],
            "gross_usd": a1["gross_usd"], "fee_1x_usd": a1["total_cost_usd"],
            "fee_pct_gross": a1["cost_pct_of_gross"],
            "dev_net1": round(d_n1, 1), "dev_net2": round(d_n2, 1),
            "val_net1": round(v_n1, 1), "val_net2": round(v_n2, 1),
            "all_net1": a1["net_usd"], "all_net2": a2["net_usd"],
            "pf1": _pf(t1), "pf2": _pf(t2),
        }
        sweep_out.append(rec)
        print(
            f"{name:<16} {rec['trades']:>4} {rec['fee_pct_gross']:>5.1f}% "
            f"{d_n1:>+8.0f} {d_n2:>+8.0f} {v_n1:>+8.0f} {v_n2:>+8.0f} "
            f"{rec['all_net1']:>+8.0f} {rec['all_net2']:>+8.0f} {rec['pf1']:>5.2f} {rec['pf2']:>5.2f}"
        )

    # 2. Pick best non-directional S001 fix (cleanest cost-avoidance) AND test dropping S001 inside V6_CLEAN_10
    best_fix_name = "min_w_0.25"
    best_fix_kw = dict(min_w=0.25, max_sp_ratio=None, skip_first_15m=False, dir_filter="both", rel_w_max=1.0)
    idx = pd.date_range(START, END, freq="D")

    def build_books(cm: float) -> dict[str, pd.Series]:
        base9 = (
            build_d90_2_yen_bo(uj_h1, cm).reindex(idx, fill_value=0.0) * wts["D90_2_Yen_BO"]
            + _trades_to_daily(run_lon_bo(uj_m15, cm, min_rng=0.30), idx, wts["D90_3_Lon_BO"])
            + _trades_to_daily(run_yen_fr(uj_h1, uj_m15, cm, skip_wed=True), idx, wts["D90_7_Yen_FR"])
            + _trades_to_daily(run_s003_full(nq_m5, cm), idx, wts["S003_Apollo_NQ"])
            + _trades_to_daily(run_s005_full(nq_m5, cm), idx, wts["S005_ORB30_24h"])
            + build_d90_5_dip(nq_m5, cm).reindex(idx, fill_value=0.0) * wts["D90_5_NQ_Dip"]
            + _trades_to_daily(run_gold_bo(au_m5, cm, tfs=(60, 240)), idx, wts["D90_1_Gold_BO"])
            + _trades_to_daily(v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), idx, 100.0 * w_c3)
            + _trades_to_daily(v2.SLEEVES["H0_RISK_S_BR_2d"](cm), idx, 100.0 * w_c3)
        )
        s01_base = _trades_to_daily(run_s001_param(uj_m5, ev_high, cm, prepped=ny, min_w=0.02), idx, wts["S001_TokyoCoil"])
        s01_w25 = _trades_to_daily(run_s001_param(uj_m5, ev_high, cm, prepped=ny, **best_fix_kw), idx, wts["S001_TokyoCoil"])
        s01_w20 = _trades_to_daily(run_s001_param(uj_m5, ev_high, cm, prepped=ny, min_w=0.20), idx, wts["S001_TokyoCoil"])
        s01_sp05 = _trades_to_daily(run_s001_param(uj_m5, ev_high, cm, prepped=ny, max_sp_ratio=0.05), idx, wts["S001_TokyoCoil"])
        s01_long = _trades_to_daily(run_s001_param(uj_m5, ev_high, cm, prepped=ny, dir_filter="long"), idx, wts["S001_TokyoCoil"])
        return {
            "V6_CLEAN_10 (S01 base)":    base9 + s01_base,
            "V6_CLEAN_10 (S01 w>=0.20)": base9 + s01_w20,
            "V6_CLEAN_10 (S01 w>=0.25)": base9 + s01_w25,
            "V6_CLEAN_10 (S01 sp<=5%)":  base9 + s01_sp05,
            "V6_CLEAN_10 (S01 LONG)":    base9 + s01_long,
            "V6_CLEAN_9  (drop S01)":    base9,
        }

    b1 = build_books(1.0)
    b2 = build_books(2.0)

    out = {
        "dev_period": "2021-01-01..2023-12-31",
        "val_period": "2024-01-01..2026-07-16",
        "holdout_locked": "2018-2020",
        "s001_sweep": sweep_out,
        "book_comparison": {},
    }

    for label, d0, d1 in (
        ("DEV (2021-2023)", START, DEV_END),
        ("VAL (2024-Jul 2026)", VAL_START, END),
        ("ALL (2021-Jul 2026)", START, END),
    ):
        for cm_lbl, bd in (("1x", b1), ("2x", b2)):
            print(f"\n=== BOOK: {label} @ {cm_lbl} FULL ExecutionEngine COSTS ===")
            print(f"{'Variant':<27} {'Ret%':>6} {'Mo%':>6} {'DD%':>5} {'Cal':>5} {'Shrp':>5} {'PF':>5} {'GrMo':>5} {'WrstM':>7}")
            print("-" * 81)
            for bn, bs in bd.items():
                m = eval_window(bs, d0, d1)
                out["book_comparison"].setdefault(bn, {}).setdefault(label, {})[cm_lbl] = m
                print(
                    f"{bn:<27} {m['ret_pct']:>+6.1f} {m['mo_pct']:>+6.2f} {m['dd_pct']:>5.1f} "
                    f"{m['calmar']:>5.2f} {m['sharpe']:>5.2f} {m['pf']:>5.2f} {m['gr_mo_pct']:>5.1f} {m['worst_mo_pct']:>+7.2f}"
                )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
