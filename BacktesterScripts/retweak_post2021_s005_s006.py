"""Post-2021-Claim Strategy Re-tweak & Validation (S005 ORB30 & S006 NQ Regime Switch).

EXPLICIT USER AUTHORIZATION (2026-12-28):
- S005 (Vid 07/08 explicitly claim edge starts 2021: 2021-2026) and S006 (Vid 09 explicitly
  highlights 2022-2023 window):
  * Normal (dev):  2021-01-01 .. 2022-12-31 UTC
  * Validation:    2023-01-01 .. 2023-12-31 UTC (single-shot frozen evaluation of dev winner)
  * HARD LOCK:     >= 2024-01-01 UTC PERMANENTLY SEALED & NEVER TOUCHED.

Anti-cheat:
- Starting equity: $100.00 everywhere.
- Positive costs ($3.50/lot/side comm, real spread or positive cost_models fallback, 2x slip).
- Full 2x cost stress test on every run.
- Max 3 hypothesis-driven variants per strategy family (chosen on 2021-2022 dev ONLY).
- Runs engine/auditor/audit.py before execution.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))

from engine.auditor.audit import audit_script
from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.logger import ResearchLogger
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig
from engine.data_feeder.data_loader import (
    POST2021_HARD_LOCK_UTC,
    POST2021_VAL_DIR,
    POST2021_VAL_START_UTC,
    assert_post2023_locked,
    load_post2021_bars,
    _standardize_ohlcv,
)
from engine.validation.statistical_rigor import deflated_sharpe_ratio, top_n_removal_check

STARTING_EQ = 100.0
VAL_2023_DIR = POST2021_VAL_DIR
VAL_START_NAIVE = POST2021_VAL_START_UTC.tz_localize(None)
VAL_END_NAIVE = (POST2021_HARD_LOCK_UTC - pd.Timedelta(days=1)).tz_localize(None)
DEV_START_NAIVE = pd.Timestamp("2021-01-01")
DEV_END_NAIVE = pd.Timestamp("2022-12-31")
REPORT_PATH = REPO_ROOT / "reports" / "retweak_post2021_s005_s006.json"


def _load_us100_m5_full(split: str) -> tuple[pd.DataFrame, dict]:
    """Load US100 M5 keeping full-year validation bid bars + real spread where ask exists.

    Note: usatechidxusd_m5_ask ends early in the validation year, so inner-join would drop ~83%.
    Left-joining ask keeps real spread where present and leaves NaN elsewhere so ExecutionEngine
    applies the strictly positive IC-Markets cost_models.yaml spread fallback (never zero spread).
    """
    if split == "warmup_2020_2022":
        df, meta = load_post2021_bars("US100", 5, "warmup_2020_2022", strategy_id="S005")
        return df, meta
    if split == "dev_2021_2022":
        df, meta = load_post2021_bars("US100", 5, "dev_2021_2022", strategy_id="S005")
        return df, meta
    if split == "val_2023":
        bid_p = VAL_2023_DIR / "usatechidxusd_m5_bid.parquet"
        ask_p = VAL_2023_DIR / "usatechidxusd_m5_ask.parquet"
        bid = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(bid_p), bid_p.name))
        ask = _standardize_ohlcv(assert_post2023_locked(pd.read_parquet(ask_p), ask_p.name))
        df = bid[["open", "high", "low", "close", "volume"]].copy()
        ask_c = ask["close"].reindex(df.index)
        sp = (ask_c - df["close"]).clip(lower=0.0)
        # Keep NaN where ask is missing so ExecutionEngine uses positive cost_models fallback
        df["spread"] = sp.where(sp > 0, np.nan)
        df = assert_post2023_locked(df, "US100_M5_val_2023_leftjoin")
        meta = {
            "symbol": "US100",
            "split": "val_2023",
            "rows": len(df),
            "real_spread_pct": round(float(df["spread"].notna().mean() * 100.0), 2),
            "start_utc": df.index.min().isoformat(),
            "end_utc": df.index.max().isoformat(),
        }
        return df, meta
    raise ValueError(split)


def _load_s005_data_with_warmup(symbol: str, req_tf: int, split: str) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp, dict]:
    """Load intraday bars with causal warmup so rolling D1 SMA20 & median20 are valid from day 1."""
    if symbol.upper() == "US100":
        w_df, w_meta = _load_us100_m5_full("warmup_2020_2022")
        if split == "dev_2021_2022":
            return w_df, DEV_START_NAIVE, DEV_END_NAIVE, w_meta
        v_df, v_meta = _load_us100_m5_full("val_2023")
        tail = w_df.loc[w_df.index >= pd.Timestamp("2022-10-01 00:00:00", tz="UTC")]
        cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in tail.columns and c in v_df.columns]
        comb = pd.concat([tail[cols], v_df[cols]]).sort_index()
        comb = comb[~comb.index.duplicated(keep="last")]
        comb = assert_post2023_locked(comb, f"{symbol}_comb_val2023")
        return comb, VAL_START_NAIVE, VAL_END_NAIVE, v_meta

    w_df, w_meta = load_post2021_bars(symbol, req_tf, "warmup_2020_2022", strategy_id="S005")
    if split == "dev_2021_2022":
        return w_df, DEV_START_NAIVE, DEV_END_NAIVE, w_meta
    v_df, v_meta = load_post2021_bars(symbol, req_tf, "val_2023", strategy_id="S005")
    tail = w_df.loc[w_df.index >= pd.Timestamp("2022-10-01 00:00:00", tz="UTC")]
    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in tail.columns and c in v_df.columns]
    comb = pd.concat([tail[cols], v_df[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    comb = assert_post2023_locked(comb, f"{symbol}_comb_val2023")
    return comb, VAL_START_NAIVE, VAL_END_NAIVE, v_meta


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / atr_s.replace(0, np.nan)
    ndi = 100.0 * pd.Series(ndm, index=df.index).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / atr_s.replace(0, np.nan)
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _er(close: pd.Series, n: int = 24) -> pd.Series:
    num = (close - close.shift(n)).abs()
    den = close.diff().abs().rolling(n, min_periods=n).sum().replace(0, np.nan)
    return (num / den).clip(0.0, 1.0)


def run_orb_variant(
    symbol: str,
    tz: str,
    or_start: str,
    flat_time: str,
    split: str,
    req_tf: int,
    variant_name: str,
    long_only: bool = False,
    range_stat: str = "median",
    max_range_mult: float = 1.3,
    target_r: Optional[float] = 4.0,
    mid_sl: bool = False,
    or_minutes: int = 30,
    cost_mult: float = 1.0,
):
    df, start_cut, end_cut, meta = _load_s005_data_with_warmup(symbol, req_tf, split)
    loc = df.copy()
    loc.index = loc.index.tz_convert(tz)
    loc["day"] = loc.index.normalize().tz_localize(None)
    sh, sm = map(int, or_start.split(":"))
    fh, fm = map(int, flat_time.split(":"))
    or_start_min = sh * 60 + sm
    or_end_min = or_start_min + or_minutes
    flat_min = fh * 60 + fm
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    sess = loc[(loc["mod"] >= or_start_min) & (loc["mod"] <= flat_min)].copy()
    daily = sess.groupby("day").agg(close=("close", "last"))
    daily["sma20"] = daily["close"].rolling(20).mean().shift(1)
    daily["prev_c"] = daily["close"].shift(1)

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False)
    pm = PositionManager(
        PositionManagerConfig(
            strategy_name=f"S005_{symbol}_{variant_name}",
            strategy_number=5,
            mode="backtester",
            starting_equity=STARTING_EQ,
        ),
        eng,
    )

    hist_ranges: list[float] = []
    for d, g in sess.groupby("day", sort=True):
        or_bars = g[(g["mod"] >= or_start_min) & (g["mod"] < or_end_min)]
        after = g[g["mod"] >= or_end_min]
        if len(or_bars) < 2 or len(after) < 2:
            continue
        r_hi = float(or_bars["high"].max())
        r_lo = float(or_bars["low"].min())
        rng = r_hi - r_lo
        if rng <= 0:
            continue
        typ = (np.median(hist_ranges[-20:]) if range_stat == "median" else np.mean(hist_ranges[-20:])) if len(hist_ranges) >= 10 else np.nan
        if start_cut <= d <= end_cut and d in daily.index:
            sma20 = float(daily.loc[d, "sma20"]) if pd.notna(daily.loc[d, "sma20"]) else np.nan
            prev_c = float(daily.loc[d, "prev_c"]) if pd.notna(daily.loc[d, "prev_c"]) else np.nan
            if np.isfinite(sma20) and np.isfinite(prev_c) and np.isfinite(typ) and rng <= max_range_mult * typ:
                allow_dir = 1 if prev_c > sma20 else (-1 if prev_c < sma20 else 0)
                if long_only and allow_dir == -1:
                    allow_dir = 0
                if allow_dir != 0:
                    closes = after["close"].to_numpy()
                    opens = after["open"].to_numpy()
                    highs = after["high"].to_numpy()
                    lows = after["low"].to_numpy()
                    spreads = after["spread"].to_numpy() if "spread" in after.columns else None
                    idxs = after.index
                    for k in range(len(after) - 1):
                        brk = (allow_dir == 1 and closes[k] > r_hi) or (allow_dir == -1 and closes[k] < r_lo)
                        if brk:
                            entry_i = k + 1
                            entry_px = float(opens[entry_i])
                            entry_ts = idxs[entry_i].tz_convert("UTC")
                            raw_sp = spreads[entry_i] if spreads is not None else None
                            entry_sp = float(raw_sp) if (raw_sp is not None and np.isfinite(raw_sp) and raw_sp > 0) else None
                            mid_px = 0.5 * (r_hi + r_lo)
                            sl_px = mid_px if mid_sl else (r_lo if allow_dir == 1 else r_hi)
                            risk_dist = allow_dir * (entry_px - sl_px)
                            if risk_dist <= 0:
                                break
                            tp_px = (entry_px + allow_dir * target_r * risk_dist) if target_r is not None else None
                            x_i = len(after) - 1
                            x_px = float(closes[x_i])
                            rsn = "eod_flat"
                            for m in range(entry_i, len(after)):
                                hit = eng.resolve_bar_exit(allow_dir, float(opens[m]), float(highs[m]), float(lows[m]), sl_px, tp_px)
                                if hit is not None:
                                    x_px, rsn = hit
                                    x_i = m
                                    break
                            raw_xsp = spreads[x_i] if spreads is not None else None
                            exit_sp = float(raw_xsp) if (raw_xsp is not None and np.isfinite(raw_xsp) and raw_xsp > 0) else None
                            lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry_px, sl_px, 0.01)
                            if lots > 0 and pm.request_signal_slot(symbol, d.strftime("%Y-%m-%d")):
                                res = eng.execute_trade(
                                    symbol, allow_dir, entry_px, x_px, lots, entry_ts, idxs[x_i].tz_convert("UTC"),
                                    rsn, sl_px, tp_px, entry_sp, exit_sp, risk_usd_override=risk_usd,
                                )
                                pm.log_trade_from_execution(symbol, d.strftime("%Y-%m-%d"), res, eff_r, risk_usd)
                            break
        hist_ranges.append(rng)
    return pm.finalize(), pm.trades, meta


def run_s006_variant(split: str, variant_name: str, mode: str, cost_mult: float = 1.0):
    w_df, w_meta = _load_us100_m5_full("warmup_2020_2022")
    if split == "dev_2021_2022":
        df = w_df
        start_ts = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
        end_ts = POST2021_VAL_START_UTC
        meta = w_meta
    else:
        v_df, v_meta = _load_us100_m5_full("val_2023")
        tail = w_df.loc[w_df.index >= pd.Timestamp("2022-12-01 00:00:00", tz="UTC")]
        cols = ["open", "high", "low", "close", "volume", "spread"]
        df = pd.concat([tail[cols], v_df[cols]]).sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df = assert_post2023_locked(df, "S006_comb_val2023")
        start_ts = POST2021_VAL_START_UTC
        end_ts = POST2021_HARD_LOCK_UTC
        meta = v_meta

    eng = ExecutionEngine(cost_multiplier=cost_mult, include_swap=False, price_normalized_spread=True)
    pm = PositionManager(PositionManagerConfig(f"S006_{variant_name}", 6, "backtester", STARTING_EQ), eng)

    df = df.copy()
    ny = df.index.tz_convert("America/New_York")
    df["mod"] = ny.hour * 60 + ny.minute
    df["atr"] = _atr(df, 14).shift(1)
    df["adx"] = _adx(df, 14).shift(1)
    df["er"] = _er(df["close"], 24).shift(1)
    df["sma20"] = df["close"].rolling(20).mean().shift(1)
    df["std20"] = df["close"].rolling(20).std().shift(1)
    df["dc_hi"] = df["high"].rolling(12).max().shift(1)
    df["dc_lo"] = df["low"].rolling(12).min().shift(1)
    df["atr_med"] = df["atr"].rolling(100).median().shift(1)

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    atrs = df["atr"].to_numpy()
    adxs = df["adx"].to_numpy()
    ers = df["er"].to_numpy()
    smas = df["sma20"].to_numpy()
    stds = df["std20"].to_numpy()
    dchis = df["dc_hi"].to_numpy()
    dclos = df["dc_lo"].to_numpy()
    ameds = df["atr_med"].to_numpy()
    mods = df["mod"].to_numpy()
    idxs = df.index
    spreads = df["spread"].to_numpy() if "spread" in df.columns else None

    regime = "range"
    i = 120
    n = len(df)
    while i < n - 24:
        ts_next = idxs[i + 1]
        if ts_next < start_ts:
            i += 1
            continue
        if ts_next >= end_ts:
            break
        a, adx, er, am = atrs[i], adxs[i], ers[i], ameds[i]
        if not (np.isfinite(a) and np.isfinite(adx) and np.isfinite(er) and np.isfinite(am) and a > 0):
            i += 1
            continue
        lo_mod = 9 * 60 + 45 if mode == "baseline" else 10 * 60
        hi_mod = 15 * 60 + 45 if mode == "baseline" else 15 * 60 + 30
        if not (lo_mod <= mods[i] <= hi_mod):
            i += 1
            continue
        if a > 2.5 * am:
            i += 1
            continue

        if mode == "v3_long_hyst":
            if adx > 22 and er > 0.30:
                regime = "trend"
            elif adx < 18 or er < 0.20:
                regime = "range"
        else:
            if adx > 25 and er > 0.35:
                regime = "trend"
            elif adx < 20 or er < 0.22:
                regime = "range"

        d = 0
        tp_px = None
        sl_px = 0.0
        mode_tag = regime
        max_hold = 12

        if mode == "baseline":
            if regime == "trend":
                if closes[i] > dchis[i]:
                    d, sl_px, tp_px = 1, opens[i + 1] - 1.5 * a, opens[i + 1] + 2.5 * a
                elif closes[i] < dclos[i]:
                    d, sl_px, tp_px = -1, opens[i + 1] + 1.5 * a, opens[i + 1] - 2.5 * a
            else:
                if np.isfinite(stds[i]) and stds[i] > 0:
                    if closes[i] < smas[i] - 2.0 * stds[i]:
                        d, sl_px, tp_px = 1, opens[i + 1] - 1.2 * a, smas[i]
                    elif closes[i] > smas[i] + 2.0 * stds[i]:
                        d, sl_px, tp_px = -1, opens[i + 1] + 1.2 * a, smas[i]
        elif mode == "v1_trend_only":
            mode_tag = "trend"
            max_hold = 36
            if regime == "trend":
                if closes[i] > dchis[i]:
                    d, sl_px, tp_px = 1, opens[i + 1] - 1.5 * a, opens[i + 1] + 3.0 * a
                elif closes[i] < dclos[i]:
                    d, sl_px, tp_px = -1, opens[i + 1] + 1.5 * a, opens[i + 1] - 3.0 * a
        elif mode == "v2_mr_only":
            mode_tag = "range"
            max_hold = 24
            if regime == "range" and np.isfinite(stds[i]) and stds[i] > 0:
                if closes[i] < smas[i] - 2.2 * stds[i]:
                    d, sl_px, tp_px = 1, opens[i + 1] - 1.8 * a, smas[i]
                elif closes[i] > smas[i] + 2.2 * stds[i]:
                    d, sl_px, tp_px = -1, opens[i + 1] + 1.8 * a, smas[i]
        elif mode == "v3_long_hyst":
            max_hold = 24
            if regime == "trend":
                if closes[i] > dchis[i]:
                    d, sl_px, tp_px = 1, opens[i + 1] - 1.5 * a, opens[i + 1] + 3.0 * a
            else:
                if np.isfinite(stds[i]) and stds[i] > 0 and closes[i] < smas[i] - 2.0 * stds[i]:
                    d, sl_px, tp_px = 1, opens[i + 1] - 1.8 * a, smas[i]

        if d != 0 and ((d == 1 and tp_px is not None and tp_px > opens[i + 1]) or (d == -1 and tp_px is not None and tp_px < opens[i + 1])):
            day_s = ts_next.strftime("%Y-%m-%d")
            if pm.request_signal_slot("US100", day_s):
                entry = float(opens[i + 1])
                lots, risk_usd, eff_r = pm.calculate_position_size("US100", entry, sl_px, 0.005)
                x_i = min(n - 1, i + 1 + max_hold)
                x_px = float(closes[x_i])
                rsn = f"time_{mode_tag}"
                for k in range(i + 1, x_i + 1):
                    if mode_tag == "range" and k > i + 1 and np.isfinite(adxs[k]) and adxs[k] > (28 if mode == "v2_mr_only" else 26):
                        x_px, x_i, rsn = float(opens[k]), k, "regime_flip"
                        break
                    hit = eng.resolve_bar_exit(d, float(opens[k]), float(highs[k]), float(lows[k]), sl_px, tp_px)
                    if hit is not None:
                        x_px, rsn = hit
                        x_i = k
                        break
                    if mods[k] >= 15 * 60 + 55:
                        x_px, x_i, rsn = float(closes[k]), k, "eod_flat"
                        break
                raw_esp = spreads[i + 1] if spreads is not None else None
                raw_xsp = spreads[x_i] if spreads is not None else None
                esp = float(raw_esp) if (raw_esp is not None and np.isfinite(raw_esp) and raw_esp > 0) else None
                xsp = float(raw_xsp) if (raw_xsp is not None and np.isfinite(raw_xsp) and raw_xsp > 0) else None
                res = eng.execute_trade("US100", d, entry, x_px, lots, ts_next, idxs[x_i], rsn, sl_px, tp_px, esp, xsp, risk_usd_override=risk_usd)
                pm.log_trade_from_execution("US100", day_s, res, eff_r, risk_usd)
                i = x_i + 1
                continue
        i += 1
    return pm.finalize(), pm.trades, meta


def _summarize_row(name: str, claimed_pf: float, split: str, s, tr, s2_pf: float, n_trials: int = 280) -> dict:
    r_arr = np.array([t.r_multiple for t in tr], dtype=float)
    dsr = deflated_sharpe_ratio(r_arr, n_trials=n_trials, ann_factor=max(12.0, s.trades_per_year)) if len(r_arr) >= 10 else {"dsr": None}
    top3 = top_n_removal_check(tr, 3) if len(tr) >= 4 else {"no_top_n_r": 0.0}
    gap_pct = round(((s.profit_factor - claimed_pf) / claimed_pf) * 100.0, 1) if claimed_pf > 0 else None
    return {
        "name": name,
        "split": split,
        "claimed_pf": claimed_pf,
        "trades": s.total_trades,
        "win_rate_pct": s.win_rate_pct,
        "pf": s.profit_factor,
        "pf_2x_cost": s2_pf,
        "net_usd": s.total_net_pnl_usd,
        "total_r": s.total_r,
        "max_dd_pct": s.max_drawdown_pct,
        "avg_mo_pct": s.average_monthly_return_pct,
        "no_top3_r": round(float(top3.get("no_top_n_r", 0.0)), 3),
        "dsr": round(float(dsr.get("dsr", 0.0)), 4) if dsr.get("dsr") is not None else None,
        "vs_claim_pct": gap_pct,
    }


def main() -> None:
    rep = audit_script(Path(__file__), brief_exists=True)
    print(rep.format(), flush=True)
    if not rep.passed:
        raise RuntimeError("AUDIT HALTED EXECUTION")

    logger = ResearchLogger(REPO_ROOT)
    markets = [
        ("US100", "America/New_York", "09:30", "16:00", 5, 1.50),
        ("US30", "America/New_York", "09:30", "16:00", 1, 1.06),
        ("DAX", "Europe/Berlin", "10:00", "17:30", 1, 1.60),
        ("XAUUSD", "America/New_York", "08:20", "16:00", 5, 1.12),
        ("EURUSD", "America/New_York", "08:00", "16:00", 1, 0.67),
    ]
    orb_variants = [
        ("B0_exact_4R", dict(long_only=False, range_stat="median", max_range_mult=1.3, target_r=4.0, mid_sl=False)),
        ("V1_long_only_EOD", dict(long_only=True, range_stat="median", max_range_mult=1.3, target_r=None, mid_sl=False)),
        ("V2_both_2R", dict(long_only=False, range_stat="median", max_range_mult=1.3, target_r=2.0, mid_sl=False)),
        ("V3_mean15_midSL_3R", dict(long_only=False, range_stat="mean", max_range_mult=1.5, target_r=3.0, mid_sl=True)),
    ]

    s005_out = []
    s005_best = {}
    print("\n=== S005 ORB30: DEV (2021-2022) & SINGLE-SHOT VAL (2023) ===")
    for sym, tz, or_s, fl, tf, claimed in markets:
        best_v = None
        best_dev_score = -1e9
        for vname, kw in orb_variants:
            sd, trd, _ = run_orb_variant(sym, tz, or_s, fl, "dev_2021_2022", tf, vname, cost_mult=1.0, **kw)
            sd2, _, _ = run_orb_variant(sym, tz, or_s, fl, "dev_2021_2022", tf, vname, cost_mult=2.0, **kw)
            row_d = _summarize_row(f"S005_{sym}_{vname}", claimed, "dev_2021_2022", sd, trd, sd2.profit_factor)
            s005_out.append(row_d)
            print(f"  DEV  {row_d['name']:30s} n={row_d['trades']:3d} WR={row_d['win_rate_pct']:5.1f}% PF={row_d['pf']:.3f} (2x={row_d['pf_2x_cost']:.3f}) net=${row_d['net_usd']:+6.2f} DD={row_d['max_dd_pct']:5.1f}% vs={row_d['vs_claim_pct']:+.1f}%")
            if vname != "B0_exact_4R" and sd.total_trades >= 20 and sd.total_r > best_dev_score:
                best_dev_score = sd.total_r
                best_v = (vname, kw)

        # Single-shot 2023 validation on B0_exact_4R (benchmark) + dev winner ONLY
        for vname, kw in [("B0_exact_4R", orb_variants[0][1])] + ([best_v] if best_v else []):
            sv, trv, mv = run_orb_variant(sym, tz, or_s, fl, "val_2023", tf, vname, cost_mult=1.0, **kw)
            sv2, _, _ = run_orb_variant(sym, tz, or_s, fl, "val_2023", tf, vname, cost_mult=2.0, **kw)
            row_v = _summarize_row(f"S005_{sym}_{vname}", claimed, "val_2023", sv, trv, sv2.profit_factor)
            s005_out.append(row_v)
            trials = logger.record_trial(sv.strategy_name, "val_2023", f"post2021_{vname}")
            verdict = "PASS_MATCH" if (sv.profit_factor >= 1.0 and sv2.profit_factor >= 1.0 and row_v["vs_claim_pct"] >= -20.0) else ("POSITIVE_THIN" if sv.profit_factor >= 1.0 else "FAIL")
            logger.log_run(sv, trv, "val_2023", verdict, extra={"variant": vname, "stress_2x_pf": sv2.profit_factor, "trials": trials, "meta": mv}, write_trade_csv=True)
            print(f"  VAL  {row_v['name']:30s} n={row_v['trades']:3d} WR={row_v['win_rate_pct']:5.1f}% PF={row_v['pf']:.3f} (2x={row_v['pf_2x_cost']:.3f}) net=${row_v['net_usd']:+6.2f} DD={row_v['max_dd_pct']:5.1f}% vs={row_v['vs_claim_pct']:+.1f}%")
        s005_best[sym] = best_v[0] if best_v else None

    s006_variants = [
        ("B0_exact", "baseline"),
        ("V1_trend_only", "v1_trend_only"),
        ("V2_mr_only", "v2_mr_only"),
        ("V3_long_hyst", "v3_long_hyst"),
    ]
    s006_out = []
    best_s006 = None
    best_s006_r = -1e9
    print("\n=== S006 NQ REGIME SWITCH: DEV (2021-2022) & SINGLE-SHOT VAL (2023) ===")
    for vname, mode in s006_variants:
        sd, trd, _ = run_s006_variant("dev_2021_2022", vname, mode, cost_mult=1.0)
        sd2, _, _ = run_s006_variant("dev_2021_2022", vname, mode, cost_mult=2.0)
        row_d = _summarize_row(f"S006_{vname}", 1.30, "dev_2021_2022", sd, trd, sd2.profit_factor)
        s006_out.append(row_d)
        print(f"  DEV  {row_d['name']:24s} n={row_d['trades']:3d} WR={row_d['win_rate_pct']:5.1f}% PF={row_d['pf']:.3f} (2x={row_d['pf_2x_cost']:.3f}) net=${row_d['net_usd']:+6.2f} DD={row_d['max_dd_pct']:5.1f}% vs={row_d['vs_claim_pct']:+.1f}%")
        if vname != "B0_exact" and sd.total_trades >= 20 and sd.total_r > best_s006_r:
            best_s006_r = sd.total_r
            best_s006 = (vname, mode)

    for vname, mode in [("B0_exact", "baseline")] + ([best_s006] if best_s006 else []):
        sv, trv, mv = run_s006_variant("val_2023", vname, mode, cost_mult=1.0)
        sv2, _, _ = run_s006_variant("val_2023", vname, mode, cost_mult=2.0)
        row_v = _summarize_row(f"S006_{vname}", 1.30, "val_2023", sv, trv, sv2.profit_factor)
        s006_out.append(row_v)
        trials = logger.record_trial(sv.strategy_name, "val_2023", f"post2021_{vname}")
        verdict = "PASS_MATCH" if (sv.profit_factor >= 1.0 and sv2.profit_factor >= 1.0 and row_v["vs_claim_pct"] >= -20.0) else ("POSITIVE_THIN" if sv.profit_factor >= 1.0 else "FAIL")
        logger.log_run(sv, trv, "val_2023", verdict, extra={"variant": vname, "stress_2x_pf": sv2.profit_factor, "trials": trials, "meta": mv}, write_trade_csv=True)
        print(f"  VAL  {row_v['name']:24s} n={row_v['trades']:3d} WR={row_v['win_rate_pct']:5.1f}% PF={row_v['pf']:.3f} (2x={row_v['pf_2x_cost']:.3f}) net=${row_v['net_usd']:+6.2f} DD={row_v['max_dd_pct']:5.1f}% vs={row_v['vs_claim_pct']:+.1f}%")

    out = {
        "split_policy": "2021-2022 dev (normal) / 2023 single-shot validation / >=2024 PERMANENTLY LOCKED",
        "starting_equity": STARTING_EQ,
        "s005_dev_winners": s005_best,
        "s005_results": s005_out,
        "s006_dev_winner": best_s006[0] if best_s006 else None,
        "s006_results": s006_out,
        "audit": {"passed": bool(rep.passed), "report": rep.format()},
    }
    REPORT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
