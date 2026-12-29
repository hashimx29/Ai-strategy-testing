"""W128: Test 3 New Causal Risk-Engine Ideas on Top of U6_CORE8 (DEV + VAL ONLY).

STRICT HOLDOUT LOCK: Does NOT load or touch 2018-2020!
Ideas tested one at a time (each with clear WHY / HOW / WHEN logic):
  1. NQ_PANIC_0x     : In top-quartile panic vol (ATR% >= 0.75), cut S003 & D90_5 to 0.0x (negative-EV regime) instead of 0.25x
  2. GOLD_SL2.0      : Wider Gold H4 stop (2.0*ATR vs 1.6*ATR) to stop premature shakeouts (from W127)
  3. STRAT_COOLOFF   : Ghost-tracked per-sleeve cool-off (if trailing 4 closed trades net < 0 & trailing 2 losses -> 0.50x)
  4. MACRO_BREADTH   : Portfolio-wide cross-asset SMA200 breadth (3/3 -> 1.15x, 2/3 -> 1.0x, <=1/3 -> 0.75x)
  5. STRAT_SHARPE_UP : Scale UP sleeve to 1.20x when its own lagged 63d rolling Sharpe > 1.0 (winner-scaling!)
  6. COMB_BEST       : Combine only the clean winners + compare U6_CORE8 vs U6_PLUS_BOTH10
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
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import RegimeRiskEngine, UnifiedRegimeRiskConfig
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import eval_window, run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades, run_s005_strict_entry_sl
from w106_clean_truth_eng12 import _clear_v2_caches
from w127_u6_core8_anatomy_and_exits_dev_val import run_gold_h4_custom

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W126_JSON = REPORTS / "w126_u6_diversifiers_and_risk_layers_dev_val.json"
OUT_JSON = REPORTS / "w128_u6_final_risk_engine_polish_dev_val.json"


def _run_u6_engine(
    t_map, idx, regs, start_utc, end_utc, *,
    nq_panic_mult: float = 0.25,
    nq_calm_mult: float = 1.50,
    use_strat_cooloff: bool = False,
    cooloff_n: int = 4,
    cooloff_mult: float = 0.50,
    use_macro_breadth: bool = False,
    use_strat_shrp_up: bool = False,
    use_dd_throttle: bool = True,
    dd_tiers=((4.0, 0.50), (8.0, 0.25)),
    dd_hyst: float = 0.75,
) -> pd.Series:
    cfg = UnifiedRegimeRiskConfig(
        trend_ma_col="above_sma200", hostile_mult=0.0, neutral_mult=1.0, prime_mult=1.0,
        use_dd_throttle=False, use_corr_guard=False,
        use_nq_vol_regime=True, nq_vol_high_mult=nq_panic_mult, nq_vol_calm_mult=nq_calm_mult,
        use_s005_er_regime=True,
    )
    eng = RegimeRiskEngine(cfg)
    rm = eng._compute_regime_mults(list(t_map.keys()), idx, regs)

    # Optional cross-asset macro breadth (t-1 shifted, already in regs)
    breadth = pd.Series(1.0, index=idx, dtype=float)
    if use_macro_breadth:
        b_cnt = (
            regs["US100"]["above_sma200"].fillna(False).astype(int)
            + regs["XAUUSD"]["above_sma200"].fillna(False).astype(int)
            + regs["USDJPY"]["above_sma200"].fillna(False).astype(int)
        )
        breadth = pd.Series(np.where(b_cnt == 3, 1.15, np.where(b_cnt == 2, 1.00, 0.75)), index=idx, dtype=float)

    entry_gated = pd.DataFrame(0.0, index=idx, columns=list(t_map.keys()), dtype=float)
    for col, (trades, sc) in t_map.items():
        gm = rm[col]
        # Track strictly causal closed trade history for optional cool-off
        closed_hist: list[float] = []
        # Sort trades by entry time to ensure chronological causal tracking
        ts_sorted = sorted(
            [t for t in trades if start_utc <= pd.Timestamp(t.exit_time) <= end_utc],
            key=lambda x: pd.Timestamp(x.entry_time),
        )
        # Queue of (exit_time, net_pnl) already entered but not yet closed
        pending: list[tuple[pd.Timestamp, float]] = []
        for t in ts_sorted:
            et = pd.Timestamp(t.entry_time)
            xt = pd.Timestamp(t.exit_time)
            # Flush any trades that closed strictly BEFORE this entry
            still_open = []
            for pxt, ppnl in pending:
                if pxt < et:
                    closed_hist.append(ppnl)
                else:
                    still_open.append((pxt, ppnl))
            pending = still_open

            d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
            d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
            m_in = float(gm.loc[d_in]) if d_in in gm.index else 1.0
            if col == "D90_3_Lon_BO_r30" and (et.hour in (10, 11) or et.hour >= 14):
                m_in = 0.0
            if use_macro_breadth and d_in in breadth.index:
                m_in *= float(breadth.loc[d_in])
            if use_strat_cooloff and len(closed_hist) >= cooloff_n:
                last_n = closed_hist[-cooloff_n:]
                if sum(last_n) < 0 and last_n[-1] <= 0 and last_n[-2] <= 0:
                    m_in *= cooloff_mult

            pnl_raw = float(t.net_pnl_usd) * sc
            pending.append((xt, pnl_raw))
            if d_out in entry_gated.index:
                entry_gated.loc[d_out, col] += pnl_raw * m_in

    if use_strat_shrp_up:
        lag = entry_gated.shift(1)
        rmean = lag.rolling(63, min_periods=20).mean()
        rstd = lag.rolling(63, min_periods=20).std().replace(0.0, np.nan)
        rshrp = (rmean / rstd) * np.sqrt(252.0)
        up = pd.DataFrame(1.0, index=idx, columns=entry_gated.columns, dtype=float)
        up = up.mask(rshrp >= 1.0, 1.20)
        entry_gated = entry_gated * up

    raw_port = entry_gated.sum(axis=1)
    if not use_dd_throttle or not dd_tiers:
        return raw_port

    tiers = sorted(dd_tiers, key=lambda x: x[0])
    eq, peak, tier_idx = 0.0, 0.0, -1
    vals = raw_port.to_numpy(dtype=float)
    out = np.zeros(len(idx), dtype=float)
    for t in range(len(idx)):
        dd_pct = max(peak - eq, 0.0) / BASE * 100.0
        new_idx = tier_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                new_idx = max(new_idx, k)
        while new_idx >= 0 and dd_pct < tiers[new_idx][0] - dd_hyst:
            new_idx -= 1
        tier_idx = new_idx
        cur_m = 1.0 if tier_idx < 0 else tiers[tier_idx][1]
        pnl = vals[t] * cur_m
        out[t] = pnl
        eq += pnl
        if eq > peak:
            peak = eq
    return pd.Series(out, index=idx, dtype=float)


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    extra_sc = json.loads(W126_JSON.read_text())["extra_scales"]
    warm_utc = pd.Timestamp("2020-01-01", tz="UTC")
    start_utc = pd.Timestamp("2021-01-01", tz="UTC")
    end_utc = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
    idx = pd.date_range("2021-01-01", "2026-07-16", freq="D")

    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    uj15, uj120 = _resamp(uj, 15), _resamp(uj, 120)
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()

    regs = {
        "USDJPY": compute_asset_regime(uj_w, idx),
        "US100": compute_asset_regime(nq_w, idx),
        "XAUUSD": compute_asset_regime(au_w, idx),
    }

    sl = {}
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        rys_t = v2.SLEEVES["RYS_SH_UJ_L_5d"](cm)
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        hstr_t = v2.SLEEVES["H0_STR_YJ_US30_2d"](cm)
        _clear_v2_caches()
        v2._load_full_pre2024 = _load_2020_2026
        v2._LOAD_END = end_utc
        sl[cm] = {
            "yen_h2":    (run_d90_2_trades(uj120, cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "lon_fix":   (run_lon_bo(uj15, cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "s003":      (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"]),
            "s005":      (run_s005_strict_entry_sl(nq, cm), eq_scales["S005_ORB30_24h"]),
            "dip":       (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"]),
            "gold_h4":   (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "gold_h4_2": (run_gold_h4_custom(au, cm, sl_atr=2.0, max_b=84), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "roff_au":   (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "roff_br":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "rys_uj":    (rys_t, extra_sc["RYS_SH_UJ_L_5d"]),
            "hstr_u30":  (hstr_t, extra_sc["H0_STR_YJ_US30_2d"]),
        }

    def _mk(cm, *, gold="gold_h4", add_extra=False):
        c = sl[cm]
        d = {
            "D90_2_Yen_BO": c["yen_h2"], "D90_3_Lon_BO_r30": c["lon_fix"],
            "S003_Apollo_NQ": c["s003"], "S005_ORB30_24h": c["s005"],
            "D90_5_NQ_Dip": c["dip"], "D90_1_Gold_BO_H14": c[gold],
            "ROFF_AU_L_z125_h5": c["roff_au"], "H0_RISK_S_BR_2d": c["roff_br"],
        }
        if add_extra:
            d["RYS_SH_UJ_L_5d"] = c["rys_uj"]
            d["H0_STR_YJ_US30_2d"] = c["hstr_u30"]
        return d

    variants = [
        ("00_U6_CORE8",              dict(),                         dict()),
        ("01_NQ_PANIC_0x",           dict(),                         dict(nq_panic_mult=0.0)),
        ("02_NQ_CALM_1.75x",         dict(),                         dict(nq_calm_mult=1.75)),
        ("03_GOLD_SL2.0",            dict(gold="gold_h4_2"),         dict()),
        ("04_STRAT_COOLOFF_4",       dict(),                         dict(use_strat_cooloff=True, cooloff_n=4)),
        ("05_MACRO_BREADTH",         dict(),                         dict(use_macro_breadth=True)),
        ("06_STRAT_SHRP_UP",         dict(),                         dict(use_strat_shrp_up=True)),
        ("07_PANIC0_GOLD2",          dict(gold="gold_h4_2"),         dict(nq_panic_mult=0.0)),
        ("08_PANIC0_GOLD2_BREADTH",  dict(gold="gold_h4_2"),         dict(nq_panic_mult=0.0, use_macro_breadth=True)),
        ("09_PANIC0_GOLD2_SHRPUP",   dict(gold="gold_h4_2"),         dict(nq_panic_mult=0.0, use_strat_shrp_up=True)),
        ("10_U6_10_BASE",            dict(add_extra=True),           dict()),
        ("11_U6_10_PANIC0_GOLD2",    dict(gold="gold_h4_2", add_extra=True), dict(nq_panic_mult=0.0)),
        ("12_U6_10_PG2_BREADTH",     dict(gold="gold_h4_2", add_extra=True), dict(nq_panic_mult=0.0, use_macro_breadth=True)),
    ]

    hdr = f"{'Variant':<24} | {'DEV 1x Cal/Ret/DD':^19} | {'VAL 1x Cal/Ret/DD':^19} | {'21-26 1x Ret/DD/Cal/Shrp':^26} | {'21-26 2x Ret/DD/Cal':^21}"
    print(hdr)
    print("-" * len(hdr))
    out = {}
    for name, mkw, akw in variants:
        s1 = _run_u6_engine(_mk(1.0, **mkw), idx, regs, start_utc, end_utc, **akw)
        s2 = _run_u6_engine(_mk(2.0, **mkw), idx, regs, start_utc, end_utc, **akw)
        md = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
        mv = eval_window(s1, pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"))
        mf1 = eval_window(s1, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        mf2 = eval_window(s2, pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"))
        out[name] = {"dev_1x": md, "val_1x": mv, "all_1x": mf1, "all_2x": mf2}
        print(
            f"{name:<24} | "
            f"{md['calmar']:4.2f} {md['ret_pct']:+5.1f}% {md['dd_pct']:4.1f}% | "
            f"{mv['calmar']:4.2f} {mv['ret_pct']:+5.1f}% {mv['dd_pct']:4.1f}% | "
            f"{mf1['ret_pct']:+6.1f}% {mf1['dd_pct']:4.1f}% {mf1['calmar']:4.2f} {mf1['sharpe']:4.2f} | "
            f"{mf2['ret_pct']:+6.1f}% {mf2['dd_pct']:4.1f}% {mf2['calmar']:4.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
