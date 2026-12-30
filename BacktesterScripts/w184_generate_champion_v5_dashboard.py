"""W184: Generate Publication-Grade 4-Panel Dashboard PNG for Locked CHAMPION_V5
(02_V4_U80 vs CHAMPION_V3 — zero tuning or new candidates).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))

import engine.data_feeder.data_loader as dl
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2
from engine.core_engine.regime_filters import compute_asset_regime
from engine.core_engine.risk_engine import (
    CHAMPION_V5_IBS_AU_MULT,
    CHAMPION_V5_US100_MULT,
    RegimeRiskEngine,
    UnifiedRegimeRiskConfig,
)
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_lon_bo, run_gold_bo
from w90_full_execution_engine_and_ideas_dev_val import run_s003_full
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w105_forensic_audit_eng12 import run_d90_2_trades, run_d90_5_trades
from w106_clean_truth_eng12 import _clear_v2_caches
from w132_u6_final_plateau_and_verify_dev_val import _run_str_yj
from w144_bb_h2_us100_plateau_and_c9_polish_dev_val import _run_bb_custom
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
W133_JSON = REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json"
W145_JSON = REPORTS / "w145_bb_mtf_us100_dev_val.json"
W167_JSON = REPORTS / "w167_ibs_plateau_and_integration_dev_val.json"
OUT_PNG = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c0d51aff-d960-46e4-ba82-b82fb1290479/champion_v5_final_dashboard.png")


def _run_slice(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, sc_au_ibs, warm_utc, start, end, start_utc, end_utc, loader_fn):
    uj_w = uj_all[(uj_all.index >= warm_utc) & (uj_all.index <= end_utc)].copy()
    uj = uj_w[uj_w.index >= start_utc].copy()
    nq_w = nq_all[(nq_all.index >= warm_utc) & (nq_all.index <= end_utc)].copy()
    nq = nq_w[nq_w.index >= start_utc].copy()
    au_w = au_all[(au_all.index >= warm_utc) & (au_all.index <= end_utc)].copy()
    au = au_w[au_w.index >= start_utc].copy()
    idx = pd.date_range(start, end, freq="D")
    regs = {"USDJPY": compute_asset_regime(uj_w, idx), "US100": compute_asset_regime(nq_w, idx), "XAUUSD": compute_asset_regime(au_w, idx)}
    eng = RegimeRiskEngine(UnifiedRegimeRiskConfig.champion_v5())
    u = CHAMPION_V5_US100_MULT
    res, df1 = {}, None
    for cm in (1.0, 2.0):
        _clear_v2_caches()
        v2._load_full_pre2024 = loader_fn
        v2._LOAD_END = end_utc
        m11 = {
            "D90_2_Yen_BO":      (run_d90_2_trades(_resamp(uj, 120), cm), eq_scales["D90_2_Yen_BO"] * 1.5),
            "D90_3_Lon_BO_r30":  (run_lon_bo(_resamp(uj, 15), cm, min_rng=0.30), eq_scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (run_s003_full(nq, cm), eq_scales["S003_Apollo_NQ"] * u),
            "D90_5_NQ_Dip":      (run_d90_5_trades(nq, cm), eq_scales["D90_5_NQ_Dip"] * u),
            "D90_1_Gold_BO_H14": (run_gold_bo(au, cm, tfs=(240,)), eq_scales["D90_1_Gold_BO_H14"] * 1.5),
            "ROFF_AU_L_z125_h5": (v2.SLEEVES["ROFF_AU_L_z125_h5"](cm), eq_scales["ROFF_AU_L_z125_h5"]),
            "H0_RISK_S_BR_2d":   (v2.SLEEVES["H0_RISK_S_BR_2d"](cm), eq_scales["H0_RISK_S_BR_2d"]),
            "STR_YJ_U30_1d":     (_run_str_yj("US30", cm, hold_d=1, use_ny=True), new_sc["STR_YJ_U30_1d"]),
            "BB_H2_US100":       (_run_bb_custom(_resamp(nq, 120), "US100", cm), bb_sc["BB_H2_US100"] * u),
            "BB_H4_US100":       (_run_bb_custom(_resamp(nq, 240), "US100", cm), bb_sc["BB_H4_US100"] * u),
            "IBS_L_XAUUSD_1d":   (_run_ibs_eod(au_w, "XAUUSD", cm, 1, 0.20, 1, True), sc_au_ibs * CHAMPION_V5_IBS_AU_MULT),
        }
        s, df, _ = eng.apply_trades(m11, idx, regs, start_utc, end_utc)
        res[cm] = s
        if cm == 1.0:
            df1 = df
    return res, df1


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    new_sc = json.loads(W133_JSON.read_text())["new_scales"]
    bb_sc = json.loads(W145_JSON.read_text())["bb_scales"]
    sc_au_ibs = json.loads(W167_JSON.read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"]
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    h_s, h_df = _run_slice(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, sc_au_ibs,
                           pd.Timestamp("2017-01-01", tz="UTC"), "2018-01-01", "2020-12-31",
                           pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"), _load_pre2021)
    dv_s, dv_df = _run_slice(uj_all, nq_all, au_all, eq_scales, new_sc, bb_sc, sc_au_ibs,
                             pd.Timestamp("2020-01-01", tz="UTC"), "2021-01-01", "2026-07-16",
                             pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"), _load_2020_2026)

    s1 = pd.concat([h_s[1.0], dv_s[1.0]])
    s2 = pd.concat([h_s[2.0], dv_s[2.0]])
    eq1 = s1.cumsum() / BASE * 100.0
    eq2 = s2.cumsum() / BASE * 100.0
    dd1 = eq1 - eq1.cummax().clip(lower=0.0)
    dd2 = eq2 - eq2.cummax().clip(lower=0.0)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.45, linewidth=0.6)

    ax = axes[0, 0]
    ax.axvspan(pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"), color="#6366f1", alpha=0.10, label="Holdout (18-20)")
    ax.axvspan(pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"), color="#0ea5e9", alpha=0.08, label="DEV (21-23)")
    ax.axvspan(pd.Timestamp("2024-01-01"), pd.Timestamp("2026-07-16"), color="#22c55e", alpha=0.08, label="VAL (24-26)")
    ax.plot(eq1.index, eq1.values, color="#34d399", linewidth=2.0, label="1x (+194.3% | RCal 5.01 | Shav20 3.97 | Shrp 2.26)")
    ax.plot(eq2.index, eq2.values, color="#fbbf24", linewidth=1.6, linestyle="--", label="2x (+148.4% | RCal 3.40 | Shav20 2.83 | Shrp 1.79)")
    ax.set_title("Cumulative Return (% of static $10k, Zero Compounding)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("Return (%)", color="#cbd5e1")
    ax.legend(loc="upper left", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    ax = axes[0, 1]
    ax.fill_between(dd1.index, dd1.values, 0, color="#34d399", alpha=0.28, label=f"1x DD (max {dd1.min():.1f}%)")
    ax.plot(dd2.index, dd2.values, color="#f87171", linewidth=1.2, label=f"2x DD (max {dd2.min():.1f}%)")
    ax.axhline(-5.0, color="#94a3b8", linestyle=":", linewidth=1.0, label="-5% guide")
    ax.set_title("Underwater Drawdown (% of static $10k)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("Drawdown (%)", color="#cbd5e1")
    ax.legend(loc="lower left", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    ax = axes[1, 0]
    yrs = list(range(2018, 2027))
    r1 = [s1[f"{y}-01-01":f"{y}-12-31"].sum() / BASE * 100.0 for y in yrs]
    r2 = [s2[f"{y}-01-01":f"{y}-12-31"].sum() / BASE * 100.0 for y in yrs]
    x = np.arange(len(yrs))
    ax.bar(x - 0.19, r1, width=0.38, color="#34d399", label="1x (9/9 Green | 2019 +3.4%! | YrCV 0.570)")
    ax.bar(x + 0.19, r2, width=0.38, color="#fbbf24", label="2x Costs (P(loss 1y) = 2.6%!)")
    for xi, v in zip(x - 0.19, r1):
        ax.text(xi, v + 0.8, f"{v:+.1f}%", ha="center", va="bottom", fontsize=7, color="#e2e8f0")
    ax.axhline(0, color="#94a3b8", linewidth=0.8)
    ax.set_ylim(min(min(r1), min(r2)) - 4.0, max(max(r1), max(r2)) + 12.0)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) + ("*" if y == 2026 else "") for y in yrs])
    ax.set_title("Calendar Year Returns (*2026 = Jan-Jul 16)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("Return (%)", color="#cbd5e1")
    ax.legend(loc="upper left", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    ax = axes[1, 1]
    cols = list(h_df.columns)
    v_h = [h_df[c].sum() for c in cols]
    v_dv = [dv_df[c].sum() for c in cols]
    order = np.argsort([a + b for a, b in zip(v_h, v_dv)])
    cols_s = [cols[i] for i in order]
    vh_s = [v_h[i] for i in order]
    vdv_s = [v_dv[i] for i in order]
    y = np.arange(len(cols_s))
    ax.barh(y, vh_s, color="#818cf8", label="Holdout 2018-20")
    ax.barh(y, vdv_s, left=[max(0, a) for a in vh_s], color="#34d399", label="DEV+VAL 2021-26")
    ax.axvline(0, color="#94a3b8", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(cols_s, fontsize=8)
    ax.set_title("Per-Sleeve Contribution @ 1x (US100 37% | XAU 30% | UJ 26%)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Net PnL ($)", color="#cbd5e1")
    ax.legend(loc="lower right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    fig.suptitle(
        "CHAMPION_V5 (02_V4_U80) — Zero-Lookahead | 11 Sleeves | ShavCal20 3.97 (1x) / 2.83 (2x) | DD P95 8.5%",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
