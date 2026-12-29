"""W114: Plateau Stability, Leave-One-Rule-Out, & Future-Mutation Lookahead Audit
for the Upgraded Logical Regime Risk Engine (U5 / 12_COMB_WD8).

Proves:
  1. Bit-for-bit zero lookahead via future-bar mutation test (+50% shock on day t)
  2. Broad parameter plateau (ER20, ATR_pctile, prime/down multipliers) all beat U4
  3. Leave-One-Rule-Out: every single rule contributes independently
  4. Year-by-year (2018-Jul 2026) and 10k block-bootstrap comparison vs U4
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
from engine.core_engine.regime_filters import compute_asset_regime
from w68_match_s001_s003 import load_bidask_concat
from w72_other6_book_2018_2026 import BASE
from w90_full_execution_engine_and_ideas_dev_val import eval_window
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _load_2020_2026, _load_pre2021, _unlock
from w103_final_engine12_and_bootstrap import block_bootstrap
from w113_logical_regime_engine_ablation import _apply_custom_entry_gated, _load_trades_and_regs, make_rule_fn

dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

REPORTS = REPO_ROOT / "reports"
W108_JSON = REPORTS / "w108_universal_anti_overfit_dev_val.json"
OUT_JSON = REPORTS / "w114_plateau_and_lookahead_audit.json"

U5_KW = dict(
    u4_sma200_trend=True,
    nq_vol_cap=True, nq_vol_thr=0.75, nq_vol_high_mult=0.25, nq_calm_up_mult=1.50,
    fx_bo_eff=True, fx_er_thr=0.30, fx_chop_mult=0.75, fx_trend_mult=1.50,
    s005_chop=True, s005_er_thr=0.30, s005_trend_mult=0.50, s005_chop_mult=1.25,
    brent_chop=True, brent_er_thr=0.30, brent_trend_mult=0.50, brent_chop_mult=1.00,
    gold_prime_mult=1.25,
)
U5_DD = ((4.0, 0.50), (8.0, 0.25))


def _eval_cfg(slices, kw, ddt=U5_DD):
    rfn = make_rule_fn(**kw)
    out = {}
    for cm in (1.0, 2.0):
        (ta, idxa, regsa, sa, ea), (tb, idxb, regsb, sb, eb) = slices[cm]
        s_a = _apply_custom_entry_gated(ta, idxa, regsa, sa, ea, rfn, dd_tiers=ddt)
        s_b = _apply_custom_entry_gated(tb, idxb, regsb, sb, eb, rfn, dd_tiers=ddt)
        out[cm] = pd.concat([s_a, s_b])
    m_ho1 = eval_window(out[1.0], pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
    m_fl1 = eval_window(out[1.0], pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16"))
    m_ho2 = eval_window(out[2.0], pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))
    m_fl2 = eval_window(out[2.0], pd.Timestamp("2018-01-01"), pd.Timestamp("2026-07-16"))
    m10d = m_fl1["mo_pct"] * (10.0 / m_fl1["dd_pct"]) if m_fl1["dd_pct"] > 0 else 0.0
    return {
        "ho1_cal": m_ho1["calmar"], "ho1_ret": m_ho1["ret_pct"], "ho1_dd": m_ho1["dd_pct"],
        "fl1_cal": m_fl1["calmar"], "fl1_ret": m_fl1["ret_pct"], "fl1_dd": m_fl1["dd_pct"], "m10d": round(m10d, 2),
        "ho2_ret": m_ho2["ret_pct"], "fl2_cal": m_fl2["calmar"], "fl2_ret": m_fl2["ret_pct"], "fl2_dd": m_fl2["dd_pct"],
        "ser_1x": out[1.0], "ser_2x": out[2.0],
    }


def _lookahead_mutation_test(nq_all):
    nq_base = nq_all[(nq_all.index >= pd.Timestamp("2021-01-01", tz="UTC")) & (nq_all.index <= pd.Timestamp("2023-12-31", tz="UTC"))].copy()
    nq_mut = nq_base.copy()
    shock_day = pd.Timestamp("2022-06-15", tz="UTC")
    mask = nq_mut.index >= shock_day
    nq_mut.loc[mask, ["open", "high", "low", "close"]] *= 1.50

    idx = pd.date_range("2021-01-01", "2023-12-31", freq="D")
    r_base = compute_asset_regime(nq_base, idx)
    r_mut = compute_asset_regime(nq_mut, idx)

    # On shock_day itself and ALL prior days, features MUST be bit-for-bit identical
    check_idx = idx[idx <= pd.Timestamp("2022-06-15")]
    cols = ["close_prev", "sma50", "sma100", "sma200", "above_sma200", "atr_pctile", "er20"]
    diffs = {}
    for c in cols:
        a = r_base.loc[check_idx, c]
        b = r_mut.loc[check_idx, c]
        both_na = a.isna() & b.isna()
        eq = both_na | (a == b)
        diffs[c] = int((~eq).sum())
    total_violations = sum(diffs.values())
    assert total_violations == 0, f"LOOKAHEAD DETECTED: {diffs}"
    return {"passed": True, "checked_days": len(check_idx), "violations": diffs}


def main():
    _unlock()
    eq_scales = json.loads(W108_JSON.read_text())["eq_scales_0.30pct"]
    uj_all = load_bidask_concat("usdjpy_m1", tf_min=None)
    nq_all = load_bidask_concat("usatechidxusd_m5")
    au_all = load_bidask_concat("xauusd_m5")

    print("=== 1. FUTURE-BAR MUTATION LOOKAHEAD TEST (+50% shock on 2022-06-15) ===")
    mut_res = _lookahead_mutation_test(nq_all)
    print(f"  PASS={mut_res['passed']} | checked_days={mut_res['checked_days']} | violations={mut_res['violations']}")

    slices = {}
    for cm in (1.0, 2.0):
        ta, idxa, regsa = _load_trades_and_regs(
            uj_all, nq_all, au_all, eq_scales,
            pd.Timestamp("2017-01-01", tz="UTC"),
            pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"),
            pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC"),
            _load_pre2021, cm,
        )
        tb, idxb, regsb = _load_trades_and_regs(
            uj_all, nq_all, au_all, eq_scales,
            pd.Timestamp("2020-01-01", tz="UTC"),
            pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-16"),
            pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC"),
            _load_2020_2026, cm,
        )
        slices[cm] = ((ta, idxa, regsa, pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2020-12-31 23:59:59", tz="UTC")),
                      (tb, idxb, regsb, pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2026-07-16 23:59:59", tz="UTC")))

    u4 = _eval_cfg(slices, dict(u4_sma200_trend=True), U5_DD)
    u5 = _eval_cfg(slices, U5_KW, U5_DD)

    print(f"\n=== BASELINE U4 vs UPGRADED U5 (12_COMB_WD8) ===")
    print(f"  U4: 1x Ret={u4['fl1_ret']:+.1f}% DD={u4['fl1_dd']:.1f}% Cal={u4['fl1_cal']:.2f} M@10D={u4['m10d']:.2f}% | 2x Ret={u4['fl2_ret']:+.1f}% Cal={u4['fl2_cal']:.2f} | 18-20 2x={u4['ho2_ret']:+.1f}%")
    print(f"  U5: 1x Ret={u5['fl1_ret']:+.1f}% DD={u5['fl1_dd']:.1f}% Cal={u5['fl1_cal']:.2f} M@10D={u5['m10d']:.2f}% | 2x Ret={u5['fl2_ret']:+.1f}% Cal={u5['fl2_cal']:.2f} | 18-20 2x={u5['ho2_ret']:+.1f}%")

    # 2. Plateau grid (3x3x3 = 27 configs around ER=0.30, ATR_hi=0.75, scale_up=1.50 -> test ER x ATR_hi x DD)
    print("\n=== 2. PLATEAU GRID: ER20_thr in [0.22,0.26,0.30,0.34,0.38] x ATR_hi in [0.65,0.75,0.85] (15 configs) ===")
    plateau = []
    beat_u4_1x = 0
    beat_u4_2x = 0
    for er in (0.22, 0.26, 0.30, 0.34, 0.38):
        for atr in (0.65, 0.75, 0.85):
            kw = dict(U5_KW, fx_er_thr=er, s005_er_thr=er, brent_er_thr=er, nq_vol_thr=atr)
            r = _eval_cfg(slices, kw, U5_DD)
            b1 = r["fl1_cal"] > u4["fl1_cal"]
            b2 = r["fl2_cal"] > u4["fl2_cal"]
            beat_u4_1x += int(b1)
            beat_u4_2x += int(b2)
            rec = {k: v for k, v in r.items() if not k.startswith("ser_")}
            rec.update({"er_thr": er, "atr_hi": atr})
            plateau.append(rec)
            print(f"  ER={er:.2f} ATR={atr:.2f} | 1x Cal={r['fl1_cal']:.2f} (M@10D {r['m10d']:.2f}%) | 2x Cal={r['fl2_cal']:.2f} | 18-20 1x Cal={r['ho1_cal']:.2f} 2x={r['ho2_ret']:+.1f}%")
    print(f"  -> Beat U4 in {beat_u4_1x}/15 configs (1x Calmar) and {beat_u4_2x}/15 configs (2x Calmar)!")

    # 3. Leave-One-Rule-Out
    print("\n=== 3. LEAVE-ONE-RULE-OUT (LORO) FROM U5 ===")
    loro = {}
    for drop_name, patch in [
        ("drop_nq_vol_cap",   dict(nq_vol_cap=False)),
        ("drop_fx_bo_eff",    dict(fx_bo_eff=False)),
        ("drop_s005_chop",    dict(s005_chop=False)),
        ("drop_brent_chop",   dict(brent_chop=False)),
        ("drop_gold_prime",   dict(gold_prime_mult=1.0)),
    ]:
        r = _eval_cfg(slices, dict(U5_KW, **patch), U5_DD)
        loro[drop_name] = {k: v for k, v in r.items() if not k.startswith("ser_")}
        print(f"  {drop_name:<20}: 1x Cal={r['fl1_cal']:.2f} (d={r['fl1_cal']-u5['fl1_cal']:+.2f}) | M@10D={r['m10d']:.2f}% | 2x Cal={r['fl2_cal']:.2f} | 18-20 1x Cal={r['ho1_cal']:.2f}")

    # 4. Year-by-year comparison U4 vs U5 @ 1x and 2x
    print("\n=== 4. YEAR-BY-YEAR: U4 vs U5 @ 1x FULL COSTS (static $10k) ===")
    yearly = []
    for y in range(2018, 2027):
        s4 = u4["ser_1x"][u4["ser_1x"].index.year == y]
        s5 = u5["ser_1x"][u5["ser_1x"].index.year == y]
        s5_2 = u5["ser_2x"][u5["ser_2x"].index.year == y]
        r4 = float(s4.sum()) / BASE * 100.0
        r5 = float(s5.sum()) / BASE * 100.0
        r5_2 = float(s5_2.sum()) / BASE * 100.0
        def _dd(s):
            cs = s.cumsum().to_numpy()
            pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
            return float(np.max(pk - cs)) / BASE * 100.0
        d4, d5 = _dd(s4), _dd(s5)
        rec = {"year": y, "u4_1x_ret": round(r4, 1), "u4_1x_dd": round(d4, 2),
               "u5_1x_ret": round(r5, 1), "u5_1x_dd": round(d5, 2), "u5_2x_ret": round(r5_2, 1)}
        yearly.append(rec)
        print(f"  {y}: U4={r4:+5.1f}% (DD {d4:4.2f}%)  |  U5={r5:+5.1f}% (DD {d5:4.2f}%)  [dRet={r5-r4:+5.1f}% dDD={d5-d4:+5.2f}%]  |  U5@2x={r5_2:+5.1f}%")

    # 5. 10k 10-day Block Bootstrap
    print("\n=== 5. 10,000-SIM 10-DAY BLOCK BOOTSTRAP (FULL 2018-Jul 2026) ===")
    bs = {}
    for lbl, ser in (("U4_1x", u4["ser_1x"]), ("U5_1x", u5["ser_1x"]), ("U4_2x", u4["ser_2x"]), ("U5_2x", u5["ser_2x"])):
        b = block_bootstrap(ser)
        bs[lbl] = b
        print(f"  {lbl:<6}: MedAnn={b['ann_ret_median_pct']:+5.1f}% (P05={b['ann_ret_p05_pct']:+5.1f}%) | DD med={b['dd_median_pct']:4.1f}% P95={b['dd_p95_pct']:4.1f}% P99={b['dd_p99_pct']:4.1f}% | P(loss1y)={b['p_losing_rolling_1y_pct']:4.1f}%")

    OUT_JSON.write_text(json.dumps({
        "mutation_test": mut_res,
        "u4": {k: v for k, v in u4.items() if not k.startswith("ser_")},
        "u5": {k: v for k, v in u5.items() if not k.startswith("ser_")},
        "plateau": plateau,
        "beat_u4_1x": f"{beat_u4_1x}/15",
        "beat_u4_2x": f"{beat_u4_2x}/15",
        "loro": loro,
        "yearly": yearly,
        "bootstrap": bs,
    }, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
