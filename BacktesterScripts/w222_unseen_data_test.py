"""W222: one-shot unseen-data test of CHAMPION_V6 sleeves that need no NQ data.
Frozen sleeves, locked static scales, NO regime engine (no NQ pre-2018), 1x costs, $10k base."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
sys.path.insert(0, str(R)); sys.path.insert(0, str(R/"BacktesterScripts"))
import engine.data_feeder.data_loader as dl
dl.assert_post2023_locked = lambda df, label="": df
from engine.core_engine.champion_v6_book import ChampionV6Scales
from w68_match_s001_s003 import load_bidask_concat
from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
from w76_combined_11_book_2018_2026 import _resamp
from w87_cost_avoidance_top5_2021_2026 import run_gold_bo
from w105_forensic_audit_eng12 import run_d90_2_trades
from w180_ibss75_and_exit_ts_audit_dev_val import _run_ibs_eod
from w214_m1_truth_lon_bo_and_s003_audit import run_lon_bo_m1_truth
from w216_fixed_v6_shav20_final import _sanitize
BASE = 10000.0
T = lambda s: pd.Timestamp(s, tz="UTC")

def stats(tr, sc, a, b, label):
    def u(x):
        x = pd.Timestamp(x); return x.tz_localize("UTC") if x.tzinfo is None else x.tz_convert("UTC")
    rows = [(u(t.exit_time), float(t.net_pnl_usd)*sc) for t in tr]
    rows = [(e, p) for e, p in rows if T(a) <= e <= T(b+" 23:59:59")]
    if not rows: return {"n": 0}
    p = np.array([r[1] for r in rows]); eq = np.cumsum(p)
    dd = (np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()
    yrs = max((pd.Timestamp(b)-pd.Timestamp(a)).days/365.25, 1e-9)
    gp, gl = p[p > 0].sum(), -p[p < 0].sum()
    ex = pd.Series(p, index=pd.DatetimeIndex([r[0] for r in rows]).tz_convert(None))
    byyr = (ex.groupby(ex.index.year).sum()/BASE*100).round(2).to_dict()
    return {"n": len(p), "net_usd": round(p.sum(), 2), "ret_pct": round(p.sum()/BASE*100, 2), "per_yr_pct": round(p.sum()/BASE*100/yrs, 2),
            "maxdd_pct": round(dd/BASE*100, 2), "pf": round(gp/gl, 2) if gl else None, "win_pct": round((p > 0).mean()*100, 1),
            "calmar": round(p.sum()/BASE*100/yrs/(dd/BASE*100), 2) if dd > 0 else None, "by_year_pct": byyr}

def run(uj, au, a, b, warm, sc, which):
    uj_w = _sanitize(uj[(uj.index >= T(warm)) & (uj.index <= T(b+" 23:59:59"))])
    ujs = uj_w[uj_w.index >= T(a)]
    au_w = au[(au.index >= T(warm)) & (au.index <= T(b+" 23:59:59"))]
    aus = au_w[au_w.index >= T(a)]
    out = {}
    jobs = {
     "D90_2_Yen_BO": lambda: run_d90_2_trades(_resamp(ujs, 120), 1.0),
     "D90_3_Lon_BO_r30": lambda: run_lon_bo_m1_truth(ujs, 1.0, min_rng=0.30, check_same_m1_sl=False),
     "D90_1_Gold_BO_H14": lambda: run_gold_bo(aus, 1.0, tfs=(240,)),
     "IBS_L_XAUUSD_1d": lambda: _run_ibs_eod(au_w, "XAUUSD", 1.0, 1, 0.20, 1, True)}
    for k in which:
        try: out[k] = stats(jobs[k](), sc[k], a, b, k)
        except Exception as e: out[k] = {"error": repr(e)[:200]}
    return out

_unlock()
sc = ChampionV6Scales.load_locked().effective_scales()
uj = load_bidask_concat("usdjpy_m1", tf_min=None); au = load_bidask_concat("xauusd_m5")
print("uj", uj.index.min(), uj.index.max(), "au", au.index.min(), au.index.max())
res = {}
res["PRE2018_USDJPY_2016-07..2017-12"] = run(uj, au, "2016-07-01", "2017-12-31", "2016-01-04", sc, ["D90_2_Yen_BO", "D90_3_Lon_BO_r30"])
res["PRE2018_GOLD_2012..2017"] = run(uj, au, "2012-01-01", "2017-12-31", "2011-01-03", sc, ["D90_1_Gold_BO_H14", "IBS_L_XAUUSD_1d"])
res["TAIL_USDJPY_2026-07-17..08-14"] = run(uj, au, "2026-07-17", "2026-08-14", "2026-05-01", sc, ["D90_2_Yen_BO", "D90_3_Lon_BO_r30"])
print(json.dumps(res, indent=1))
(R/"reports"/"w222_unseen_data_test.json").write_text(json.dumps(res, indent=1))
