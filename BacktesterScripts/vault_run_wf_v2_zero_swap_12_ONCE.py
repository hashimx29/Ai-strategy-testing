"""ONE-SHOT, USER-AUTHORISED, BLINDED vault run (2024-01-01 .. end of data) of frozen WF_V2_ZERO_SWAP_12.

User instruction (2026-12-29): run once, never show or research the numbers, report ONLY a grade
(GOOD / DECENT / BAD / WORSE). Weights are the frozen eff_mults from reports/dev_frozen_wf_v2_pre_val.json.
Zero edits to sleeves, weights or costs. Only a grade + a data-validity flag is printed/saved.

Pre-registered grade rule (written BEFORE running; static lots, $100 base, 1x normal costs, 2024+):
  GOOD   : monthly >= +2.0%  and maxDD <= 15%
  DECENT : monthly >= +1.0%  and maxDD <= 25%
  BAD    : monthly >  0.0%   (anything else positive)
  WORSE  : monthly <= 0.0%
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

from engine.core_engine.execution_costs import ExecutionEngine  # noqa: F401
from engine.core_engine.position_manager import PositionManager  # noqa: F401
from engine.data_feeder.data_loader import load_bars  # noqa: F401
import engine.data_feeder.data_loader as dl
from BacktesterScripts.goal_holdout_2022_2023 import _clip
import BacktesterScripts.val_blind_wf_v2_2022_2023 as v2

VAULT = Path("/home/antigravity/vault_locked_2023_2026")
TMP = Path("/tmp/vault_unlock_once")
START = pd.Timestamp("2024-01-01", tz="UTC")
END = pd.Timestamp("2027-01-01", tz="UTC")
OUT = REPO_ROOT / "reports" / "vault_once_wf_v2_zero_swap_12_GRADE_ONLY.json"

# authorised bypass of the 2024 hard lock for THIS process only
dl.assert_post2023_locked = lambda df, label="": df
dl.POST2021_HARD_LOCK_UTC = END
dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}

_FC: dict = {}


def _unlock() -> None:
    TMP.mkdir(exist_ok=True)
    for f in VAULT.glob("*.locked.parquet.gz"):
        dst = TMP / f.name.replace(".locked.parquet.gz", ".parquet")
        if not dst.exists():
            with gzip.open(f, "rb") as a, open(dst, "wb") as b:
                shutil.copyfileobj(a, b)


def _load_all(sym: str, tf: int, sid: str) -> pd.DataFrame:
    k = (sym, tf)
    if k in _FC:
        return _FC[k]
    pre, _ = load_bars(sym, tf, "pre2023")
    pre = pre[pre.index >= pd.Timestamp("2017-01-01", tz="UTC")].copy()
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


def main() -> None:
    _unlock()
    v2._load_full_pre2024 = _load_all
    v2._LOAD_END = END
    v2._BC.clear(); v2._DC.clear(); v2._WC.clear(); v2._SC.clear(); v2._SB.clear()

    frozen = json.loads((REPO_ROOT / "reports" / "dev_frozen_wf_v2_pre_val.json").read_text())
    em = frozen["ports_max_yrdd_995"]["WF_V2_ZERO_SWAP_12"]["eff_mults"]

    last = max(_load_all(s, 60, "S008").index.max() for s in ("US100", "US30"))
    days = pd.date_range(START.strftime("%Y-%m-%d"), (last - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), freq="D", tz="UTC")

    tr = {c: _clip(v2.SLEEVES[c](1.0), START, END, True) for c in em}
    s = sum(v2._daily(tr[c], days) * m for c, m in em.items())
    n_tr = sum(len(t) for t in tr.values())

    yrs = len(s) / 365.25
    monthly = float(s.sum()) / yrs / 12.0
    eq = s.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max())

    if monthly <= 0:
        grade = "WORSE"
    elif monthly >= 2.0 and dd <= 15:
        grade = "GOOD"
    elif monthly >= 1.0 and dd <= 25:
        grade = "DECENT"
    else:
        grade = "BAD"
    valid = bool(n_tr >= 100 and yrs >= 2.0)
    OUT.write_text(json.dumps({"grade": grade, "data_valid": valid}, indent=1))
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"GRADE: {grade} | data_valid: {valid}")


if __name__ == "__main__":
    main()
