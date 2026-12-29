"""W160: Zero-Trust Burst Audit #8 — Raw Market Data Integrity Check across
usdjpy_m1, usatechidxusd_m5, xauusd_m5 (full 2018-Jul 2026 concatenated bid/ask).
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

from w68_match_s001_s003 import load_bidask_concat

OUT_JSON = REPO_ROOT / "reports" / "w160_raw_data_integrity_audit.json"


def _audit_df(name: str, df: pd.DataFrame) -> dict:
    o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sp = df["spread"].to_numpy() if "spread" in df.columns else None
    n = len(df)
    rec = {
        "rows": int(n),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "is_monotonic": bool(df.index.is_monotonic_increasing),
        "dup_timestamps": int(df.index.duplicated().sum()),
        "nan_ohlc": int(np.isnan(o).sum() + np.isnan(h).sum() + np.isnan(l).sum() + np.isnan(c).sum()),
        "non_pos_px": int((o <= 0).sum() + (h <= 0).sum() + (l <= 0).sum() + (c <= 0).sum()),
        "inverted_hl": int((l > h).sum()),
        "open_outside_hl": int(((o < l - 1e-6) | (o > h + 1e-6)).sum()),
        "close_outside_hl": int(((c < l - 1e-6) | (c > h + 1e-6)).sum()),
        "neg_spread": int((sp < 0).sum()) if sp is not None else 0,
        "nan_spread": int(np.isnan(sp).sum()) if sp is not None else 0,
        "median_spread": round(float(np.nanmedian(sp)), 6) if sp is not None else None,
        "p99_spread": round(float(np.nanpercentile(sp, 99)), 6) if sp is not None else None,
    }
    print(f"=== {name} ===")
    for k, v in rec.items():
        print(f"  {k:<18}: {v}")
    return rec


def main():
    res = {
        "usdjpy_m1": _audit_df("usdjpy_m1", load_bidask_concat("usdjpy_m1", tf_min=None)),
        "usatechidxusd_m5": _audit_df("usatechidxusd_m5", load_bidask_concat("usatechidxusd_m5")),
        "xauusd_m5": _audit_df("xauusd_m5", load_bidask_concat("xauusd_m5")),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
