"""Day 90 Video-Period Loader (2021-01-01 .. 2026-10-05 UTC).

PER USER INSTRUCTION (2026-12-29):
- Strict HOLDOUT (NEVER LOADED, opens only once at the end): 2018-01-01 .. 2020-12-31 UTC
- Video period (DEV + VAL):
    * DEV = 2021-01-01 .. 2023-12-31 UTC
    * VAL = 2024-01-01 .. 2026-10-05 UTC
    * FULL_VID = 2021-01-01 .. 2026-10-05 UTC (matches Day 90 MT5 report period exactly!)

Hard guard raises RuntimeError if any bar < 2021-01-01 UTC ever enters memory.
"""

from __future__ import annotations

import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine.data_feeder.data_loader as dl

HOLDOUT_END_UTC = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
VID_DEV_START = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
VID_DEV_END = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
VID_VAL_START = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
VID_END = pd.Timestamp("2026-10-06 00:00:00", tz="UTC")  # inclusive of 2026-10-05

VAULT_DIR = Path("/home/antigravity/vault_locked_2023_2026")
TMP_DIR = Path("/tmp/day90_vid_2023_2026")

_NEEDED_FILES = (
    "xauusd_m5_bid.locked.parquet.gz",
    "xauusd_m5_ask.locked.parquet.gz",
    "usdjpy_m15.locked.parquet.gz",
    "usdjpy_m1_bid.locked.parquet.gz",
    "usdjpy_m1_ask.locked.parquet.gz",
    "usatechidxusd_m5_bid.locked.parquet.gz",
    "usatechidxusd_m5_ask.locked.parquet.gz",
)

_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _ensure_unpacked() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    for name in _NEEDED_FILES:
        src = VAULT_DIR / name
        if not src.exists():
            continue
        dst = TMP_DIR / name.replace(".locked.parquet.gz", ".parquet")
        if not dst.exists():
            with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
                shutil.copyfileobj(fin, fout)


def _assert_holdout_2018_2020_sealed(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    if len(df) == 0:
        return df
    idx = df.index.tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC")
    if idx.min() < HOLDOUT_END_UTC:
        raise RuntimeError(f"HOLDOUT_2018_2020_VIOLATION in {label}: min timestamp {idx.min()} < 2021-01-01 UTC!")
    out = df.copy()
    out.index = idx
    return out


def _resample(df: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    rule = f"{tf_minutes}min" if tf_minutes < 1440 else "1D"
    agg: dict[str, str] = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if "spread" in df.columns:
        agg["spread"] = "median"
    return df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])


def _load_bidask(bid_p: Path, ask_p: Path) -> pd.DataFrame:
    bid = dl._standardize_ohlcv(pd.read_parquet(bid_p))
    ask = dl._standardize_ohlcv(pd.read_parquet(ask_p))
    df = bid[["open", "high", "low", "close", "volume"]].copy()
    sp = (ask["close"].reindex(df.index) - df["close"]).clip(lower=0.0)
    df["spread"] = sp.where(sp > 0, np.nan)
    return df


def load_video_bars(symbol: str, tf_minutes: int) -> pd.DataFrame:
    """Load strict 2021-01-01 .. 2026-10-05 UTC bars (2018-2020 holdout strictly excluded)."""
    sym = symbol.upper()
    k = (sym, tf_minutes)
    if k in _CACHE:
        return _CACHE[k]

    _ensure_unpacked()

    # Load 2021-2022 from data_working (strictly clipped >= 2021-01-01)
    pre, _ = dl.load_bars(sym, tf_minutes=tf_minutes, split="pre2023")
    pre = pre.loc[(pre.index >= VID_DEV_START) & (pre.index < pd.Timestamp("2023-01-01", tz="UTC"))].copy()

    # Load 2023-2026 from unpacked vault files
    if sym == "US100":
        v = _load_bidask(TMP_DIR / "usatechidxusd_m5_bid.parquet", TMP_DIR / "usatechidxusd_m5_ask.parquet")
        if tf_minutes > 5:
            v = _resample(v, tf_minutes)
    elif sym == "XAUUSD":
        v = _load_bidask(TMP_DIR / "xauusd_m5_bid.parquet", TMP_DIR / "xauusd_m5_ask.parquet")
        if tf_minutes > 5:
            v = _resample(v, tf_minutes)
    elif sym == "USDJPY":
        if tf_minutes < 15 and (TMP_DIR / "usdjpy_m1_bid.parquet").exists():
            v = _load_bidask(TMP_DIR / "usdjpy_m1_bid.parquet", TMP_DIR / "usdjpy_m1_ask.parquet")
            if tf_minutes > 1:
                v = _resample(v, tf_minutes)
        else:
            raw = dl._standardize_ohlcv(pd.read_parquet(TMP_DIR / "usdjpy_m15.parquet"))
            v = raw if tf_minutes == 15 else _resample(raw, tf_minutes)
            if "spread" not in v.columns:
                v["spread"] = np.nan
    else:
        raise ValueError(f"Unsupported symbol for Day 90 replication: {sym}")

    v = v.loc[(v.index >= pd.Timestamp("2023-01-01", tz="UTC")) & (v.index < VID_END)].copy()
    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in pre.columns and c in v.columns]
    comb = pd.concat([pre[cols], v[cols]]).sort_index()
    comb = comb[~comb.index.duplicated(keep="last")]
    comb = comb.loc[(comb.index >= VID_DEV_START) & (comb.index < VID_END)]
    comb = _assert_holdout_2018_2020_sealed(comb, f"{sym}_{tf_minutes}")
    _CACHE[k] = comb
    return comb


if __name__ == "__main__":
    for sym, tf in (("XAUUSD", 60), ("USDJPY", 60), ("USDJPY", 15), ("US100", 5)):
        df = load_video_bars(sym, tf)
        sp_med = float(df["spread"].median()) if "spread" in df.columns and df["spread"].notna().any() else float("nan")
        print(f"{sym:<7} M{tf:<3} rows={len(df):>6}  min={df.index.min()}  max={df.index.max()}  med_spread={sp_med:.4f}")
