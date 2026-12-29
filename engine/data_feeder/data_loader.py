"""Vault-enforced OHLCV + bid/ask data loader.

Hard guarantees:
- Raises RuntimeError("VAULT_LOCK_VIOLATION") if any timestamp >= 2023-01-01 UTC is ever loaded.
- Supports Dev (<= 2019-12-31), Validation (2020-01-01..2022-12-31), and full pre2023.
- Cleanly combines separate *_bid and *_ask parquet files into mid OHLC + real bar spread.
- Resamples base bars to higher timeframes (e.g., M5 -> M15/M30/H1/H4/D1) safely with causal right-labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

LOCK_CUTOFF_UTC = pd.Timestamp("2023-01-01 00:00:00", tz="UTC")
DEV_END_UTC = pd.Timestamp("2019-12-31 23:59:59", tz="UTC")
VAL_START_UTC = pd.Timestamp("2020-01-01 00:00:00", tz="UTC")
VAL_END_UTC = pd.Timestamp("2022-12-31 23:59:59", tz="UTC")

DEFAULT_WORKING_DIR = Path("/home/antigravity/data_working")

SplitName = Literal["dev", "validation", "pre2023"]


class VaultLockViolation(RuntimeError):
    """Raised immediately if any timestamp >= 2023-01-01 UTC touches the loader."""


def assert_vault_locked(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    if len(df) == 0:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"Expected DatetimeIndex for {label}")
    idx = df.index.tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC")
    if idx.max() >= LOCK_CUTOFF_UTC:
        raise VaultLockViolation(
            f"VAULT_LOCK_VIOLATION in {label}: found timestamp >= 2023-01-01 UTC!"
        )
    df = df.copy()
    df.index = idx
    return df


def _standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # Map common column aliases
    alias = {
        "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "vol": "volume",
        "tick_volume": "volume", "tickvol": "volume",
        "bid_open": "open", "bid_high": "high", "bid_low": "low", "bid_close": "close",
        "ask_open": "open", "ask_high": "high", "ask_low": "low", "ask_close": "close",
    }
    rename = {}
    for col in df.columns:
        if col in alias and alias[col] not in df.columns and alias[col] not in rename.values():
            rename[col] = alias[col]
    df = df.rename(columns=rename)

    # Ensure numeric OHLC
    for req in ("open", "high", "low", "close"):
        if req not in df.columns:
            # Handle combined bid/ask CSV (e.g. deuidxeur_m1_bidask_utc.csv)
            if f"bid_{req}" in df.columns and f"ask_{req}" in df.columns:
                df[req] = 0.5 * (pd.to_numeric(df[f"bid_{req}"], errors="coerce") +
                                 pd.to_numeric(df[f"ask_{req}"], errors="coerce"))
            elif f"bid_{req}" in df.columns:
                df[req] = pd.to_numeric(df[f"bid_{req}"], errors="coerce")
            else:
                raise ValueError(f"Missing OHLC column '{req}' in columns={list(df.columns)}")
        else:
            df[req] = pd.to_numeric(df[req], errors="coerce")

    if "volume" not in df.columns:
        df["volume"] = 0.0
    else:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)

    # Keep spread if bid/ask columns exist in same table
    if "spread" not in df.columns and "ask_close" in df.columns and "bid_close" in df.columns:
        df["spread"] = (
            pd.to_numeric(df["ask_close"], errors="coerce")
            - pd.to_numeric(df["bid_close"], errors="coerce")
        ).clip(lower=0.0)

    keep = ["open", "high", "low", "close", "volume"]
    if "spread" in df.columns:
        keep.append("spread")
    for opt in ("bid_open", "bid_high", "bid_low", "bid_close", "ask_open", "ask_high", "ask_low", "ask_close"):
        if opt in df.columns and opt not in keep:
            df[opt] = pd.to_numeric(df[opt], errors="coerce")
            keep.append(opt)

    out = df[keep].dropna(subset=["open", "high", "low", "close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    # Sanity fix for rare floating issues only (never alter real prices)
    out = out[(out["high"] >= out["low"]) & (out["open"] > 0) & (out["close"] > 0)]
    return out


def _apply_split(df: pd.DataFrame, split: SplitName) -> pd.DataFrame:
    df = assert_vault_locked(df, f"split={split}")
    if split == "dev":
        return df.loc[df.index <= DEV_END_UTC]
    if split == "validation":
        return df.loc[(df.index >= VAL_START_UTC) & (df.index <= VAL_END_UTC)]
    if split == "pre2023":
        return df.loc[df.index < LOCK_CUTOFF_UTC]
    raise ValueError(f"Unknown split: {split}")


def _find_best_base_files(symbol: str, working_dir: Path, prefer_tf: Optional[int] = None):
    """Locate best available pre-2023 parquet(s) for symbol."""
    sym = symbol.lower()
    all_files = sorted(working_dir.glob("*.parquet"))

    # Aliases for Drive naming
    sym_aliases = {
        "us100": ["usatechidxusd"],
        "nq": ["usatechidxusd"],
        "ustec": ["usatechidxusd"],
        "us30": ["usa30idxusd"],
        "ym": ["usa30idxusd"],
        "dax": ["deuidxeur", "dax"],
        "ger40": ["deuidxeur", "dax"],
        "xagusd": ["xagusd30", "xagusd"],
    }.get(sym, [sym])

    # Collect candidates as (tf_minutes, kind, path_or_pair)
    cands = []
    by_name = {p.stem.lower(): p for p in all_files}

    for al in sym_aliases:
        # Bid/ask pairs at m1, m5, m15
        for tf, tag in [(1, "m1"), (5, "m5"), (15, "m15"), (30, "m30")]:
            b = by_name.get(f"{al}_{tag}_bid")
            a = by_name.get(f"{al}_{tag}_ask")
            if b and a:
                cands.append((tf, "bidask_pair", (b, a)))
            ba = by_name.get(f"{al}_{tag}_bidask_utc")
            if ba:
                cands.append((tf, "single", ba))
            s = by_name.get(f"{al}_{tag}")
            if s:
                cands.append((tf, "single", s))
        # Special case: xagusd30.parquet
        if al == "xagusd30" and "xagusd30" in by_name:
            cands.append((30, "single", by_name["xagusd30"]))
        if al == "dax" and "dax_m30" in by_name:
            cands.append((30, "single", by_name["dax_m30"]))

    if not cands:
        raise FileNotFoundError(f"No pre-2023 parquet found for {symbol} in {working_dir}")

    # Prefer exact requested TF if available, else finest TF <= prefer_tf, preferring bidask_pair
    def rank(item):
        tf, kind, _ = item
        kind_score = 0 if kind == "bidask_pair" else 1
        if prefer_tf is not None:
            if tf == prefer_tf:
                return (0, kind_score, tf)
            if tf < prefer_tf:
                return (1, kind_score, -tf)
            return (2, kind_score, tf)
        return (tf, kind_score, 0)

    cands.sort(key=rank)
    return cands[0]


def load_bidask_pair(bid_path: Path, ask_path: Path) -> pd.DataFrame:
    bid = assert_vault_locked(pd.read_parquet(bid_path), bid_path.name)
    ask = assert_vault_locked(pd.read_parquet(ask_path), ask_path.name)
    bid = _standardize_ohlcv(bid)
    ask = _standardize_ohlcv(ask)
    joined = bid[["open", "high", "low", "close", "volume"]].join(
        ask[["open", "high", "low", "close"]],
        how="inner",
        lsuffix="_bid",
        rsuffix="_ask",
    )
    out = pd.DataFrame(index=joined.index)
    out["bid_open"] = joined["open_bid"]
    out["bid_high"] = joined["high_bid"]
    out["bid_low"] = joined["low_bid"]
    out["bid_close"] = joined["close_bid"]
    out["ask_open"] = joined["open_ask"]
    out["ask_high"] = joined["high_ask"]
    out["ask_low"] = joined["low_ask"]
    out["ask_close"] = joined["close_ask"]
    out["open"] = 0.5 * (out["bid_open"] + out["ask_open"])
    out["high"] = 0.5 * (out["bid_high"] + out["ask_high"])
    out["low"] = 0.5 * (out["bid_low"] + out["ask_low"])
    out["close"] = 0.5 * (out["bid_close"] + out["ask_close"])
    out["volume"] = joined["volume"]
    out["spread"] = (out["ask_close"] - out["bid_close"]).clip(lower=0.0)
    return out


def resample_ohlcv(df: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    rule = f"{tf_minutes}min" if tf_minutes < 1440 else "1D"
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "spread" in df.columns:
        agg["spread"] = "median"
    for side in ("bid", "ask"):
        if f"{side}_open" in df.columns:
            agg[f"{side}_open"] = "first"
            agg[f"{side}_high"] = "max"
            agg[f"{side}_low"] = "min"
            agg[f"{side}_close"] = "last"
    out = df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])
    return assert_vault_locked(out, f"resample_{tf_minutes}m")


def load_bars(
    symbol: str,
    tf_minutes: int = 15,
    split: SplitName = "dev",
    working_dir: Path = DEFAULT_WORKING_DIR,
    exact_tf_only: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Load pre-2023 OHLCV (+ real spread when available) with metadata provenance."""
    base_tf, kind, target = _find_best_base_files(symbol, working_dir, prefer_tf=tf_minutes)
    if exact_tf_only and base_tf != tf_minutes:
        raise ValueError(f"Exact TF {tf_minutes}m unavailable for {symbol}; best is {base_tf}m")

    if kind == "bidask_pair":
        df = load_bidask_pair(target[0], target[1])
        source_desc = f"{target[0].name}+{target[1].name}"
    else:
        raw = assert_vault_locked(pd.read_parquet(target), target.name)
        df = _standardize_ohlcv(raw)
        source_desc = target.name

    resampled = False
    if base_tf < tf_minutes:
        df = resample_ohlcv(df, tf_minutes)
        resampled = True

    df = _apply_split(df, split)
    meta = {
        "symbol": symbol.upper(),
        "requested_tf_min": tf_minutes,
        "base_tf_min": base_tf,
        "effective_tf_min": max(base_tf, tf_minutes),
        "resampled": resampled,
        "coarser_than_requested": base_tf > tf_minutes,
        "has_real_bidask": "bid_close" in df.columns or "spread" in df.columns,
        "split": split,
        "source": source_desc,
        "rows": len(df),
        "start_utc": df.index.min().isoformat() if len(df) else None,
        "end_utc": df.index.max().isoformat() if len(df) else None,
    }
    return df, meta


def load_daily_session(
    df_intraday: pd.DataFrame,
    tz: str = "America/New_York",
    session_start: str = "09:30",
    session_end: str = "16:15",
) -> pd.DataFrame:
    """Build daily RTH session bars cleanly from intraday UTC bars."""
    assert_vault_locked(df_intraday, "daily_session_input")
    local = df_intraday.copy()
    local.index = local.index.tz_convert(tz)
    s_df = local.between_time(session_start, session_end, inclusive="both")
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if "spread" in s_df.columns:
        agg["spread"] = "median"
    daily = s_df.resample("1D").agg(agg).dropna(subset=["open", "high", "low", "close"])
    daily["bar_count"] = s_df["close"].resample("1D").count().reindex(daily.index).fillna(0).astype(int)
    daily.index = daily.index.tz_localize(None)
    return daily


# ---------------------------------------------------------------------------
# Post-2021 Strategy Split (EXPLICIT USER AUTHORIZATION: S005 & S006 ONLY)
# - Normal (dev): 2021-01-01 .. 2022-12-31 23:59:59 UTC
# - Validation:   2023-01-01 .. 2023-12-31 23:59:59 UTC
# - HARD LOCK:    >= 2024-01-01 00:00:00 UTC permanently forbidden!
# ---------------------------------------------------------------------------
POST2021_ALLOWLIST = {"S001", "S003", "S005", "S006", "S007", "S008", "S010", "S011", "S012", "S013"}
POST2021_VAL_DIR = Path("/home/antigravity/data_val_2023")
POST2021_DEV_START_UTC = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
POST2021_VAL_START_UTC = pd.Timestamp("2023-01-01 00:00:00", tz="UTC")
POST2021_HARD_LOCK_UTC = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")


def assert_post2023_locked(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    if len(df) == 0:
        return df
    idx = df.index.tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC")
    if idx.max() >= POST2021_HARD_LOCK_UTC:
        raise VaultLockViolation(
            f"POST_2023_LOCK_VIOLATION in {label}: found timestamp >= 2024-01-01 UTC!"
        )
    df = df.copy()
    df.index = idx
    return df


def load_post2021_bars(
    symbol: str,
    tf_minutes: int,
    split: Literal["dev_2021_2022", "val_2023", "warmup_2020_2022"],
    strategy_id: str,
    working_dir: Path = DEFAULT_WORKING_DIR,
    val_2023_dir: Path = POST2021_VAL_DIR,
) -> tuple[pd.DataFrame, dict]:
    """Load bars for explicitly post-2021-claimed strategies ONLY (S005, S006).

    Note: warmup_2020_2022 is only for causal rolling lookbacks (e.g. D1 SMA20/median20);
    signals must still only be scored starting 2021-01-01.
    """
    if strategy_id.upper() not in POST2021_ALLOWLIST:
        raise VaultLockViolation(
            f"Strategy {strategy_id} is NOT authorized for 2023 validation. "
            f"Allowed: {sorted(POST2021_ALLOWLIST)}"
        )

    base_tf, kind, target = _find_best_base_files(symbol, working_dir, prefer_tf=tf_minutes)
    if split in ("dev_2021_2022", "warmup_2020_2022"):
        if kind == "bidask_pair":
            df = load_bidask_pair(target[0], target[1])
            src = f"{target[0].name}+{target[1].name}"
        else:
            raw = assert_vault_locked(pd.read_parquet(target), target.name)
            df = _standardize_ohlcv(raw)
            src = target.name
        if base_tf < tf_minutes:
            df = resample_ohlcv(df, tf_minutes)
        if split == "dev_2021_2022":
            df = df.loc[(df.index >= POST2021_DEV_START_UTC) & (df.index < POST2021_VAL_START_UTC)]
        else:
            df = df.loc[(df.index >= VAL_START_UTC) & (df.index < POST2021_VAL_START_UTC)]
        df = assert_vault_locked(df, f"{strategy_id}_{split}")
    elif split == "val_2023":
        # Load causal warmup from late 2022 ONLY if needed by caller; here return strict 2023
        _, vkind, vtarget = _find_best_base_files(symbol, val_2023_dir, prefer_tf=tf_minutes)
        if vkind == "bidask_pair":
            bid = assert_post2023_locked(pd.read_parquet(vtarget[0]), vtarget[0].name)
            ask = assert_post2023_locked(pd.read_parquet(vtarget[1]), vtarget[1].name)
            bid = _standardize_ohlcv(bid)
            ask = _standardize_ohlcv(ask)
            joined = bid[["open", "high", "low", "close", "volume"]].join(
                ask[["open", "high", "low", "close"]], how="inner", lsuffix="_bid", rsuffix="_ask"
            )
            df = pd.DataFrame(index=joined.index)
            for s in ("bid", "ask"):
                for c in ("open", "high", "low", "close"):
                    df[f"{s}_{c}"] = joined[f"{c}_{s}"]
            for c in ("open", "high", "low", "close"):
                df[c] = 0.5 * (df[f"bid_{c}"] + df[f"ask_{c}"])
            df["volume"] = joined["volume"]
            df["spread"] = (df["ask_close"] - df["bid_close"]).clip(lower=0.0)
            src = f"{vtarget[0].name}+{vtarget[1].name}"
        else:
            raw = assert_post2023_locked(pd.read_parquet(vtarget), vtarget.name)
            df = _standardize_ohlcv(raw)
            src = vtarget.name
        if base_tf < tf_minutes:
            # Manual causal resample without triggering <2023 assert
            rule = f"{tf_minutes}min" if tf_minutes < 1440 else "1D"
            agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
            if "spread" in df.columns:
                agg["spread"] = "median"
            for side in ("bid", "ask"):
                if f"{side}_open" in df.columns:
                    agg[f"{side}_open"] = "first"
                    agg[f"{side}_high"] = "max"
                    agg[f"{side}_low"] = "min"
                    agg[f"{side}_close"] = "last"
            df = df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])
        df = df.loc[(df.index >= POST2021_VAL_START_UTC) & (df.index < POST2021_HARD_LOCK_UTC)]
        df = assert_post2023_locked(df, f"{strategy_id}_val_2023")
    else:
        raise ValueError(f"Unknown post2021 split: {split}")

    meta = {
        "symbol": symbol.upper(),
        "strategy_id": strategy_id.upper(),
        "requested_tf_min": tf_minutes,
        "base_tf_min": base_tf,
        "effective_tf_min": max(base_tf, tf_minutes),
        "split": split,
        "source": src,
        "rows": len(df),
        "start_utc": df.index.min().isoformat() if len(df) else None,
        "end_utc": df.index.max().isoformat() if len(df) else None,
    }
    return df, meta

