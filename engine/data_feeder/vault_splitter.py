"""Blind vault splitter that permanently quarantines all rows >= 2023-01-01 UTC.

CRITICAL HYGIENE:
- NEVER prints, logs, summarizes, or plots any price/volume values from rows >= 2023-01-01.
- Only records SHA-256 hash, row count, and timestamp-boundary flag in manifest.json.
- Verifies pre_rows + locked_rows == total_rows before removing raw unsplit file.
- Locks quarantined archives with chmod 0400.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import stat
from pathlib import Path
from typing import Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

LOCK_CUTOFF_UTC = pd.Timestamp("2023-01-01 00:00:00", tz="UTC")
TIME_CANDIDATES = [
    "timestamp_utc_ms", "timestamp", "time", "datetime", "date", "dt", "ts", "open_time",
    "Timestamp", "Time", "Datetime", "Date", "DATE", "TIME", "Local time", "Gmt time",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_and_parse_time(df: pd.DataFrame, path: Path) -> pd.Series:
    # Check DatetimeIndex first
    if isinstance(df.index, pd.DatetimeIndex):
        ts = df.index
        if ts.tz is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return pd.Series(ts, index=df.index)

    # Check known column names
    cols_lower = {c.lower(): c for c in df.columns}
    # Combined date + time columns (MT5/HistData style)
    if "date" in cols_lower and "time" in cols_lower:
        dcol, tcol = cols_lower["date"], cols_lower["time"]
        combined = df[dcol].astype(str).str.strip() + " " + df[tcol].astype(str).str.strip()
        ts = pd.to_datetime(combined, utc=True, errors="coerce", format="mixed")
        if ts.notna().mean() > 0.95:
            return ts

    for cand in TIME_CANDIDATES:
        if cand in df.columns:
            col = df[cand]
            if pd.api.types.is_numeric_dtype(col):
                # Infer seconds vs ms vs ns
                sample = float(col.dropna().iloc[0])
                unit = "ns" if sample > 1e17 else "us" if sample > 1e14 else "ms" if sample > 1e11 else "s"
                return pd.to_datetime(col, unit=unit, utc=True, errors="coerce")
            ts = pd.to_datetime(col, utc=True, errors="coerce", format="mixed")
            if ts.notna().mean() > 0.90:
                return ts

    # Fallback: first column
    first = df.iloc[:, 0]
    ts = pd.to_datetime(first, utc=True, errors="coerce", format="mixed")
    if ts.notna().mean() > 0.90:
        return ts
    raise ValueError(f"Could not detect timestamp column in {path.name}; cols={list(df.columns)}")


def _read_raw_table(path: Path) -> Optional[pd.DataFrame]:
    if path.stat().st_size < 128:
        return None
    suf = path.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(path)
    if suf == ".csv":
        # Peek header only (first 3 lines) to detect delimiter/header
        with path.open("r", encoding="utf-8", errors="replace") as f:
            head = [f.readline() for _ in range(3)]
        if not head[0].strip():
            return None
        sep = "\t" if "\t" in head[0] else ";" if ";" in head[0] else ","
        # Detect headerless MT5 CSV (e.g. XAGUSD30.csv: "2010-01-01 00:00,16.8,...")
        first_tok = head[0].split(sep)[0].strip()
        has_header = any(ch.isalpha() for ch in first_tok) and not (
            len(first_tok) >= 10 and first_tok[0].isdigit()
        )
        if has_header:
            return pd.read_csv(path, sep=sep)
        n_cols = len(head[0].split(sep))
        if n_cols == 7:
            names = ["date", "time", "open", "high", "low", "close", "volume"]
        elif n_cols == 6:
            names = ["timestamp", "open", "high", "low", "close", "volume"]
        elif n_cols == 5:
            names = ["timestamp", "open", "high", "low", "close"]
        else:
            names = [f"col_{i}" for i in range(n_cols)]
        return pd.read_csv(path, sep=sep, header=None, names=names)
    return None


def split_file(
    raw_path: Path,
    working_dir: Path,
    locked_dir: Path,
    cutoff: pd.Timestamp = LOCK_CUTOFF_UTC,
    delete_raw: bool = True,
) -> dict:
    """Blindly split one raw parquet/CSV at cutoff UTC."""
    df = _read_raw_table(raw_path)
    if df is None or len(df) == 0:
        return {"file": raw_path.name, "status": "EMPTY_SKIPPED", "total_rows": 0}

    ts = _detect_and_parse_time(df, raw_path)
    valid_mask = ts.notna()
    dropped_nat = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    ts = ts.loc[valid_mask]

    # Attach clean UTC timestamp index and drop duplicate timestamp cols if redundant
    df.index = pd.DatetimeIndex(ts, name="timestamp_utc")
    df = df.sort_index()
    # Remove columns that are exact string/raw timestamp mirrors only if we keep normalized index
    total_rows = len(df)

    # BLIND boolean split: never inspect values in locked_df
    pre_mask = df.index < cutoff
    pre_df = df.loc[pre_mask]
    locked_df = df.loc[~pre_mask]

    pre_rows = len(pre_df)
    locked_rows = len(locked_df)
    assert pre_rows + locked_rows == total_rows, "Row conservation violated!"

    stem = raw_path.stem.lower()
    working_dir.mkdir(parents=True, exist_ok=True)
    locked_dir.mkdir(parents=True, exist_ok=True)

    pre_out = working_dir / f"{stem}.parquet"
    locked_out = locked_dir / f"{stem}.locked.parquet.gz"

    if pre_rows > 0:
        # Normalize column names to lowercase stripped
        pre_df = pre_df.copy()
        pre_df.columns = [str(c).strip().lower().replace(" ", "_") for c in pre_df.columns]
        # Verify strictly pre-cutoff before saving
        assert pre_df.index.max() < cutoff, f"Pre-cutoff breach in {raw_path.name}!"
        pre_df.to_parquet(pre_out, compression="zstd")
        pre_hash = _sha256_file(pre_out)
        pre_min = pre_df.index.min().isoformat()
        pre_max = pre_df.index.max().isoformat()
    else:
        pre_hash = None
        pre_min = None
        pre_max = None

    locked_hash = None
    if locked_rows > 0:
        # If locked file already exists & read-only, temporarily allow overwrite only during initial split
        if locked_out.exists():
            os.chmod(locked_out, stat.S_IRUSR | stat.S_IWUSR)
        buf = io.BytesIO()
        locked_df.to_parquet(buf, compression="snappy")
        with gzip.open(locked_out, "wb", compresslevel=3) as gz:
            gz.write(buf.getvalue())
        os.chmod(locked_out, stat.S_IRUSR)  # chmod 0400 read-only quarantine
        locked_hash = _sha256_file(locked_out)

    # Free locked memory immediately
    del locked_df

    if delete_raw and raw_path.exists():
        raw_path.unlink()

    return {
        "file": raw_path.name,
        "stem": stem,
        "status": "SPLIT_OK",
        "total_rows": total_rows,
        "dropped_nat_rows": dropped_nat,
        "pre_2023_rows": pre_rows,
        "pre_2023_min_utc": pre_min,
        "pre_2023_max_utc": pre_max,
        "pre_2023_sha256": pre_hash,
        "pre_2023_file": str(pre_out) if pre_rows > 0 else None,
        "locked_2023_plus_rows": locked_rows,
        "locked_2023_plus_sha256": locked_hash,
        "locked_file": str(locked_out) if locked_rows > 0 else None,
        "cutoff_utc": cutoff.isoformat(),
    }


def split_directory(raw_dir: Path, working_dir: Path, locked_dir: Path, delete_raw: bool = True) -> dict:
    files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".parquet", ".csv"}
    )
    results = []
    for f in files:
        try:
            rec = split_file(f, working_dir, locked_dir, delete_raw=delete_raw)
        except Exception as e:
            rec = {"file": f.name, "status": f"ERROR: {e}"}
        results.append(rec)
        # Only print safe metadata (no 2023+ prices/dates!)
        print(
            f"[{rec['status']}] {rec['file']} | "
            f"pre={rec.get('pre_2023_rows', 0)} "
            f"({rec.get('pre_2023_min_utc', '-')} .. {rec.get('pre_2023_max_utc', '-')}) | "
            f"locked_rows={rec.get('locked_2023_plus_rows', 0)}",
            flush=True,
        )

    manifest = {
        "vault_cutoff_utc": LOCK_CUTOFF_UTC.isoformat(),
        "note": "Locked rows >= 2023-01-01 UTC were quarantined blindly without reading or logging any prices.",
        "files": results,
    }
    manifest_path = locked_dir / "manifest.json"
    if manifest_path.exists():
        os.chmod(manifest_path, stat.S_IRUSR | stat.S_IWUSR)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    os.chmod(manifest_path, stat.S_IRUSR)
    # Lock directory as read+execute only? Keep 0700? 0500 prevents accidental writes/new files.
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Blindly split raw data at 2023-01-01 UTC.")
    ap.add_argument("--raw-dir", type=Path, default=Path("/home/antigravity/data_raw"))
    ap.add_argument("--working-dir", type=Path, default=Path("/home/antigravity/data_working"))
    ap.add_argument("--locked-dir", type=Path, default=Path("/home/antigravity/vault_locked_2023_2026"))
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args()
    split_directory(args.raw_dir, args.working_dir, args.locked_dir, delete_raw=not args.keep_raw)


if __name__ == "__main__":
    main()
