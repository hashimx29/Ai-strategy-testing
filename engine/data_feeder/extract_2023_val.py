"""Blind extractor for 2023-only validation slices (post-2021-claim strategies ONLY).

User authorization (2026-12-28):
- ONLY for strategies whose video explicitly claims good results after 2021
  (S005 ORB30 from Vid 07/08, S006 NQ Regime Switch from Vid 09):
  use 2021-2022 as normal (dev) and 2023 as validation.
- POST-2023 (>= 2024-01-01 00:00:00Z) REMAINS PERMANENTLY LOCKED.

Security hygiene:
- NEVER prints, logs, plots, or inspects any price/volume values from 2023 OR 2024+.
- Only writes rows in [2023-01-01 00:00:00Z, 2024-01-01 00:00:00Z) to /home/antigravity/data_val_2023/.
- Records row counts, timestamp bounds, and SHA-256 hashes in manifest_2023.json.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import stat
from pathlib import Path

import pandas as pd

LOCKED_DIR = Path("/home/antigravity/vault_locked_2023_2026")
VAL_2023_DIR = Path("/home/antigravity/data_val_2023")

START_2023 = pd.Timestamp("2023-01-01 00:00:00", tz="UTC")
CUTOFF_2024 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")

# Strictly ONLY the symbols needed by S005 (US100, US30, DAX, XAUUSD, EURUSD) and S006 (US100)
ELIGIBLE_STEMS = [
    "usatechidxusd_m5_bid",
    "usatechidxusd_m5_ask",
    "usa30idxusd_m1_bid",
    "usa30idxusd_m1_ask",
    "deuidxeur_m1_bidask_utc",
    "xauusd_m5_bid",
    "xauusd_m5_ask",
    "eurusd_m1_bid",
    "eurusd_m1_ask",
    "usdjpy_m15",
    "usdjpy_m1_bid",
    "usdjpy_m1_ask",
    "eurgbp_m15",
    "brentcmdusd_m15",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_locked_gz(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rb") as f:
        buf = io.BytesIO(f.read())
    df = pd.read_parquet(buf)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"Expected DatetimeIndex in {path.name}")
    idx = df.index.tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC")
    df.index = idx
    return df


def main() -> None:
    VAL_2023_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "purpose": "2023-only validation slices for post-2021-claim strategies (S005, S006)",
        "range_utc": "[2023-01-01T00:00:00Z, 2024-01-01T00:00:00Z)",
        "post_2023_status": "PERMANENTLY_LOCKED (>= 2024-01-01T00:00:00Z never extracted or read)",
        "files": [],
    }
    for stem in ELIGIBLE_STEMS:
        src = LOCKED_DIR / f"{stem}.locked.parquet.gz"
        if not src.exists():
            manifest["files"].append({"stem": stem, "status": "MISSING_SRC"})
            continue
        df = _read_locked_gz(src)
        mask_2023 = (df.index >= START_2023) & (df.index < CUTOFF_2024)
        mask_2024p = df.index >= CUTOFF_2024
        df_2023 = df.loc[mask_2023].sort_index()
        assert len(df_2023) == 0 or df_2023.index.max() < CUTOFF_2024, "CRITICAL: 2024+ leak!"

        out_path = VAL_2023_DIR / f"{stem}.parquet"
        if out_path.exists():
            os.chmod(out_path, stat.S_IRUSR | stat.S_IWUSR)
        df_2023.to_parquet(out_path)
        os.chmod(out_path, stat.S_IRUSR)

        manifest["files"].append({
            "stem": stem,
            "status": "EXTRACTED_2023_ONLY",
            "rows_2023": int(len(df_2023)),
            "rows_post_2023_still_locked": int(mask_2024p.sum()),
            "min_utc_2023": df_2023.index.min().isoformat() if len(df_2023) else None,
            "max_utc_2023": df_2023.index.max().isoformat() if len(df_2023) else None,
            "sha256_2023": _sha256_file(out_path),
        })
        del df, df_2023

    mpath = VAL_2023_DIR / "manifest_2023.json"
    if mpath.exists():
        os.chmod(mpath, stat.S_IRUSR | stat.S_IWUSR)
    mpath.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
