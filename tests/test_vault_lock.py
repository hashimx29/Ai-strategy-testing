from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from engine.data_feeder.vault_splitter import split_file, LOCK_CUTOFF_UTC
from engine.data_feeder.data_loader import assert_vault_locked, VaultLockViolation


def test_vault_splitter_and_guard(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    work_dir = tmp_path / "work"
    lock_dir = tmp_path / "locked"
    raw_dir.mkdir()

    # Tiny synthetic fixture strictly for unit testing vault logic
    idx = pd.date_range("2022-12-30", periods=10, freq="1D", tz="UTC")
    df = pd.DataFrame({
        "timestamp": idx,
        "open": np.arange(10, dtype=float) + 100.0,
        "high": np.arange(10, dtype=float) + 101.0,
        "low": np.arange(10, dtype=float) + 99.0,
        "close": np.arange(10, dtype=float) + 100.5,
        "volume": 100.0,
    })
    raw_file = raw_dir / "test_pair_m15.parquet"
    df.to_parquet(raw_file)

    rec = split_file(raw_file, work_dir, lock_dir, cutoff=LOCK_CUTOFF_UTC, delete_raw=True)
    assert rec["status"] == "SPLIT_OK"
    assert rec["pre_2023_rows"] == 2
    assert rec["locked_2023_plus_rows"] == 8
    assert not raw_file.exists()

    pre_df = pd.read_parquet(rec["pre_2023_file"])
    assert pre_df.index.max() < LOCK_CUTOFF_UTC
    assert_vault_locked(pre_df, "ok")

    # Guard must raise on any >= 2023-01-01 row
    bad = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex(["2023-01-01 00:00:00"], tz="UTC"))
    with pytest.raises(VaultLockViolation):
        assert_vault_locked(bad, "bad")
