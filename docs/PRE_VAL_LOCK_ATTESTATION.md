# Pre-VAL Immutable Lock Attestation (Before `2026-12-29 07:02:03 UTC`)

- **DEV Period:** Strictly `2018-01-01 00:00Z .. 2021-12-31 23:59Z` (`ZERO` peeking at `2022–2023`).
- **Permanent Vault:** `/home/antigravity/vault_locked_2023_2026/` (`>= 2024-01-01 00:00Z`) verified `chmod 0500` — untouched.
- **Starting Balance:** `$100.00` USD everywhere; `2×` real Dukascopy costs primary (`1×` reported alongside); SL-first intrabar fills.
- **Primary Return Metric:** `70%`-excess-shaved normalized monthly return (`Shave > Median` and `Shave > $36/yr`), alongside raw monthly return, `TRUE Daily DD`, `Monthly-Close DD`, and fresh-`$100` `yrDD` per year.

## Frozen Pre-Registered Portfolios (SHA-256 Verified Before VAL Unlock)

| Family | Frozen JSON | SHA-256 (prefix) | Pre-VAL Commit | Hard UTC Guard |
| :--- | :--- | :--- | :--- | :--- |
| **`WF_V2`** (24/27 sleeves) | `reports/dev_frozen_wf_v2_pre_val.json` | `a159bfb156f21d13` | `eff85f4` | `val_blind_wf_v2_2022_2023.py` (`07:02:03Z`) |
| **`WF_V3`** (`+3` zero-swap `OUTD_FADE`) | `reports/dev_frozen_wf_v3_pre_val.json` | `2ed7d2cb5e9e35aa` | `8785f16` | `val_blind_wf_v3_2022_2023.py` (`07:02:03Z`) |
| **`ROCKSOLID`** (`-6` eng-gate flagged) | `reports/dev_frozen_rocksolid_ablation.json` | `fe64be7d27fa5936` | `a6cb5b3` | `val_blind_rs_ablation_2022_2023.py` (`07:02:03Z`) |
| **`RS_CH`** (`0.5×` `H0_STR_YJ` cluster dedup) | `reports/dev_frozen_rs_cluster_half_ablation.json` | `c7262aeecc580dcf` | `fb7a9ee` | `val_blind_rs_ch_2022_2023.py` (`07:02:03Z`) |

## Explicit Post-VAL Rules
1. **ONE-SHOT ONLY** on `2022–2023` (`$100.00` fresh reset on `2022-01-01`).
2. **ZERO post-VAL parameter tweaking, re-weighting, sleeve dropping, or threshold editing.**
3. Report **ALL** results honestly — wins AND misses — alongside previous `AW22_EW` baseline (`HO 1× +0.71%/m`, `HO 2× -0.37%/m`, `Spearman = -0.029`, `VAL Swap = 47.2%`).
4. Visually inspect every generated VAL PNG via `view_file` before citing it.
