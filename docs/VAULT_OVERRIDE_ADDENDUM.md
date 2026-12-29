# Vault Lock Override Addendum

This addendum formally overrides the historical data split listed in [GUIDE.md](../GUIDE.md#L489-L498) without altering the original historical document.

## Effective Split (Permanent Until Explicitly Unlocked by User)

| Partition | UTC Range | Status | Allowed Use |
| :--- | :--- | :--- | :--- |
| **Dev / Seen** | `<= 2019-12-31 23:59:59Z` | Active | EDA, rule construction, parameter estimation, plateau sweeps, max 3 earned variants/family |
| **Validation / Unseen** | `2020-01-01 00:00:00Z` to `2022-12-31 23:59:59Z` | Frozen single-shot | One read after Dev + 21-check Audit pass; edits after reading downgrade to `CORROBORATION_ONLY` |
| **Locked Vault** | `>= 2023-01-01 00:00:00Z` | **PERMANENTLY LOCKED** | Physically quarantined in `/home/antigravity/vault_locked_2023_2026/` (`chmod 0400`, SHA-256 manifest only). **Never read, inspected, plotted, or tested.** |

Enforcement is hardcoded in `engine/data_feeder/data_loader.py` (`VaultLockViolation`) and scanned statically by `engine/auditor/audit.py` Check `I_VAULT_DATE`.
