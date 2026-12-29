# WF_V2 Live Execution & Risk-Control Specification

> **Status:** Pre-registered strictly on `2018–2021` DEV (`eff85f4`). **Never deploy live capital until blind `2022–2023` VAL AND (once user-unlocked) `2024–2026` Vault pass!**

## 1. Risk Tiers (`$100.00` Base, Exact Dukascopy Cost Assumptions)
| Tier | Scaling Constraint (DEV `2×`) | Avg Risk / Trade | `WF_V2_IV_24` `ShM2` | `WF_V2_BKTRP_24` `ShM2` | `WF_V2_EW_24` `ShM2` | Bootstrap `P(dDD <= 10%)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Conservative (Recommended)** | `MAX(fresh-$100 yrDD2) <= 6.50%` | `0.58% – 0.75%` | `+1.94%/m` (`1× +2.54%`) | `+2.10%/m` (`1× +2.76%`) | `+2.00%/m` (`1× +2.81%`) | **`91.2% – 97.5%`** |
| **Full Target** | `MAX(fresh-$100 yrDD2) <= 9.95%` | `0.91% – 1.29%` | `+3.33%/m` (`1× +4.37%`) | `+3.62%/m` (`1× +4.75%`) | `+3.14%/m` (`1× +4.41%`) | `~50%` (`1.5×` smaller buffer) |

*Rule of thumb for prop-firm / strict-10% accounts:* Use the **Conservative** tier (`~0.65%` avg risk per trade across 24 sleeves) so an unseen regime shock `1.5×` worse than `2018–2021` still stays near or under `10%`.

## 2. Daily UTC / New York Execution Clock
- **`00:00–00:15 UTC` (after D1 bar closes):** Compute causal D1 triggers (`H0_STR_YJ`, `H0_S11_L`, `H0_RISK_S_BR`, `ROFF`, `GRVR`, `S004`, `EOMR`, `RYS_SH_UJ`, `SRB_AU`, `TOM_AU`).
- **`07:00 UTC`:** Enter **zero-swap FX/Commodity day-trades** (`H0W1_USDJPY`, `H0W1_XAUUSD`, `H0_RISK_S_BR`). Force flat **`19:45–20:00 UTC`** (always `>= 1h` before `17:00 NY` rollover!).
- **`09:30 ET` (NY cash open):** Enter `TTUE_LS` (`US100/US30`), `H0W1_US30`, `H0_STR_YJ`, `H0_S11_L`. Start `30m/60m` `S10` range and `Zarattini` noise-area tracking.
- **`10:00 / 10:30 ET`:** Evaluate `S10_NY30_US100_b60` & `S10_NY60_US30_b70` closing-bar triggers; check `ZAR_NY_US100` on every `HH:00` / `HH:30` bar close (max `1` trade/day, no flip!).
- **`16:00 ET`:** Force ALL intraday / zero-swap equity sleeves flat (`Swap = $0.00`).

## 3. Mandatory Broker / Microstructure Guards
- **Max Spread Gate (skip entry if live spread exceeds `2.5×` floor):** `US100 > 8.0 pts`, `US30 > 10.0 pts`, `XAUUSD > 0.85`, `BRENT > 0.13`, `EURUSD > 0.00015`, `EURGBP > 0.00028`, `USDJPY > 0.020`.
- **Stop Loss Enforcement:** Every single order attaches its hard broker-side SL at entry — never run an unstopped position.
- **Lot-Size Floor:** On `$100` micro-accounts, broker minimum lot (`0.01`) can exceed `0.65%` risk on wide-stop instruments (`XAUUSD`/`US100`); use cent/micro-CFD accounts or `$1,000+` capital so exact fractional risk sizing matches backtest weights.
- **Data Warmup:** `US100` `SMA200` sleeves (`H0_S11_L`, `S03_US100`, `H0_STR_YJ_US100`) require `>= 205` completed trading days before generating signals.

## 4. Note on `Wave 14` Parameter-Neighborhood Verification
`21/27` sleeves passed `LOW / BASE / HIGH` (`±15%`) simultaneously at `2×` real costs; whole-portfolio simultaneous shifts remained strongly profitable (`WF_V2_BKTRP_24`: `LOW +2.51% | BASE +3.62% | HIGH +2.75%`). Minor edge sensitivity flagged on `GRVR_EU_S_11_h5` (`0.87 / 1.47 / 0.77`) — monitor closely out-of-sample.
