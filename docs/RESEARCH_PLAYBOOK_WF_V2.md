# WF_V2 Institutional Research Playbook (Waves 1–13, DEV 2018–2021)

This playbook documents the complete anti-curve-fitting, normalized-return, low-swap research pipeline implemented prior to unlocking the one-shot blind `2022–2023` VAL (`UNLOCK_UTC = 2026-12-29 07:02:03Z`, vault `>= 2024-01-01` permanently sealed).

## 1. The Two First-Principles Laws of Surviving `2×` Real CFD Costs
Across **1,200+ cumulative hypotheses** (Waves 1–11 + prior Rounds 6–17), every surviving edge obeys one of two economic laws:
1. **Zero-Swap Intraday / Daily-Flat Execution (`Swap = $0.00`):** High-displacement session impulses (`S10_NY30/60`), gap-adjusted noise-area breakouts (`ZAR_NY_US100`), Turnaround Tuesday (`TTUE_LS`), and daily-flat hybrids of D1 signals (`H0W1_`, `H0_STR_YJ_`, `H0_S11_L_4d`, `H0_RISK_S_BR_2d`).
2. **High-Displacement Event / Rebalancing / Crisis Swings (`Fr1 <= 25%`):** Common risk-appetite shocks (`ROFF_AU_L`, `ROFF_BR_S`, FRBSF WP 2026-20), 2-of-3 global volatility-spike hedges (`GRVR`), institutional month-end FX hedge rebalancing (`EOMR_EURGBP`, `EOMR_EURUSD`), and `10d` liquidity-sweep reversals (`S004_XAUUSD`, `S004_EURGBP`).

## 2. Hardened Risk & Evaluation Standards (Beyond Naive Backtests)
- **Primary Return Metric:** **70%-excess-shaved Normalized Return** (`Shave > Median` and `Shave > $36/yr`), preventing a single runaway year (e.g., `2020`) from distorting strategy selection (`engine/research/walk_forward.py`).
- **True Fresh-`$100` Annual DD Capping:** Portfolios are scaled so **`MAX(fresh-$100 yrDD2 across 2018, 2019, 2020, 2021) <= 9.95%`**, NOT cumulative 4-year equity DD (which artificially shrinks year-4 drawdowns by 5×).
- **Conservative OOS-Cushion Tier:** Also reports `MAX(fresh-$100 yrDD2) <= 6.50%` (`~1.5×` DD headroom; `97.5–98.1%` bootstrap `P(dDD <= 10%)`).
- **3-Gate Zero-Leak Protocol:** `audit.py` **21/21 PASS** + **27/27 future-mutation proofs** (`+50%` OHLC `>= 2021-01-01` → `0` changed pre-`2020-12-15` trades) + **27/27 exact `< 2022-01-01` VAL-script parity dry-check**.
- **Internal Walk-Forward:** Expanding `24m train → 6m test` (4 blind internal folds inside `2018–2021`) with both static and strictly causal dynamic `1/sigma` re-weighting.

## 3. Why `WF_V2` Is Structurally Stronger Than `AW_MASTER_22` (DEV-Only Comparison)
| Metric (`2018–2021` DEV, `2×` Real Costs) | `AW_MASTER_22` (`1.06×`) | `WF_V2_EW_24` (0 params) | `WF_V2_IV_24` (0 bkt params) | `WF_V2_BKTRP_24` |
| :--- | :---: | :---: | :---: | :---: |
| Swap Share of Friction (`1×`) | `47.4%` | **`18.7%`** | **`22.4%`** | **`21.0%`** |
| Effective Independent Bets (`PCA N_eff`) | — | **`20.18 / 24`** | **`20.18 / 24`** | **`20.18 / 24`** |
| Internal 4-Fold Expanding WF (`static / dynIV`) | — | **`4/4` / `4/4`** | **`4/4` / `4/4`** | **`4/4` / `4/4`** |
| `Raw 2×` / `Shave > Med` (`%/mo`) | `+3.33%` / `+2.72%` | **`+3.63%` / `+3.14%`** | **`+3.68%` / `+3.33%`** | **`+3.92%` / `+3.62%`** |
| `MAX` Fresh-`$100` `yrDD2` | `9.95%` | **`9.96%`** | **`9.95%`** | **`9.96%`** |
| `DSR` (`cumulative N_trials`) | `0.860` (`N=500`) | `0.851` (`N=1200`) | **`0.976` (`N=1200`)** | `0.904` (`N=1200`) |
| `US100` Worst-20 Crash Days PnL (`2×`) | — | **`+$12.4`** | `-$1.7` | **`+$10.1`** |
| `2020-COVID` Crash PnL (`2×`) | — | **`+$18.1`** | **`+$15.4`** | **`+$14.1`** |
| Drop-1-Market `ShM2` Range (`no_US100..no_FX`) | — | **`+1.95..+2.94%/m`** | **`+2.39..+3.00%/m`** | **`+2.36..+3.42%/m`** |

## 4. Live-Deployment Checklist (After Blind VAL & Vault Approval)
- **Recommended Risk Tier:** Start at the **conservative `MAX(yrDD2) <= 6.50%` tier** (`~0.58–0.75%` avg risk per trade across 24 sleeves) for live/prop-firm accounts with strict `10%` hard DD caps.
- **Data Requirements:** `M15` + `H1` OHLCV on `US100`, `US30`, `XAUUSD`, `BRENTCMDUSD`, `USDJPY`, `EURUSD`, `EURGBP`.
- **Pre-Trade Guard:** Skip intraday NY entries if observed live spread exceeds `2.5×` Dukascopy floor (`US100 > 8 pts`, `US30 > 10 pts`, `XAUUSD > 0.85`, `EURUSD > 0.00015`).
