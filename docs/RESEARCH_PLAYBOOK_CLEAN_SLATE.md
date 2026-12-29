# Clean-Slate Quantitative Strategy Research Playbook

This playbook codifies the exact institutional, anti-curve-fitting pipeline used to construct and pre-register `AW_MASTER_20` and `AW_MASTER_22` (commit `a203c8f`) strictly on `2018–2021` DEV data prior to unlocking `2022–2023` VAL, with `>= 2024-01-01` permanently sealed.

## 1. Strict Temporal Partitioning
- **DEV (`2018-01-01 .. 2021-12-31 UTC`):** Strategy ideation, paper replication, plateau checks, bucket design, zero-leak mutation proofs, and weight/scale freezing. Commit the frozen JSONs and validation script to Git **before** unlocking VAL.
- **VAL (`2022-01-01 .. 2023-12-31 UTC`):** Fresh `$100.00` reset, **one-shot blind run**, zero parameter tweaks, zero sleeve swaps, zero post-hoc re-weighting.
- **Vault (`>= 2024-01-01 UTC`):** Permanently sealed in `vault_locked_2023_2026/` (`chmod 0500` dir, `0400` files). Never inspect, backtest, or reference until explicitly authorized.

## 2. Realistic Cost Floor (The `2×` Survival Gate)
All strategies must be screened on **BOTH `1×` and `2×` real Dukascopy spreads** (`config/cost_models.yaml` + real M1 spread floors):
- `US100` effective spread floor: `3.07 pts` (`6.14 pts` at `2×`)
- `US30`: `2.55–2.86 pts` (`5.10–5.72 pts` at `2×`)
- `XAUUSD`: `0.307–0.32` (`0.61–0.64` at `2×`)
- `USDJPY` / `EURUSD` / `EURGBP` / `BRENTCMDUSD`: real bar spreads + `$3.50`/`$7.00` per lot per side commission + `2×`/`4×` base slippage + `1×`/`2×` overnight swaps.
- Intraday FX scalps (`~5 pip` moves) systematically die under `2×` costs (`70%+` friction); multi-day/session swings (`H4`/`D1`) routinely achieve **`13–30%` friction**.

## 3. Anti-Leakage Protocol (3 Independent Gates)
1. **Static Auditor (`engine/auditor/audit.py`):** Must pass **21/21 checks clean** on every script (blocks negative costs, missing stops, vault date literals, etc.).
2. **Intrabars & Entry Execution:** Always use `eng.resolve_bar_exit` (SL-first on ambiguous bars, gap-through stop fills). **Never** decide entry direction using a full day's `[high, low]` (lesson caught and killed in Round 9 `CRB_ID` / `CRB_NR7`, where fake `PF2 = 1.92` collapsed to real causal M15 `PF2 = 0.89`).
3. **Future-Mutation Zero-Leak Proof:** Bump all OHLC prices `>= 2021-01-01` by `+50%` (and recompute returns/indicators), then assert **exact trade-by-trade identity** on every trade exiting before `2020-12-15`. All `22/22` sleeves in `AW_MASTER_22` passed with `0` changed trades.
4. **DEV Parity Dry-Check:** Before running blind VAL, clamp `HO_END = DEV_END` inside the VAL script and confirm **`22/22` exact match** in trade counts and `PF2` against the frozen DEV JSON.

## 4. Idea Selection & Plateau Rules
- Require **`PF2 >= 1.15`, `H1(2×) > 0` (`2018–2019`), `H2(2×) > 0` (`2020–2021`), `Fric% < 35–40%`** on `2018–2021` DEV.
- Check a **3×3 parameter plateau** (never pick a single narrow peak!). Select the center cell (e.g., `SRB_AU_60_0.8` in a `9/9` positive grid; `USDSQ_EU_S_v1.25_5d` in a `9/9` positive grid; `S004_EG_10d` in a `4/4` positive `{7,10,15,20}d` grid).
- Reject strategies that only pass on `1×` or only in one half-period (even if headline Sharpe looks strong — e.g., `RAT_US1_US3_lo_40` `PF2=1.94` was rejected from the frozen book because `H1 = -$0.1`).

## 5. Multi-Bucket Portfolio Construction (Solving Long-Only Equity Bias)
- Group orthogonal engines into **6 distinct economic buckets** (`Equities 24%`, `Energy 20%`, `Gold 17%`, `FX 16%`, `StressRev 11%`, `Crisis 12%`) with **inverse-volatility weighting inside each bucket** (`BucketRP`).
- No fragile covariance-matrix inversion or aggressive Leave-One-Out pruning.
- Verify **bucket-weight perturbation stability** (`1,000` random `±40%` draws) and **pairwise DD correlation** (target `< +0.10`; `AW_MASTER_22` achieved **`+0.067`**).
- Always report **TRUE DAILY DD** alongside Monthly-Close DD, **fresh-`$100` rolling 2-year resets**, **exact geometric compounding**, **`1.0×–3.5×` cost stress ladder**, **10,000-trial stationary block bootstrap**, and **Deflated Sharpe Ratio (`DSR`)** with cumulative trial count (`N = 500`).

## 6. Frozen Pre-Registered Portfolios (Commit `a203c8f`)
- **Primary (`AW_MASTER_20__BktBal__Raw`, `sc=1.10×`):** 20 sleeves, 6 buckets, DEV `2× = +3.26%/m` (`dDD 9.95%, Sh +2.03, Cal +3.93`), `1× = +4.83%/m` (`Sh +3.01`), `DSR(N=450) p=0.824`.
- **Upgraded 3-Market Crisis Hedge (`AW_MASTER_22__Crisis12`, `sc=1.06×`):** 22 sleeves, 6 buckets (`Crisis = Short Brent + Short EURUSD + Long USDJPY`), DEV `2× = +3.34%/m` (`dDD 9.95%, Sh +2.12, Cal +4.02`), `1× = +4.90%/m` (`Sh +3.10`), `DSR(N=500) p=0.860`, **all 4 DEV years (`2018–2021`) fresh-`$100` `yrDD <= 9.95%`!**
- **Zero-Weight-Param Control (`AW_MASTER_20__EW__Raw`, `AW_MASTER_22__EW`):** Equal-weight `1/N` benchmark.
- **Pure Two-Sided Control (`AW_TWOSIDED_13__BktBal__Raw`):** Zero long-only sleeves.
- **Zero-Nasdaq Control (`AW_NON_US100_13__EW__Raw`):** Zero `US100` trades.
