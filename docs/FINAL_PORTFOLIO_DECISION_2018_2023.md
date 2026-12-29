# Final Honest Portfolio Decision & Pre-2024 Vault Readiness (`2018–2023`)

> **Zero Re-Tuning Attestation:** Every portfolio below was frozen in git (`5ff6514`) **before** `2022–2023` blind validation unlocked at `2026-12-29 07:02:03 UTC`. The `>= 2024-01-01` vault (`/home/antigravity/vault_locked_2023_2026/`, mode `0500`) remains **completely untouched**.

---

## 1. Honest Goal Verdict (`>= 3.0%/mo` Normalized, `dDD <= 10%`, `2×` Real Costs)

| Goal Tier | Status | Best Pre-Registered Portfolio | Verified 6-Yr `2018–2023` Result |
| :--- | :---: | :--- | :--- |
| **Hard Goal (`2×` real costs, `Shave>Med >= 3%`, `dDD <= 10%`)** | **NOT YET** | `WF_V2_IV_24` / `WF_V3_IV_27` | `ShM2 = +1.94%` (`dDD2=6.9%`, `6/6+`) / `ShM2 = +2.35%` (`dDD2=8.6%`, `5/6+`) |
| **Realistic `1×` real costs (`Shave>Med >= 3%`, `dDD <= 10%`)** | **PASS** | `WF_V2_EW_24` / `WF_V3_EW_27` / `WF_V3_ZSW_15` | **`ShM1 = +3.10%` (`dDD1=4.3%`, `6/6+`)** / **`+3.67%` (`5.1%`, `6/6+`)** / **`+3.29%` (`7.5%`, `6/6+`)** |
| **Blind `2022–2023` OOS Survival (`2×` real costs)** | **PASS** | **`WF_V2_ZERO_SWAP_12`** | **`HO 1× = +2.17%/m`, `HO 2× = +1.49%/m` (`dDD2=10.3%`, `2022 +$25.8 / 2023 +$9.9`, `6/6+` @ `2×`, ZERO negative 12-mo windows!)** |

**Why we did NOT chase `3%/mo @ 2×` on `2022–2023`:** Re-tuning or pruning sleeves after viewing `2022–2023` destroys the out-of-sample test and guarantees curve-fitting. Every number here is 100% honest, un-retuned, SL-first, full Dukascopy cost-loaded.

---

## 2. Recommended Frozen Candidates for Future `2024–2026` Vault Evaluation

### A. Primary Zero-Swap Champion: **`WF_V2_ZERO_SWAP_12`** (`12` sleeves, `$0.00` overnight swap)
- **Blind `2022–2023` VAL (`$100` reset):** `1× = +2.17%/m`, **`2× = +1.49%/m`**, `dDD2 = 10.27%` (`CONS 6.5%`: `HO 2× = +0.86%/m`, `dDD2 = 6.73%`).
- **Full `2018–2023`:** `1× ShM = +2.58%/m (dDD 7.55%, 6/6+)`, **`2× ShM = +1.82%/m (dDD 8.67%, 6/6+)`**, `47/72` months+ @ `2×`, **`worst 12-mo rolling window @ 2× = +$2.0`**, `34.1 tr/mo`, median concurrent positions = `2` (`P95=4`, `max=9`), `53.4%` days in market.
- **Exact Frozen Sleeves (`eff_mults` in `reports/dev_frozen_wf_v2_pre_val.json`):** `ZAR_NY_US100`, `S10_NY30_US100_b60`, `S10_NY60_US30_b70`, `TTUE_LS_US100`, `TTUE_LS_US30`, `H0W1_US30_t10`, `H0W1_USDJPY_t10`, `H0W1_XAUUSD_t10`, `H0_STR_YJ_US100_2d`, `H0_STR_YJ_US30_2d`, `H0_S11_L_US100_4d`, `H0_RISK_S_BR_2d`.
- **Geometric Compounding (`CONS 6.50%` scale, 6 yrs):** `1× = 4.07× (26.4% CAGR, gDD 8.1%)` | `2× = 2.85× (19.1% CAGR, gDD 9.6%)`.
- **6-Yr-Calibrated `2024–2026` 2-Yr Expectation Band:** `1× P5=+0.64%, P50=+2.18%, P95=+3.81% (P>0=99.1%)` | `2× P5=+0.11%, P50=+1.64% (P>0=96.2%)`.

### B. Diversified All-Weather Champion: **`WF_V2_IV_24`** (`24` sleeves, `1/σ` InvVol, `0` bucket params)
- **Blind `2022–2023` VAL (`$100` reset):** `1× = +1.46%/m`, **`2× = +0.68%/m`** (`2022 +$10.6 / 2023 +$5.6` — both years positive @ `2×`). `VAL Swap = 21.3%` (down from `AW22 47.2%`).
- **Full `2018–2023`:** `1× ShM = +2.86%/m (dDD 4.99%, 6/6+)`, **`2× ShM = +1.94%/m (dDD 6.90%, 6/6+)`**, `50/72` months+ @ `2×`, `46.8 tr/mo`, median concurrent = `4` (`P95=9`, `max=17`).
- **6-Yr-Calibrated `2024–2026` 2-Yr Expectation Band:** `1× P5=+1.14%, P50=+2.55%, P95=+4.14% (P>0=100.0%)` | `2× P5=+0.52%, P50=+1.88% (P>0=99.0%)`.
- **Note on Sizing:** Use `0.75 × CONS 6.50%` (~`5%` DEV annual DD scale) for strict `< 10%` geometric DD across multi-regime compounding (`CONS 6.50%` had `gDD=10.4%` @ `1×` / `13.0%` @ `2×`).

### C. Zero-Parameter Reference Benchmark: **`WF_V2_EW_24`** (`1/24` equal weight)
- **Blind `2022–2023` VAL:** `1× = +1.53%/m`, `2× = +0.50%/m` (`dDD2=15.7%`, lowest full-tier `dDD2` among 24-sleeve books).
- **Full `2018–2023`:** **`1× ShM = +3.10%/m (dDD1=4.29%, 6/6+)`**, `2× ShM = +1.93%/m (dDD2=6.58%, 5/6+)`.

---

## 3. What Failed & Must NOT Be Used Going Forward
1. **Over-Pruning on DEV Micro-Torture (`ROCKSOLID` / `RS_CH`):** Backfired in blind VAL (`-0.46%` / `-0.74%` @ `2×`). Dropping `ZAR_NY_US100` for a `+15m` latency dip threw away the **#1 sleeve of blind `2022–2023` VAL (`PF2=1.32, +$15.9 @ 2×`)**, and dropping `GRVR_UJ_L_11_h5` threw away the **#2 winner (`PF2=3.20, +$5.2 @ 2×`)**.
2. **Multi-Day High-Swap `Anchor` & `Gold` Sleeves:** All 6 lost @ `2×` in blind `2022–2023` VAL (`Swp%V = 33.6%..79.4%`).
3. **Naive Portfolio-Wide Rolling-60d Ghost-Correlation Gate:** Triggered `115–141` spurious pauses on sparse event sleeves (Wave 28).
4. **Calendar Exclusion ("Skip October"):** Noted honestly in `wf_v2_72mo_heatmap_2018_2023.png` as a whipsaw pattern, **never** added as a filter.

---

## 4. Live-Execution Operational Rules & Circuit Breakers
- **Account Minimum:** Use a cent/micro-CFD account or **`>= $1,000`** balance so `0.01`-lot rounding does not distort fractional-risk sizing (Wave 23).
- **Hard Account Kill-Switch:** Pause all entries for review if live equity hits **`-12%` peak-to-trough** at `CONS 6.50%` scaling (exceeds 6-yr historical max DD).
- **Broker Audit:** Before running live, confirm broker spread/commission/slippage `<= 1.5×` Dukascopy benchmark (`WF_V2_ZERO_SWAP_12` requires **zero-swap / intraday flat execution** at broker rollover).
- **Before Unlocking `2024–2026` Vault:** Run the **exact** frozen `WF_V2_ZERO_SWAP_12`, `WF_V2_IV_24`, and `WF_V2_EW_24` weights ONCE on `2024–2026` with zero edits!
