# CHAMPION_V5 (`02_V4_U80`) — Final Consistency + Calmar Production Report

**Repository:** `hashimx29/Ai-strategy-testing`  
**Preset:** `UnifiedRegimeRiskConfig.champion_v5()` + `CHAMPION_V5_US100_MULT = 0.80` + `CHAMPION_V5_IBS_AU_MULT = 0.50` in `engine/core_engine/risk_engine.py`  
**Verification Script:** `BacktesterScripts/w181_holdout10_final_v5_2018_2026.py`  
**Holdout Budget:** `10 / 10` normal trials used + `1 / 1` emergency backup used (`w196` evaluated `ALL_TR7.0`, rejected vs `CHAMPION_V5` on `2×` holdout DD)  
**Evaluation Basis:** Static `$10,000` balance (zero compounding), full realistic spreads + slippage + commissions + swaps (`config/cost_models.yaml`), strictly chronological entry-frozen DD throttling (`dd_freeze_at_entry=True`), explicit `+23:55 UTC` EOD exit timestamps on 1-day IBS trades, **100% mutation-proven zero-lookahead**.

---

## 1. Excess-Shaved Calmar Definition (Pre-Registered Consistency Metric)
For each calendar year (annualized for partial `2026*`):
- If `y <= cap`: keep `y`
- If `y > cap`: **`shaved = cap + 0.25 * (y - cap)`** (shave off 75% of excess profits from monster years)
- **`ShavCal20`** = `mean(shaved_years @ cap=20%) / MaxDD%`
- **`ShavCal25`** = `mean(shaved_years @ cap=25%) / MaxDD%`
- **`YrCV`** = `std(ann_years) / mean(ann_years)` (lower = more consistent)

---

## 2. Headline Comparison: `CHAMPION_V3` → `CHAMPION_V4` → **`CHAMPION_V5` (`02_V4_U80`)**

### `FULL (2018-01-01 → 2026-07-16)`
| System | Cost | Return | Max DD | `RawCal` | **`ShavCal20`** | **`ShavCal25`** | `YrCV` | `MinYr` | `GrMo%` | Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CHAMPION_V3` (10 slv) | `1×` | `+194.1%` | `5.1%` | `4.49` | `3.48` | `3.76` | `0.613` | `+0.7%` | `75.7%` | `2.19` |
| `CHAMPION_V4` (+IBS AU) | `1×` | `+205.1%` | `4.8%` | `5.04` | `3.82` | `4.16` | `0.598` | `+2.5%` | `78.6%` | `2.26` |
| **`CHAMPION_V5` (`02_V4_U80`)** | **`1×`** | **`+194.3%`** | **`4.5%`** | **`5.01`** | **`3.97`** | **`4.32`** | **`0.570`** | **`+3.4%`** | **`77.7%`** | **`2.26`** |
| `CHAMPION_V3` (10 slv) | `2×` | `+142.1%` | `5.9%` | `2.82` | `2.37` | `2.58` | `0.757` | `-4.1%` | `69.9%` | `1.73` |
| `CHAMPION_V4` (+IBS AU) | `2×` | `+145.2%` | `6.0%` | `2.86` | `2.36` | `2.57` | `0.760` | `-3.9%` | `71.8%` | `1.74` |
| **`CHAMPION_V5` (`02_V4_U80`)** | **`2×`** | **`+148.4%`** | **`5.1%`** | **`3.40`** | **`2.83`** | **`3.07`** | **`0.734`** | **`-3.1%`** | **`75.7%`** | **`1.79`** |

> **Key Milestone:** Even at **`2×` double real costs**, `CHAMPION_V5`'s **excess-shaved Calmar (`2.83`)** beats `CHAMPION_V3`'s **`2×` *raw* Calmar (`2.82`)**!

### `HOLDOUT (2018–2020)`
- **`1×`:** `+49.7%` / **`4.5%` DD** / `RawCal 3.65` / **`ShavCal20 2.77`** / **`ShavCal25 3.05`** / **`YrCV 1.051`** / **`MinYr +3.4%`** / **`GrMo 72.2%`** / **`Shrp 1.60`**
- **`2×`:** **`+31.5%`** / **`5.0%` DD** / **`RawCal 2.12`** / **`ShavCal20 1.62`** / **`ShavCal25 1.87`** / **`YrCV 1.627`** / **`MinYr -3.1%`** / **`GrMo 69.4%`** / **`Shrp 1.09`**

### Calendar Year Returns (`1×`, static `$10k` — **9 / 9 Green Years!**)
| Year | 2018 | **2019** | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CHAMPION_V3`** | `+9.9%` | `+0.7%` | `+38.7%` | `+17.1%` | `+18.2%` | `+18.8%` | `+43.4%` | `+35.2%` | `+12.1%` |
| **`CHAMPION_V5`** | **`+10.0%`** | **`+3.4%`** | **`+36.3%`** | **`+13.2%`** | **`+20.3%`** | **`+22.1%`** | **`+39.5%`** | **`+38.0%`** | **`+11.4%`** |

### 10,000-Simulation 10-Day Block Bootstrap (`FULL 2018–Jul 2026`)
- **`1×`:** Median Ann **`+22.7%`** (`P05 +17.5%`) | DD med **`5.5%`**, **`P95 8.5%`** (`-1.8%` vs V3!) | **`P(losing rolling 1y) = 0.0%`** (worst **`+3.4%`**!)
- **`2×`:** Median Ann **`+17.3%`** (`P05 +12.2%`) | DD med **`7.0%`**, **`P95 11.2%`** (`-1.6%` vs V3!) | **`P(losing rolling 1y) = 2.6%`** (down from **`7.55%`** in V3!)

---

## 3. What Changed From `CHAMPION_V3` → `CHAMPION_V5` (`WHY / HOW / WHEN`)

1. **Added `IBS_L_XAUUSD_1d @ 0.50×`** (Academic Internal Bar Strength mean-reversion, Pagonidis 2013):
   - *Rule:* Buy Gold next-day open (`00:00 UTC`) when prior daily bar closes in the bottom 20% of its range (`IBS < 0.20`) AND `close > SMA(200)`. Exit same-day close (`23:55 UTC`, zero overnight swap!), `SL = 3.0 * ATR(14)`.
   - *Why:* Adds a **true mean-reversion alpha family** to our breakout/trend book (`corr = -0.009` vs `V3`). Lifted **every single metric** on Holdout, DEV, and VAL at both `1×` and `2×` costs (`+$279` in `2018–20`, `+$593` in `2021–26`). Broad plateau `thr = 0.15–0.25`.
   - *Zero-trust:* `+40%` midday mutation proof passed (`29` entries, `0` diffs). Low fees (`13.6%` of gross at `1×`).
2. **Added `US100 × 0.80` Asset-Class Rebalance:**
   - *Why:* `V3` had 4 of 10 sleeves on `US100` (`45.8%` of PnL). Mildly scaling `US100` to `0.80×` (dead-flat monotonic plateau `0.90 → 0.70`) produces a balanced triad: **`US100 37.1%` | `XAUUSD 30.1%` | `USDJPY 26.1%` | `BRENT 4.1%` | `US30 2.6%`**.
   - *Result:* Cut `1×` DD `4.8% → 4.5%`, cut `2×` DD **`6.0% → 5.1%`**, boosted `2× RawCal 2.86 → 3.40`, `2× ShavCal20 2.36 → 2.83`, and cut `2× P(loss 1y)` from `7.55% → 2.6%`!

---

## 4. Zero-Trust Stress & Live Deployment (`w182`, `2021–Jul 2026`)
- **Mutation proof:** `531` pre-shock days × `11` sleeves, **`max |diff| = 0.000000000000`**.
- **Cost stress ladder:** `1.0×` (`RCal 5.90, Sh20 4.68, PF 2.28`) → `1.5×` (`RCal 4.96, Sh20 4.03`) → `2.0×` (`RCal 4.12, Sh20 3.45, PF 1.94`) → `2.5×` (`RCal 2.73, Sh20 2.36`) → **`3.0×` (`+77.5%, RCal 1.92, Sh20 1.77, PF 1.60, MinYr +2.6%`)**.
- **Rolling 12m stability:** **`100.0%` positive** at `1×` (`min +9.27%, med +24.66%`) AND **`100.0%` positive** at `2×` (`min +3.85%, med +19.63%`).
- **Max concurrent open trades:** **`7`**.
- **Live risk scaling (`1×` costs, static `$10k`):**
  - `1.0×`: `+2.18%/mo` | `Max DD 4.4%` | `Worst Day -2.11%` | `Worst Mo -3.76%`
  - `1.5×`: `+3.27%/mo` | `Max DD 6.6%` | `Worst Day -3.16%` | `Worst Mo -5.64%`
  - `2.0×`: **`+4.35%/mo`** | **`Max DD 8.9%`** | **`Worst Day -4.22%`** | `Worst Mo -7.52%`

---

## 5. Rejected Candidates in This Sprint (Do Not Re-Test)
- `VOL_W63` portfolio vol targeting (hurt `2×` DD `5.9% → 6.9%` on blind holdout; gentle bands `[0.85, 1.15]–[0.75, 1.25]` hurt `1× RCal 5.83 → 5.11–5.22`).
- `RYS_SH_UJ_L_5d` (turned `2019` red `-2.3%`, lowered `RCal`).
- `IBSS_UJ_1d` (`2018–20: -$153`, hurt `2×` DD `5.0% → 6.2%`).
- `CDN_UJ_2d_h2` (`2018–20: -$98`, hurt `2×` DD).
- `IBS_XAU_D1_noS` (removing `SMA200` hurt `1× RCal 5.83 → 4.85`, `DD 4.7% → 5.8%`).
- `IBS_L_US100_2d` (hurt `1× RCal 5.17 → 4.66`, `CV 0.421 → 0.502`).
- `NR7` daily (had `not go_s` intrabar lookahead; causal H1 version `NR7C_XAU_2d_TR` dropped to `DEV PF 0.88`).
- Asset `ATR%` inverse-vol scaling (double-counted `PositionManager` stop-distance vol sizing).
- `DD35` tighter throttle (`2× CV 0.483 → 0.566`).
- `SBO_NY_*`, `SBO_LON_XAU_*`, `ASM_*`, `ASF_*`, `OVN_*` (`w185`): all naive session breakouts, Asian momentum/fade, and overnight drift failed `DEV + VAL` at `1×`/`2×` (`EURJPY` data ends `2022-05-10`).
- Premature Gold H4 exit caps/BE/tight trails (`w187`): `CAP_42b–72b`, `BE_1.5R/2.0R`, and `TR_2.5A–3.5A` all hurt Gold's right-tail payoff (`PF 2.11 → 1.06–1.91`).
- Universal `ALL_TR7.0` (`7.0×ATR20` post-close chandelier trail across all 4 breakout sleeves, `w193–w196`): passed `4/4` `+40%` mutation proofs (`max |diff| = 0.0`) and lifted `FULL 1×` (`+197.7% / 4.5% DD / RCal 5.10 / Sh20 4.02 / YrCV 0.533 / Shrp 2.46 / DD P95 8.11%`), **but rejected on the pre-registered `2×` holdout gate** (`2018–20 2×`: DD `5.0% → 5.3%`, `2019`: `-3.1% → -3.7%`, `RCal 2.12 → 1.71`).

---

## 6. Production Module & Deep Audit Addendum (`w185–w196`)
- **Standalone loader & runner:** `engine/core_engine/champion_v5_book.py` with unit tests in `tests/test_champion_v5_book.py` (full repo suite: **`20 / 20` passed**). Verified exact `DEV + VAL` parity with `w182` (`1×: +144.6% / 4.4% DD / RCal 5.90 / Sh20 4.68`, `2×: +116.9% / 5.1% DD / RCal 4.12 / Sh20 3.45`, Gold H4 diff `$0.0000`).
- **Swap-only stress test (`w186`, spread/slip/comm fixed at `1×`):** Even at **`3.0×` overnight swap**, `CHAMPION_V5` remains **`+115.0% / 4.9% DD / RCal 4.22 / Sh20 3.53 / PF 1.96 / MinYr +5.0%`**.
- **Worst DD episode autopsy (`w186`, `1× DEV + VAL`):** `2023-09-05 → 2023-10-09` (**`4.43%`**, recovered `2023-11-17` — broad synchronized bond-yield spike across sleeves; only `H0_RISK_S_BR_2d +$5.38` positive; zero single-sleeve blowup).
- **Calendar & orthogonality health (`w189`, `1× DEV + VAL`):** All **5/5 weekdays positive** (`Mon +$2,885`, `Tue +$791`, `Wed +$3,827`, `Thu +$3,742`, `Fri +$3,117`); all **12/12 calendar months positive** (`M01–M12`, quietest `M07 +0.50%`); pairwise sleeve correlation vs rest of book between **`-0.028` and `+0.046`**.
- **Weight sensitivity (`w189`):** Round multiplier bumps on `H0_RISK_S_BR_2d`, `STR_YJ_U30_1d`, `IBS_L_XAUUSD_1d`, and `ROFF_AU_L_z125_h5` did not strictly dominate `CHAMPION_V5` across both `1×` and `2×`.

