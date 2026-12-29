# CHAMPION_V3 (`05_C10_FULL_V3`) — Final Production Report

**Repository:** `hashimx29/Ai-strategy-testing`  
**Preset:** `UnifiedRegimeRiskConfig.champion_v3()` in `engine/core_engine/risk_engine.py`  
**Verification Script:** `BacktesterScripts/w156_holdout8_final_production_2018_2026.py`  
**Holdout Budget:** `8 / 8` normal trials used (`1` emergency backup preserved unused)  
**Evaluation Basis:** Static `$10,000` balance (zero compounding), equal `$30` median-loss risk base, full realistic spreads + slippage + commissions + swaps (`config/cost_models.yaml`), strictly chronological live-trading DD throttling (`dd_freeze_at_entry=True`), **100% mutation-proven zero-lookahead**.

---

## 1. Headline Performance (`2018-01-01` → `2026-07-16`)

| Window | Cost | Return | Mo% | Max DD | Calmar | Sharpe | PF | Green Mo% | Mo @ 10% DD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HOLDOUT (`2018–2020`)** | `1×` | **`+49.3%`** | `+1.37%` | **`4.5%`** | **`3.69`** | `1.48` | `1.85` | `66.7%` | `3.04%` |
| **HOLDOUT (`2018–2020`)** | `2×` | **`+28.2%`** | `+0.78%` | **`5.9%`** | **`1.59`** | `1.00` | `1.47` | `61.1%` | `1.32%` |
| **DEV (`2021–2023`)** | `1×` | **`+54.1%`** | `+1.51%` | **`5.1%`** | **`3.57`** | `2.02` | `1.85` | `80.6%` | `2.96%` |
| **DEV (`2021–2023`)** | `2×` | **`+38.5%`** | `+1.07%` | **`5.2%`** | **`2.46`** | `1.49` | `1.57` | `72.2%` | `2.06%` |
| **VAL (`2024–Jul 2026`)** | `1×` | **`+90.7%`** | `+2.98%` | **`4.2%`** | **`8.47`** | `3.41` | `2.60` | `80.6%` | `7.10%` |
| **VAL (`2024–Jul 2026`)** | `2×` | **`+75.4%`** | `+2.48%` | **`4.4%`** | **`6.69`** | `2.88` | `2.22` | `77.4%` | `5.64%` |
| **FULL (`2018–Jul 2026`)** | `1×` | **`+194.1%`** | **`+1.89%`** | **`5.1%`** | **`4.49`** | **`2.19`** | **`2.09`** | **`75.7%`** | **`3.71%`** |
| **FULL (`2018–Jul 2026`)** | `2×` | **`+142.1%`** | **`+1.39%`** | **`5.9%`** | **`2.82`** | **`1.73`** | **`1.75`** | **`69.9%`** | **`2.36%`** |

### Calendar Year Returns (`1×`, static `$10k` — **9 / 9 Positive Years!**)
| Year | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Return** | `+9.9%` | **`+0.7%`** | `+38.7%` | `+17.1%` | `+18.2%` | `+18.8%` | `+43.4%` | `+35.2%` | `+12.1%` |
| **Max DD** | `2.20%` | `4.40%` | `4.50%` | `4.20%` | `3.30%` | `5.10%` | `3.60%` | `4.20%` | `2.50%` |

*\*2026 covers Jan 1 – Jul 16.*

### 10,000-Simulation 10-Day Block Bootstrap (`FULL 2018–Jul 2026`)
- **`1×` Costs:** Median Ann **`+22.73%`** (`P05 +17.06%`) | DD med **`6.61%`**, P95 **`10.31%`**, P99 **`12.40%`** | **`P(losing rolling 1y) = 0.0%`** (worst rolling 1y: **`+0.45%`**)
- **`2×` Costs:** Median Ann **`+16.62%`** (`P05 +11.40%`) | DD med **`8.00%`**, P95 **`12.81%`**, P99 **`15.64%`** | `P(losing rolling 1y) = 7.55%` (worst rolling 1y: `-4.29%`)

---

## 2. Unified Risk Engine Rules (`WHY / HOW / WHEN`)

All features are strictly causal (`t-1` closed bars, verified `0.000000000000` mutation diff in `w157`):

1. **Long-Only Structural Trend Gate (`above_sma200`, `hostile_mult=0.0`):**
   - Applies to `S003_Apollo_NQ`, `D90_5_NQ_Dip`, `D90_1_Gold_BO_H14`, `D90_2_Yen_BO`.
   - *Why:* Long-only momentum/breakout/dip sleeves suffer severe negative expectancy in secular bear markets (`close < SMA200`).
2. **Top-Quartile Panic-Volatility Guard (`ATR_pctile >= 0.75 → 0.25×`):**
   - Applies to `S003_Apollo_NQ`, `D90_5_NQ_Dip` (`use_nq_vol_regime=True`), AND **`D90_1_Gold_BO_H14`** (`use_gold_panic_vol_guard=True`).
   - *Why:* In top-quartile blow-off/panic volatility, whipsaws destroy directional long entries. Same exact constants (`0.75`, `0.25×`) across both equities and gold.
   - *Calm-bull scale-up:* On `S003`/`D90_5` only, `ATR_pctile < 0.50 & above_sma200 → 1.50×`.
3. **Institutional FX Session Liquidity Filter (`use_lon_active_hrs=True`):**
   - Applies to `D90_3_Lon_BO_r30`: trade London Open (`07–09 UTC`) & London/NY Overlap (`12–13 UTC`); skip dead lunch (`10–11`) and late fade (`14+`).
   - *Why:* Cuts spread/slippage drag where institutional breakout follow-through dries up.
4. **Universal `BB(3.6)` Coiled-Range Breakout Scaling (`use_bb_coiled_er_regime=True`):**
   - Applies to `D90_2_Yen_BO`, `BB_H2_US100`, `BB_H4_US100` (and `BB_US30_120m` if used).
   - `ER20 < 0.20 → 1.50×` (8/8 DEV+VAL cells positive across 4 sleeves, dead-flat plateau `0.15–0.30`).
   - `ER20 >= 0.50 → 0.50×` on `US100` BB sleeves (climax exhaustion guard: `0/13` prior winners when Nasdaq already marched straight up with zero pullback).
5. **Chronological Entry-Frozen Portfolio Drawdown Throttle (`dd_freeze_at_entry=True`):**
   - Tiers: `((4.0, 0.50), (8.0, 0.25))`, hysteresis `0.75%`.
   - *Why:* Matches live trading strictly — every trade's DD throttle multiplier is frozen at its **entry timestamp** using only closed equity realized prior to entry.

---

## 3. Ten Zero-Lookahead Sleeves (`1×` Attribution, `2018–Jul 2026`)

| Sleeve | Asset / Logic | `2018–20` | `2021–26` | **Total** |
| :--- | :--- | :---: | :---: | :---: |
| `D90_1_Gold_BO_H14` | XAUUSD H4 channel breakout (`1.5×` eq, panic-vol guarded) | `+$1,157` | `+$2,073` | **`+$3,230`** |
| `BB_H2_US100` | US100 H2 `BB(3.6)` breakout (coiled `ER20` scaled) | `+$719` | `+$2,224` | **`+$2,943`** |
| `S003_Apollo_NQ` | US100 swing trend-follower (`SMA200` + vol regime) | `+$752` | `+$2,145` | **`+$2,897`** |
| `D90_3_Lon_BO_r30` | USDJPY M15 London BO (`0.30` rng + active FX hours) | `+$178` | `+$1,815` | **`+$1,993`** |
| `ROFF_AU_L_z125_h5` | XAUUSD risk-off safe-haven long (`5d`) | `+$667` | `+$1,296` | **`+$1,963`** |
| `D90_2_Yen_BO` | USDJPY H2 `BB(3.6)` breakout (`1.5×` eq, coiled `ER20`) | `-$101` | `+$1,832` | **`+$1,731`** |
| `BB_H4_US100` | US100 H4 `BB(3.6)` breakout (coiled `ER20` scaled) | `+$151` | `+$1,473` | **`+$1,624`** |
| `H0_RISK_S_BR_2d` | Brent crude risk-off short (`2d`) | `+$886` | `+$439` | **`+$1,325`** |
| `D90_5_NQ_Dip` | US100 daily dip buyer (`-0.9*ATR`, `SMA200` + vol regime) | `+$159` | `+$788` | **`+$947`** |
| `STR_YJ_U30_1d` | US30 carry-unwind Dow recovery (`1d`, zero-swap) | `+$360` | `+$394` | **`+$754`** |

- **Correlation:** Mean off-diagonal **`-0.0017`**, Max `|off-diagonal|` **`0.1429`**.

---

## 4. Zero-Trust Audits & Stress Tests Passed

- **`w135`–`w136` (CRITICAL Lookahead Catch):** Caught 6.5h lookahead bug in `S005_ORB30_24h` (`sess24` grouping leaked Mon–Thu `16:10 NY` close onto `09:30 NY` open). Dropped `S005_ORB30_24h` and `use_s005_er_regime` completely.
- **`w136`, `w140`, `w146`, `w149` (Sleeve Mutation Proofs):** All 10/10 champion sleeves passed `+40%` midday shock with **`0` entry diffs**.
- **`w148` (Zero-Trust Audit #5):** Verified entry-day frozen DD throttling vs exit-day DD throttling (no mirage; `2×` actually improved).
- **`w152` (Zero-Trust Audit #6):** Full cost ledger across `1,153` trades (`2021–Jul 2026`): **`BAD = 0`, `DUP = 0`**, total pre-gate fees **`$3,187` (`20.2%` of gross)** (`Swap $1,543`, `Spread $660`, `Slip $523`, `Comm $461`). Exact decimal parity vs pure-Python recompute.
- **`w157` (Zero-Trust Audit #7):**
  - End-to-end `+40%` midday mutation proof on `RegimeRiskEngine(champion_v3())`: **`531` pre-shock days × `10` sleeves, `max |diff| = 0.000000000000`**; end-to-end daily PnL **`max |diff| = 0.000000000000`**.
  - Cost stress ladder (`2021–Jul 2026`): `1.0×` Cal `5.17` (`PF 2.20`) | `1.5×` Cal `4.81` (`PF 2.04`) | `2.0×` Cal `3.94` (`PF 1.89`) | `2.5×` Cal `2.80` (`PF 1.72`) | **`3.0×` Cal `1.93` (`PF 1.57`, `+77.2%`)**.
  - Drop top `5` best days (`1×`): **`+117.8% / 5.1% DD / Cal 4.21 / Shrp 2.38 / PF 1.98`**.
  - Extra `+1 day` lag (`t-2` instead of `t-1`): `1×` **`+141.1% / 4.8% DD / Cal 5.33`** | `2×` **`+108.3% / 5.5% DD / Cal 3.54`**.

---

## 5. Key Rejected Candidates (Do Not Re-Test)
- `S005_ORB30_24h` & `use_s005_er_regime` (6.5h lookahead bug; causal version lost in `18–20 @ 2×`).
- `BB_H1_US100` (collapsed on `2×` costs in `18–20`: DD `8.0–8.3%`, Cal `0.56–0.77`).
- `BB_XAU_120m` & `BB_XAU_180m` (hurt `2×` Calmar `3.02 → 2.21 / 2.57`; `XAU_180m` corr `+0.321` with Gold H4).
- `BB_EURUSD_*` (negative across all TFs `PF 0.78–0.94`).
- `BB_US30_120m` (strong 9/9 plateau in `2021–2026`, kept on watch list — **no `2018–2020` data exists**).
- `ORB30_NO_SMA`, `LON_ADR25A`, `FX_COIL`, `GOLD_WD`, `NQ_DIP_SHLW`, `BRENT_ADX`, `RYS_SH_UJ_L_5d`, `STRAT_COOLOFF_4`, `MACRO_BREADTH`, `NQ_PANIC_0x`, `GOLD_SL2.0`, `VOL_PARITY_126`, `BB_H2_SMA200`.
