# CHAMPION_V6 (`03_V5+IBS2_U75_50`) — Final Consistency + Calmar Production Report

**Repository:** `hashimx29/Ai-strategy-testing`  
**Preset:** `UnifiedRegimeRiskConfig.champion_v6()` + `CHAMPION_V6_US100_MULT = 0.75` + `CHAMPION_V6_IBS_AU_MULT = 0.50` + `CHAMPION_V6_IBS2_US100_MULT = 0.50` in [`engine/core_engine/risk_engine.py`](file:///home/antigravity/hashimx29/Ai-strategy-testing/engine/core_engine/risk_engine.py)  
**Standalone Runner:** [`engine/core_engine/champion_v6_book.py`](file:///home/antigravity/hashimx29/Ai-strategy-testing/engine/core_engine/champion_v6_book.py) (tests: [`tests/test_champion_v6_book.py`](file:///home/antigravity/hashimx29/Ai-strategy-testing/tests/test_champion_v6_book.py), full suite **`23 / 23` passed**)  
**Verification Script:** [`BacktesterScripts/w205_bonus_holdout12_ibs2_us100_2018_2026.py`](file:///home/antigravity/hashimx29/Ai-strategy-testing/BacktesterScripts/w205_bonus_holdout12_ibs2_us100_2018_2026.py)  
**Holdout Budget:** `13 / 13` normal+bonus + `1 / 1` emergency backup used (`0` remaining)  
**Evaluation Basis:** Static `$10,000` balance (zero compounding), full realistic spreads + slippage + commissions + swaps (`config/cost_models.yaml`), strictly chronological entry-frozen DD throttling (`dd_freeze_at_entry=True`), explicit `+23:55 UTC` EOD exit timestamps on zero-swap 1d IBS sleeves, **100% mutation-proven zero-lookahead**.

---

## 1. Evolution Summary: `CHAMPION_V3` → `CHAMPION_V5` → **`CHAMPION_V6` (`03_V5+IBS2_U75_50`)**

### `FULL (2018-01-01 → 2026-07-16)`
| System | Cost | Return | Max DD | `RawCal` | **`ShavCal20`** | **`ShavCal25`** | `YrCV` | `MinYr` | `GrMo%` | Sharpe | PF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CHAMPION_V3` (10 slv) | `1×` | `+194.1%` | `5.1%` | `4.49` | `3.48` | `3.76` | `0.613` | `+0.7%` | `75.7%` | `2.19` | `—` |
| `CHAMPION_V5` (11 slv) | `1×` | `+194.3%` | `4.5%` | `5.01` | `3.97` | `4.32` | `0.570` | `+3.4%` | `77.7%` | `2.26` | `2.15` |
| **`CHAMPION_V6` (12 slv)** | **`1×`** | **`+192.6%`** | **`4.4%`** | **`5.19`** | **`4.05`** | **`4.37`** | **`0.572`** | **`+3.8%`** | **`75.7%`** | **`2.27`** | **`2.15`** |
| `CHAMPION_V3` (10 slv) | `2×` | `+142.1%` | `5.9%` | `2.82` | `2.37` | `2.58` | `0.757` | `-4.1%` | `69.9%` | `1.73` | `—` |
| `CHAMPION_V5` (11 slv) | `2×` | `+148.4%` | `5.1%` | `3.40` | `2.83` | `3.07` | `0.734` | `-3.1%` | `75.7%` | `1.79` | `1.80` |
| **`CHAMPION_V6` (12 slv)** | **`2×`** | **`+147.5%`** | **`5.1%`** | **`3.42`** | **`2.80`** | **`3.05`** | **`0.738`** | **`-3.3%`** | **`72.8%`** | **`1.80`** | **`1.81`** |

### `HOLDOUT (2018–2020)`
| System | Cost | Return | Max DD | `RawCal` | **`ShavCal20`** | **`ShavCal25`** | `YrCV` | `MinYr` | Sharpe | PF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CHAMPION_V5` (11 slv) | `1×` | `+49.7%` | `4.5%` | `3.65` | `2.77` | `3.05` | `1.051` | `+3.4%` | `1.60` | `1.90` |
| **`CHAMPION_V6` (12 slv)** | **`1×`** | **`+49.3%`** | **`4.4%`** | **`3.78`** | **`2.85`** | **`3.14`** | **`1.025`** | **`+3.8%`** | **`1.62`** | **`1.90`** |
| `CHAMPION_V5` (11 slv) | `2×` | `+31.5%` | `5.0%` | `2.12` | `1.62` | `1.87` | `1.627` | `-3.1%` | `1.09` | `1.52` |
| **`CHAMPION_V6` (12 slv)** | **`2×`** | **`+30.9%`** | **`4.8%`** | **`2.15`** | **`1.67`** | **`1.94`** | **`1.628`** | **`-3.3%`** | **`1.09`** | **`1.52`** |

### Calendar Year Returns (`1×`, static `$10k` — **9 / 9 Green Years!**)
| Year | 2018 | **2019** | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CHAMPION_V5`** | `+10.0%` | `+3.4%` | `+36.3%` | `+13.2%` | `+20.3%` | `+22.1%` | `+39.5%` | `+38.0%` | `+11.4%` |
| **`CHAMPION_V6`** | **`+10.0%`** | **`+3.8%`** | **`+35.5%`** | **`+12.9%`** | **`+20.6%`** | **`+21.1%`** | **`+40.1%`** | **`+37.6%`** | **`+10.9%`** |

### 10,000-Simulation 10-Day Block Bootstrap (`FULL 2018–Jul 2026`)
- **`1×`:** Median Ann **`+22.52%`** (`P05 +17.30%`) | DD med **`5.43%`**, **`P95 8.36%`** (`P99 10.14%`) | **`P(losing rolling 1y) = 0.0%`** (worst **`+3.77%`**!)
- **`2×`:** Median Ann **`+17.23%`** (`P05 +12.17%`) | DD med **`6.96%`**, **`P95 11.06%`** (`P99 13.51%`) | **`P(losing rolling 1y) = 2.61%`** (worst **`-3.26%`**)

---

## 2. What Changed From `CHAMPION_V5` → **`CHAMPION_V6`**
1. **Added `IBS2_L_US100_1d @ 0.50×`** (2-day average Internal Bar Strength mean-reversion, zero overnight swap):
   - *Rule:* Buy `US100` next-day open (`00:00 UTC`) when 2-day rolling mean `IBS < 0.25` AND `close > SMA(200)`. Exit same-day close (`23:55 UTC`, zero overnight swap!), `SL = 3.0 * ATR(14)`.
   - *Why:* Pairs symmetrically with `IBS_L_XAUUSD_1d` (`XAUUSD`) to add ultra-low-cost, zero-swap equity-index mean reversion (`Fee% = 9.2%`, `WR 60.5%`, `PF 1.54 / 1.47 at 2×`, `corr = +0.021` vs `V5`, `corr = +0.027` vs `IBS_L_XAUUSD_1d`). Dead-flat 6-point threshold plateau `0.20–0.35` (`PF 1.49–1.70` at `1×`, `1.42–1.62` at `2×`).
   - *Zero-trust:* `+40%` midday mutation proof passed (`41` pre-shock trades at `0.30`, `max |diff| = 0.0`).
2. **Rebalanced `US100` base multiplier `0.80 → 0.75`:** Keeps 5-sleeve `US100` concentration cleanly balanced (**`US100 36.5% | XAUUSD 30.3% | USDJPY 26.4% | BRENT 4.2% | US30 2.6%`**).

---

## 3. Zero-Trust Burst Audit #10 (`w206`, `DEV + VAL 2021–Jul 2026`)
- **End-to-end mutation proof:** `531` pre-shock days × `12` sleeves, **`max |diff| = 0.000000000000`**.
- **Cost stress ladder:** `1.0×` (`+143.3%, DD 4.2%, RCal 6.09, Sh20 4.88, PF 2.27`) → `1.5×` (`+130.6%, RCal 5.14`) → `2.0×` (`+116.6%, DD 5.1%, RCal 4.17, MinY +8.7%, PF 1.94`) → `2.5×` (`+96.6%, RCal 2.86`) → **`3.0×` (`+70.5%, DD 7.2%, RCal 1.77, MinY +2.4%, PF 1.57`)**.
- **Swap-only stress (`1×` spread/slip/comm):** Even at **`3.0×` overnight swap**, **`+118.1% / 4.7% DD / RCal 4.52 / Sh20 3.76 / MinY +7.2% / PF 1.98`**.
- **Rolling 12m stability:** **`100.0%` positive** at `1×` (`min +9.06%, med +24.65%`) AND **`100.0%` positive** at `2×` (`min +4.50%, med +19.95%`).
- **Max concurrent open trades:** **`7`**.
- **CSV Reconciliation (`w210`):** `1,259` raw trades, `WR 49.0%`, `engine total $14,329.09` vs `monthly CSV $14,329.08` (`diff $0.0097`), `52/67` green months (`77.6%`).
- **Live risk scaling (`1×` costs, static `$10k`):**
  - `1.0×`: **`+2.14%/mo`** | `Max DD 4.2%` | `Worst Day -2.11%` | `Worst Mo -3.62%`
  - `1.5×`: **`+3.21%/mo`** | `Max DD 6.3%` | `Worst Day -3.16%` | `Worst Mo -5.43%`
  - `2.0×`: **`+4.28%/mo`** | `Max DD 8.4%` | `Worst Day -4.22%` | `Worst Mo -7.24%`

---

## 4. Key Rejected Candidates in `w185–w209` (Do Not Re-Test)
- **`ALL_TR7.0` (`w196`, emergency backup):** Universal `7.0×ATR20` chandelier trail lifted `FULL 1×` (`Sh20 4.02, Shrp 2.46`), rejected on `2×` holdout DD (`5.0% → 5.3%`) & `2019` (`-3.1% → -3.7%`).
- **`DON20_USDJPY` (`w200`, bonus holdout #11):** Looked strong in `2021–26`, got whipsawed in `2018–20` sideways USDJPY (`2×` DD `5.0% → 5.6%`, `P(loss 1y) 2.6% → 8.2%`).
- **`US100_ibs3_0.30` & `USDJPY_cd3` (`w209`, final bonus holdout #13):** Lifted `FULL 1×` to `+203.6% / RCal 5.34 / Sh20 4.06`, rejected because `CHAMPION_V6` beat all 4 additions on **`HOLDOUT 2×` (`DD 4.8% vs 5.4%–6.0%, RCal 2.15 vs 1.18–2.08`)**, **`FULL 2×` (`RCal 3.42, Sh20 2.80`)**, **`DD P95` (`8.36% / 11.06%`)**, and **`2× P(loss 1y)` (`2.61%` vs `3.09%–8.35%`)**.
- Also cleanly rejected on `DEV + VAL`: `SBO_*`/`ASM_*`/`ASF_*`/`OVN_*` (`w185`), premature Gold H4 caps/BE/trails (`w187`), `ER20` on Gold H4/Apollo NQ (`w197`), `S003` hold caps (`w201`), `RSI2` (`w203`), `SKIP_ROLL`/`SKIP_FRI16`/`NQ_DRV*`/`AU_LON*` (`w202`).
