# WF_V2 Frozen Strategy Catalog (Pre-Registered Strictly on 2018–2021 DEV)

All 27 sleeves were discovered and verified **strictly on `2018-01-01 .. 2021-12-31 UTC` DEV** (zero peeking at `2022–2023`; vault `>= 2024-01-01` permanently sealed). Every sleeve passed:
- `engine/auditor/audit.py` **21/21 PASS**
- **Future-mutation zero-leak proof** (`+50%` OHLC mutation `>= 2021-01-01` → `0` changed pre-`2020-12-15` trades)
- **Strict `< 2022-01-01` VAL-script parity dry-check** (`27/27 EXACT MATCH`)
- **2× REAL Dukascopy costs** (spread floor + `$14/lot` FX comm + `4×` base slip + `2×` swap)

## Core Structural Innovations vs `AW_MASTER_22`
1. **Swap Drag Cut >2×:** `12/27` sleeves are **ZERO-SWAP (`$0.00` overnight financing, EOD flat)** — portfolio swap dropped from **`47.4%` (`AW22`)** to **`18.7%` (`WF_V2_EW_24`) / `22.4%` (`WF_V2_IV_24`) / `0.0%` (`WF_V2_ZERO_SWAP_12`)**.
2. **True Fresh-`$100` Annual DD Capping:** Scaled so **MAX fresh-`$100` `yrDD2` across all 4 DEV years (`2018–2021`) `<= 9.95%`** (eliminating cumulative-equity masking).
3. **70%-Excess-Shaved Normalized Return Mandate:** Evaluated on **both** `Shave > Median` and `Shave > $36/yr` (`3%/mo` goal).
4. **Global 2-of-3 Crisis Triggers:** `ROFF` (`FRBSF WP 2026-20`) and `GRVR` aggregate across `US100 + US30 + BRENT` (not Nasdaq alone).

| Sleeve | Bucket | Dir | `0-Swap` | `n` | `PF1` | **`PF2`** | `Net2` | `Fr1%` | `Swp%` | `YP` | Exact Causal Rule |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ZAR_NY_US100` | ZeroSwap_Eq | LS | Y | 379 | 1.28 | **1.17** | +22.0 | 26.3% | 0.0% | 3/4 | Exact Zarattini-Aziz-Barbon (2024) gap-adjusted 14d noise area (`bm=1.25`, max 1/day, no flip, `eod_sl`, **9/9 plateau**) |
| `S10_NY30_US100_b60` | ZeroSwap_Eq | LS | Y | 153 | 1.62 | **1.51** | +25.7 | 13.0% | 0.0% | 4/4 | NY 09:30–10:00 ET opening impulse (`z in [1.2,3.0], body/rng>=0.60`), SL `1×` rng, EOD flat |
| `S10_NY60_US30_b70` | ZeroSwap_Eq | LS | Y | 125 | 1.30 | **1.22** | +8.1 | 19.7% | 0.0% | 3/4 | NY 09:30–10:30 ET opening impulse (`z in [1.2,3.0], body/rng>=0.70`), SL `1×` rng, EOD flat |
| `TTUE_LS_US100` | ZeroSwap_Eq | LS | Y | 51 | 1.78 | **1.70** | +5.3 | 8.1% | 0.0% | 3/4 | Turnaround Tuesday (Mon `<-0.25*ATR` Long; Mon `>+0.25*ATR & <SMA50` Short), NY cash EOD flat |
| `TTUE_LS_US30` | ZeroSwap_Eq | LS | Y | 62 | 1.64 | **1.57** | +5.7 | 7.7% | 0.0% | 3/4 | Turnaround Tuesday twin on `US30` (beats Mon/Wed/Fri placebos) |
| `H0W1_US30_t10` | ZeroSwap_Hyb | LS | Y | 152 | 1.49 | **1.43** | +8.1 | 8.7% | 0.0% | 3/4 | Prior-week `|ret|>=1.0*ATR_W1` reversal executed daily-flat Mon–Fri NY cash (**12/15 cross-mkt plateau**) |
| `H0W1_USDJPY_t10` | ZeroSwap_Hyb | LS | Y | 114 | 1.69 | **1.43** | +5.0 | 23.9% | 0.0% | 3/4 | Same weekly reversal on `USDJPY`, 07–20 UTC daily-flat |
| `H0W1_XAUUSD_t10` | ZeroSwap_Hyb | LS | Y | 106 | 1.30 | **1.16** | +2.4 | 29.5% | 0.0% | 2/4 | Same weekly reversal on `XAUUSD`, 07–20 UTC daily-flat |
| `H0_STR_YJ_US100_2d` | ZeroSwap_Hyb | L | Y | 58 | 1.61 | **1.52** | +5.3 | 10.3% | 0.0% | 3/4 | `US100<=-0.75*ATR & USDJPY<=-0.50*ATR` → `2d` NY cash daily-flat Long `US100` |
| `H0_STR_YJ_US30_2d` | ZeroSwap_Hyb | L | Y | 70 | 1.47 | **1.42** | +5.8 | 8.4% | 0.0% | 4/4 | Same stress-reversal signal → `2d` NY cash daily-flat Long `US30` |
| `H0_S11_L_US100_4d` | ZeroSwap_Hyb | L | Y | 364 | 1.36 | **1.29** | +17.4 | 15.3% | 0.0% | 3/4 | `C>SMA200 & IBS<0.20` → `4d` NY cash daily-flat Long `US100` |
| `ROFF_AU_L_z125_h5` | Crisis | L | N | 20 | 2.61 | **2.27** | +5.1 | 13.6% | 66.6% | 3/4 | Global 3-mkt `5d` risk-appetite shock `z<=-1.25` (FRBSF WP 2026-20) → Long Gold `5d` (**8/9 plateau**) |
| `ROFF_BR_S_z125_h5` | Crisis | S | N | 22 | 2.53 | **2.18** | +5.0 | 13.4% | 51.2% | 3/4 | Same shock → Short Brent `5d` (**7/9 plateau**) |
| `H0_RISK_S_BR_2d` | Crisis | S | Y | 94 | 1.64 | **1.34** | +5.7 | 28.6% | 0.0% | 2/4 | Same shock → `2d` daily-flat Short Brent (`$0` swap!) |
| `GRVR_BR_S_12_h7` | Crisis | S | N | 26 | 1.72 | **1.48** | +3.3 | 21.4% | 58.5% | 3/4 | 3-mkt `RV10/RV60>=1.20` & 2-of-3 `<SMA50` → Short Brent `7d` (**27/36 GRVR plateau**) |
| `GRVR_EU_S_11_h5` | Crisis | S | N | 37 | 1.58 | **1.47** | +3.6 | 13.7% | 30.8% | 4/4 | 3-mkt `RV10/RV60>=1.10` & 2-of-3 `<SMA50` → Short `EURUSD` `5d` |
| `GRVR_UJ_L_11_h5` | Crisis | L | N | 37 | 1.47 | **1.35** | +3.2 | 17.9% | 42.3% | 2/4 | 3-mkt `RV10/RV60>=1.10` & 2-of-3 `<SMA50` → Long `USDJPY` `5d` |
| `EOMR_EURGBP_l18_h2` | FX_Rebal | LS | N | 47 | 2.49 | **2.10** | +4.2 | 16.0% | 23.9% | 4/4 | Month-end FX hedge rebalance (`T-1..T+2` fade `18d` move; **9/9 plateau**, beats mid-month placebo) |
| `EOMR_EURUSD_l18_h2` | FX_Rebal | LS | N | 47 | 1.73 | **1.54** | +3.1 | 17.8% | 35.2% | 4/4 | Same month-end rebalance on `EURUSD` (**8/9 plateau**) |
| `S004_EURGBP_l10_r25` | FX_Rebal | LS | N | 118 | 1.43 | **1.25** | +17.6 | 27.7% | 26.8% | 4/4 | Turtle Soup `10d` sweep & reclaim (`0.25*ATR` buffer, `2.5R` TP, `5d` max; **11/12 plateau**) |
| `RYS_SH_UJ_L_5d` | FX_Rebal | L | N | 49 | 1.60 | **1.44** | +5.0 | 18.3% | 42.0% | 3/4 | Real-yield spike fade (`Gold>=+0.75*ATR & USDJPY<=-0.50*ATR`) → Long `USDJPY` `5d` |
| `S004_XAUUSD_l10_r25` | Gold | LS | N | 101 | 1.52 | **1.34** | +17.8 | 23.4% | 44.8% | 4/4 | Turtle Soup `10d` sweep & reclaim on Gold (**12/12 plateau**, exact same params as `EURGBP`!) |
| `SRB_AU_60_08` | Gold | LS | N | 52 | 1.57 | **1.35** | +3.2 | 25.4% | 59.7% | 3/4 | Serban (2010) 5d pullback inside 60d Gold trend (**9/9 plateau**) |
| `TOM_XAUUSD` | Gold | L | N | 47 | 1.75 | **1.51** | +4.4 | 20.9% | 63.8% | 2/4 | Turn-of-Month Gold (`T-1` open → `T+3` close) |
| `W1R_US30_t08_s15` | Anchor | LS | N | 47 | 2.08 | **1.95** | +6.1 | 8.9% | 74.4% | 4/4 | Optional Anchor: `US30` weekly extreme reversal swing (**6/6 plateau**) |
| `S03_US100` | Anchor | L | N | 97 | 1.54 | **1.36** | +5.8 | 22.9% | 76.2% | 2/4 | Optional Anchor: `S03` Apollo RTH-D1 red-day stop-entry |
| `DON20_BR` | Anchor | LS | N | 33 | 1.70 | **1.38** | +6.2 | 28.8% | 82.7% | 3/4 | Optional Anchor: Brent `20d` Donchian breakout |

---

## `WF_V3` Pre-Registered Addon (`commit 8785f16`, `+3` Zero-Swap `OUTD_FADE` Sleeves)
- **Warmup Integrity Note:** `US100` `M15/H1` parquet starts `2018-01-01`, so `H0_STR_YJ_US100_2d`, `H0_S11_L_US100_4d`, and `S03_US100` have `0` trades in `2018` (strictly honest warmup, zero lookahead).
- **Zero-Swap Outside-Day Exhaustion Fade (`OUTD_FADE`, `3/3` zero-leak proofs `PASS`, `0.0%` swap, `2`-sided):**

| Sleeve | Bucket | Dir | `0-Swap` | `n` | `PF1` | **`PF2`** | `Net2` | `Fr1%` | `YP` | Exact Causal Rule |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `OUTD_US30_s10_h1` | ZeroSwap_Hyb | LS | Y | 104 | 1.53 | **1.43** | +8.3 | 13.4% | 4/4 | Prior D1 outside bar (`H>pH & L<pL`) → fade direction `07–20 UTC` flat (`SL 1.0*ATR`, **6/6 plateau**) |
| `OUTD_XAUUSD_s10_h2` | ZeroSwap_Hyb | LS | Y | 203 | 1.38 | **1.19** | +7.6 | 32.1% | 2/4 | Same rule on Gold, `2` daily-flat sessions (`SL 1.0*ATR`, **6/6 plateau**) |
| `OUTD_EURGBP_s10_h1` | ZeroSwap_Hyb | LS | Y | 93 | 1.51 | **1.23** | +4.5 | 33.3% | 3/4 | Same rule on `EURGBP`, `1` daily-flat session (`SL 1.0*ATR`, **3/3 `h1` plateau**) |

- **`WF_V3_IV_27` (`DEV 2×`, `MAX yrDD2<=9.96%`):** `Raw2=+4.30%/m`, **`ShM2=+3.89%/m`**, **`ShG2=+3.28%/m`**, `1× ShM1=+5.24%/m`, `Sh2=+2.56`, **`DSR(N=1350)=0.993`**, **`Swap=18.4%`**, `4/4` WF folds+.
- **`WF_V3_ZERO_SWAP_15` (`DEV 2×`, `0.0%` SWAP!):** `Raw2=+3.39%/m`, **`ShM2=+3.06%/m`**, `ShG2=+2.93%/m`, `1× ShM1=+4.19%/m`.
