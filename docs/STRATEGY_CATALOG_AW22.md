# AW_MASTER_22 Frozen Strategy Catalog (Pre-Registered Commit `a203c8f`)

All parameters, buckets, weights, and scale factors were frozen strictly on `2018-01-01 .. 2021-12-31 UTC` DEV prior to unlocking blind `2022-2023` VAL. All 22/22 sleeves passed future-mutation zero-leak proofs (`0` changed pre-mutation trades).

| Sleeve | Bucket | Dir | DEV `n` (`L/S`) | `PF1` | **`PF2`** | `Fric%` | `H1/H2 (2x)` | Exact Causal Rule |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S03_US100` | Equities | L | 105 (105/0) | 2.12 | **1.80** | 18.0% | +5.2/+6.4 | US100 RTH-D1 (09:30-16:15 ET) | Red day & Close>=SMA200 -> Buy stop C+0.35*ATR10 | SL -2.6*ATR10, TP +2.45*ATR10, green-day stop exit, max 10d | L only |
| `S08_L72_US100` | Equities | L | 236 (236/0) | 1.48 | **1.29** | 26.0% | +24.6/+24.3 | US100 H1 | Close crosses above MA20+2.2*ATR20 | SL -2.5*ATR20, time exit 72h | L only |
| `S10_US100_b60` | Equities | LS | 153 (86/67) | 1.62 | **1.51** | 13.0% | +8.1/+17.6 | US100 M15 NY 09:30-10:00 ET | |move|/sd20 in [1.2,3.0], body/range>=0.60 | Follow direction, SL 1x range, EOD flat | L+S |
| `S10_US30_b75` | Equities | LS | 107 (62/45) | 1.39 | **1.30** | 17.0% | +6.8/+4.9 | US30 M15 NY 09:30-10:00 ET | |move|/sd20 in [1.2,3.0], body/range>=0.75 | Follow direction, SL 1x range, EOD flat | L+S |
| `S11_US100` | Equities | L | 88 (88/0) | 2.06 | **1.76** | 17.7% | +1.5/+9.4 | US100 D1 | Close>SMA200 & IBS<0.20 -> Buy next open | SL -2.5*ATR14, exit C>prevH or 5d | L only |
| `STR_US1_YJ_3d` | StressRev | L | 30 (30/0) | 1.89 | **1.73** | 13.0% | +2.5/+2.5 | US100+USDJPY D1 (QuantPedia 2025) | US100<=-0.75*ATR & USDJPY<=-0.50*ATR -> Buy US100 | SL -2.5*ATR, 3d hold | L only |
| `STR_US1_BR_3d` | StressRev | L | 35 (35/0) | 1.81 | **1.64** | 15.6% | +1.1/+3.4 | US100+BRENT D1 (QuantPedia 2025) | US100<=-0.75*ATR & BRENT<=-0.50*ATR -> Buy US100 | SL -2.5*ATR, 3d hold | L only |
| `ATRBO_BR_100_14` | Energy | LS | 49 (21/28) | 1.66 | **1.39** | 26.4% | +1.8/+7.6 | BRENTCMDUSD D1 | |C-prevC|>=1.00*ATR14 -> Follow direction | SL 2.0*ATR14, 14d hold | L+S |
| `DON20_BR` | Energy | LS | 33 (16/17) | 1.73 | **1.41** | 27.8% | -0.4/+7.3 | BRENTCMDUSD D1 | Close breaks 20d H/L | SL 2.5*ATR14, exit 10d opposite channel or 40d | L+S |
| `KC_BR_20_10` | Energy | LS | 37 (22/15) | 1.51 | **1.26** | 30.3% | +1.2/+2.9 | BRENTCMDUSD D1 | Close crosses EMA20 +/- 2.0*ATR14 | SL 2.0*ATR14, 10d hold | L+S |
| `RSI2_LS_BR` | Energy | LS | 53 (26/27) | 1.56 | **1.24** | 34.8% | +0.9/+0.7 | BRENTCMDUSD D1 (Connors) | >SMA200 & RSI2<10 Long; <SMA200 & RSI2>90 Short | SL 3.0*ATR14, exit SMA5 or 10d | L+S |
| `SRB_AU_60_08` | Gold | LS | 53 (33/20) | 1.65 | **1.44** | 22.3% | +2.6/+1.8 | XAUUSD D1 (Serban 2010) | 60d ret>+1% & 5d<=-0.8*ATR Long; mirror Short | SL 2.5*ATR14, 5d hold | L+S |
| `ATRBO_AU_125_10` | Gold | LS | 42 (22/20) | 1.35 | **1.17** | 32.8% | -0.2/+3.4 | XAUUSD D1 | |C-prevC|>=1.25*ATR14 -> Follow direction | SL 2.0*ATR14, 10d hold | L+S |
| `S03_XAUUSD` | Gold | L | 75 (75/0) | 1.44 | **1.21** | 32.2% | +1.1/+1.7 | XAUUSD D1 (Apollo) | Red day & Close>SMA200 -> Buy stop C+0.35*ATR10 | SL -2.6*ATR10, TP +2.45*ATR10, green-day exit, 10d | L only |
| `TOM_AU_1_3` | Gold | L | 47 (47/0) | 1.56 | **1.35** | 23.9% | +1.6/+1.1 | XAUUSD D1 (Lakonishok & Smidt 1988) | Turn-of-Month T-1 open -> T+3 close | SL -3.0*ATR14 | L only |
| `STSM60_AU` | Gold | LS | 65 (38/27) | 1.52 | **1.29** | 29.2% | +6.2/+0.3 | XAUUSD D1 (Moskowitz TSMOM) | Sign of 60d return | SL 2.5*ATR14, 15d hold | L+S |
| `IBS_EU_100_20` | FX | LS | 106 (42/64) | 1.38 | **1.21** | 29.4% | +3.0/+0.1 | EURUSD D1 | >SMA100 & IBS<0.20 Long; <SMA100 & IBS>0.80 Short | SL 3.0*ATR14, exit prevH/L or 10d | L+S |
| `CCR_ID_1d_UJ` | FX | LS | 148 (77/71) | 1.48 | **1.15** | 38.6% | -3.1/+10.4 | USDJPY D1->M15 causal | Inside-day break (first M15 touch, ambig=-1R) | SL opposite ID extreme, EOD flat | L+S |
| `S004_EG_10d` | FX | LS | 118 (65/53) | 1.43 | **1.25** | 27.6% | +7.7/+10.1 | EURGBP D1 (Turtle Soup 10d) | Sweep 10d H/L and close back inside | SL sweep+/-0.25*ATR, TP 2.5R, 5d max | L+S |
| `CRI_BR_S_5d` | Crisis | S | 22 (0/22) | 1.49 | **1.32** | 23.0% | +1.0/+1.1 | BRENTCMDUSD D1 | US100 RV10/RV60>=1.30 & C<SMA50 -> Short Brent | SL 2.5*ATR14, 5d hold | S only |
| `USDSQ_EU_S_5d` | Crisis | S | 23 | 1.55 | **1.46** | — | +1.4/+1.4 | EURUSD D1 | US100 RV10/RV60>=1.25 & C<SMA50 -> Short EURUSD | SL 2.5*ATR14, 5d hold | S only |
| `USDSQ_UJ_L_5d` | Crisis | L | 22 | 1.45 | **1.33** | — | +0.1/+1.6 | USDJPY D1 | US100 RV10/RV60>=1.25 & C<SMA50 -> Long USDJPY | SL 2.5*ATR14, 5d hold | L only |
