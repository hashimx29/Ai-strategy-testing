# Systematic Strategy Discovery & Validation Methodology

This playbook unifies the creator's full workflow (Days 5, 14, 16, 20, 30, 38, 45, 90, and 100), the three forensic PDFs (**Apollo**, **Gotobi Fix**, **Turtle Soup Extended**), and [GUIDE.md](../GUIDE.md) into a single repeatable, **zero-cheat** process.

---

## 1. Sourcing Real Ideas ("Seeds"), Never Generic AI Prompts
* **AI Detective pattern (Vid 04):** Asking an LLM directly for "a profitable strategy" produces generic RSI/MA noise. Start from real trader observations, structural flows (calendar fixes like Gotobi, opening ranges, rebalancing), academic papers (arXiv `q-fin.TR`/`q-fin.ST`/`q-fin.CP`), and hidden pieces (filters buried inside videos/comments).
* **Log the hypothesis *before* testing** (mechanism, participant forced to trade, session/timeframe, and what would falsify it) into `StrategyBriefs/`.
* **Check `Logs/PRETESTED_STRATEGY.db`** first to avoid duplicating tested concepts.

## 2. Permanent Data Hygiene & Splitting
* **Vault Lock (permanent):** Quarantine future holdout data (`>= 2023-01-01` here) outside working directories with `chmod 0400`, SHA-256 checksums, and a hard `RuntimeError` assertion in `data_loader.py`.
* **Dev (`<= 2019-12-31`):** EDA, baseline coding, missing-parameter estimation, small plateau sweeps, max **3 earned variants per family**.
* **Validation (`2020–2022`):** **Single frozen read.** Editing after viewing Validation downgrades that period to `CORROBORATION_ONLY`.

## 3. Exploratory Data Analysis *Before* Coding (Day 16)
Run `engine/research/eda_profiler.py` on **Dev only** to measure each market's real behavior before picking strategy families:
* **Directional drift & % green days** (e.g., `US100` `+16.25%/yr` — never test shorts against drift without a drift control!).
* **Intraday U-shape volatility** (open vs. midday ratio — confirms when momentum vs. range logic fits).
* **Volatility clustering** (ACF of `|r|`) and **Kaufman ER `< 0.30` share** (e.g., `EURGBP` 73.2% ranging vs. trending assets).

## 4. Fair Rulers & Anti-Cheat Execution Rules
* **Scale everything by volatility (`ATR` / "normal day"):** Fixed-point offsets/stops shrink in relative terms when prices rise 10× (Turtle Soup Trap #1).
* **Mandatory positive costs:** Real bid/ask spread (floored at broker baseline), dual entry+exit commission, `2×` adverse slippage (`5×` news), gap-through-stop fills at open, **SL-first** intrabar conflict resolution, and **overnight swap/financing** (triple-swap day included — Day 90 killed multiple strategies where swap exceeded gross profit!).
* **21-Check Automated Auditor (`engine/auditor/audit.py`):** AST scan + dynamic truncation invariance (Check O) must pass before *both* prescreen and backtest.

## 5. The Two-Stage Funnel (Fast Filter → Full Rigor)
1. **Prescreen (`engine/validation/prescreen.py`):** Raw trigger *without filters*, generic 5-bar/ATR exit, **full costs + 1% hard cap + 1 trade/day/pair**, vs. 100-run Monte Carlo null. Reject immediately if `z < -0.25`.
2. **Full Backtest:** Add only simple, economically justified rules (e.g., D1 `SMA20` trend filter, tight-coil filter, session anchor). Max **3 variants/family** — V2 only earns a shot if V1 passed prescreen and beat `-5%/mo` in backtest.
3. **Mandatory Kill-Tests (`engine/validation/statistical_rigor.py`):**
   * **5,000-trial Random-Entry Coin-Flip Control** (same-year random days + circularly shifted real calendar). Long-only index systems *must* beat random drift!
   * **Ordinary-Day & ±5 Min Placebo Controls** (essential for calendar/time strategies like Gotobi Fix).
   * **Flipped-Signal / No-Filter Ablation** (Apollo §11).
   * **Top-3-Trades Removal Check:** If removing the 3 best trades flips net R negative, you found 3 lucky trades, not an edge.
   * **Parameter Plateau & Ensemble** (Apollo Test 5: neighbor settings must all survive; equal-weight ensembles lower drawdown).
   * **Deflated Sharpe Ratio (DSR)** penalized by `PRETESTED_STRATEGY.db` cumulative trial count (critical after Day 20 sweeps!).
   * **2× Cost Stress & Swap-Free vs. Full-Swap Waterfall**.
   * **Neutral Invalidator Report:** Explicitly list every weakness honestly.

## 6. Building a "Book" (Day 45 & Day 90)
* A mediocre uncorrelated sleeve (`PF 1.2–1.3`) that earns while your main sleeve bleeds is worth **more** than a `PF 1.8` clone.
* Measure **drawdown correlation** (underwater curves), *not* just return correlation (`engine/validation/portfolio_book.py`).
* Compare **fixed-base risk** (prop-firm payout style) vs. **compounded risk** (personal account style), and run rolling-start **fixed vs. trailing drawdown** prop simulations.
* Enforce live-readiness guards: no reverse trading/hedging, optional Friday close, CPI/FOMC/NFP ±5 min filter, `-5%` daily kill switch, and **native broker real-tick parity** before risking real capital.
