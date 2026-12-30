"""Causal Multi-Layer Risk Engine for Portfolio & Per-Strategy Regime Scaling.

Strict anti-lookahead guarantee:
  Every multiplier applied on day `t` is computed SOLELY from realized (or ghost-tracked)
  PnL available up to day `t-1` close. Zero peeking at day `t`.

Supported layers (usable standalone or composed):
  1. portfolio_vol_target     : Moreira-Muir (2017) realized-vol targeting on book PnL
  2. portfolio_dd_throttle    : Smooth lagged drawdown throttle with optional hysteresis
  3. strategy_regime_momentum : Per-strategy lagged rolling Sharpe/return regime scaling
  4. strategy_dd_throttle     : Scale-invariant per-strategy DD/vol throttle (unitless z-DD)
  5. strategy_corr_throttle   : Ghost-tracked pairwise correlation throttle (scales lower
                                rolling-Calmar sleeve when pair corr exceeds threshold)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RiskEngineConfig:
    """Configuration for causal multi-layer regime risk scaling."""

    # Global bounds applied to final per-strategy multiplier
    min_mult: float = 0.25
    max_mult: float = 1.50

    # Layer 1: Portfolio Volatility Targeting
    use_port_vol_target: bool = False
    vol_lookback: int = 42
    vol_target_mode: str = "expanding_median"  # "expanding_median" or "fixed"
    vol_fixed_target: float = 0.0
    vol_min_mult: float = 0.40
    vol_max_mult: float = 1.50

    # Layer 2: Portfolio Drawdown Throttle (static-base % DD)
    use_port_dd_throttle: bool = False
    base_capital: float = 10000.0
    dd_tiers: tuple[tuple[float, float], ...] = ((1.5, 0.70), (3.0, 0.45), (5.0, 0.25))
    dd_hysteresis_pct: float = 0.35

    # Layer 3: Per-Strategy Regime Momentum (lagged rolling Sharpe / return)
    use_strat_momentum: bool = False
    mom_lookback: int = 63
    mom_good_mult: float = 1.25
    mom_neutral_mult: float = 1.00
    mom_bad_mult: float = 0.40
    mom_good_sharpe: float = 0.75
    mom_bad_sharpe: float = 0.0

    # Layer 4: Per-Strategy Scale-Invariant Drawdown Throttle (unitless DD / (vol*sqrt(W)))
    use_strat_dd_throttle: bool = False
    sdd_vol_lookback: int = 63
    sdd_soft_z: float = 0.80
    sdd_hard_z: float = 1.50
    sdd_soft_mult: float = 0.65
    sdd_hard_mult: float = 0.30

    # Layer 5: Ghost-Tracked Pairwise Correlation Throttle
    use_corr_throttle: bool = False
    corr_lookback: int = 63
    corr_high_thr: float = 0.45
    corr_low_thr: float = 0.30
    corr_throttled_mult: float = 0.40
    corr_min_active_days: int = 10


class RiskEngine:
    """Strictly causal risk-scaling engine operating on daily sleeve PnL DataFrames."""

    def __init__(self, cfg: RiskEngineConfig | None = None):
        self.cfg = cfg or RiskEngineConfig()

    def compute_multipliers(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame of causal daily multipliers aligned to `raw_df`."""
        cfg = self.cfg
        idx = raw_df.index
        cols = list(raw_df.columns)
        n = len(idx)

        mult = pd.DataFrame(1.0, index=idx, columns=cols, dtype=float)

        # Track live-scaled equity incrementally when portfolio DD throttle is enabled
        # Otherwise vectorized layers run first and stay strictly lagged t-1.

        # --- Layer 3: Per-Strategy Regime Momentum (ghost-tracked raw PnL) ---
        if cfg.use_strat_momentum:
            rm = self._strat_momentum_mults(raw_df)
            mult = mult * rm

        # --- Layer 4: Per-Strategy Scale-Invariant DD Throttle (ghost-tracked raw PnL) ---
        if cfg.use_strat_dd_throttle:
            sdd = self._strat_dd_mults(raw_df)
            mult = mult * sdd

        # --- Layer 5: Ghost-Tracked Pairwise Correlation Throttle ---
        if cfg.use_corr_throttle:
            cm = self._corr_throttle_mults(raw_df)
            mult = mult * cm

        # --- Layer 1: Portfolio Volatility Targeting (strictly lagged t-1) ---
        if cfg.use_port_vol_target:
            port_raw = raw_df.sum(axis=1)
            pv = self._port_vol_mults(port_raw)
            mult = mult.mul(pv, axis=0)

        # --- Layer 2: Portfolio Drawdown Throttle (causal on lagged live equity) ---
        if cfg.use_port_dd_throttle:
            raw_np = raw_df.to_numpy(dtype=float)
            m_np = mult.to_numpy(dtype=float, copy=True)
            eq = 0.0
            peak = 0.0
            cur_dd_m = 1.0
            tier_idx = -1  # -1 = full size
            tiers = sorted(cfg.dd_tiers, key=lambda x: x[0])

            for t in range(n):
                dd_pct = max(peak - eq, 0.0) / cfg.base_capital * 100.0
                # Step deeper if DD crosses higher tier
                new_idx = tier_idx
                for k, (thr, _) in enumerate(tiers):
                    if dd_pct >= thr:
                        new_idx = max(new_idx, k)
                # Recover with hysteresis if DD falls sufficiently below current tier
                while new_idx >= 0 and dd_pct < tiers[new_idx][0] - cfg.dd_hysteresis_pct:
                    new_idx -= 1
                tier_idx = new_idx
                cur_dd_m = 1.0 if tier_idx < 0 else tiers[tier_idx][1]

                m_np[t, :] = np.clip(m_np[t, :] * cur_dd_m, cfg.min_mult, cfg.max_mult)
                day_pnl = float(np.sum(raw_np[t, :] * m_np[t, :]))
                eq += day_pnl
                if eq > peak:
                    peak = eq
            mult = pd.DataFrame(m_np, index=idx, columns=cols)
        else:
            mult = mult.clip(lower=cfg.min_mult, upper=cfg.max_mult)

        return mult

    def apply(self, raw_df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
        """Compute causal multipliers and return (scaled_portfolio_daily, multipliers_df)."""
        mult = self.compute_multipliers(raw_df)
        scaled = (raw_df * mult).sum(axis=1)
        return scaled, mult

    def _port_vol_mults(self, port_raw: pd.Series) -> pd.Series:
        cfg = self.cfg
        # Realized daily std lagged by 1 day
        vol = port_raw.rolling(cfg.vol_lookback, min_periods=max(10, cfg.vol_lookback // 2)).std().shift(1)
        if cfg.vol_target_mode == "fixed" and cfg.vol_fixed_target > 0:
            target = pd.Series(cfg.vol_fixed_target, index=port_raw.index, dtype=float)
        else:
            # Causal expanding median of realized vol (strictly lagged, zero lookahead)
            target = vol.expanding(min_periods=20).median()
        scale = (target / vol.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        return scale.clip(lower=cfg.vol_min_mult, upper=cfg.vol_max_mult)

    def _strat_momentum_mults(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        w = cfg.mom_lookback
        # Shift(1) guarantees strict t-1 causality
        lag_df = raw_df.shift(1)
        rmean = lag_df.rolling(w, min_periods=20).mean()
        rstd = lag_df.rolling(w, min_periods=20).std().replace(0.0, np.nan)
        rshrp = (rmean / rstd) * np.sqrt(252.0)

        out = pd.DataFrame(cfg.mom_neutral_mult, index=raw_df.index, columns=raw_df.columns, dtype=float)
        out = out.mask(rshrp >= cfg.mom_good_sharpe, cfg.mom_good_mult)
        out = out.mask(rshrp < cfg.mom_bad_sharpe, cfg.mom_bad_mult)
        return out

    def _strat_dd_mults(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        w = cfg.sdd_vol_lookback
        lag_df = raw_df.shift(1).fillna(0.0)
        cum = lag_df.cumsum()
        peak = cum.cummax()
        dd = (peak - cum).clip(lower=0.0)
        # Normalize DD by sleeve's own rolling quarterly volatility (scale-invariant)
        scale_denom = (lag_df.rolling(w, min_periods=20).std() * np.sqrt(w)).replace(0.0, np.nan)
        z_dd = (dd / scale_denom).fillna(0.0)

        out = pd.DataFrame(1.0, index=raw_df.index, columns=raw_df.columns, dtype=float)
        out = out.mask(z_dd >= cfg.sdd_soft_z, cfg.sdd_soft_mult)
        out = out.mask(z_dd >= cfg.sdd_hard_z, cfg.sdd_hard_mult)
        return out

    def _corr_throttle_mults(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        cols = list(raw_df.columns)
        n = len(raw_df)
        k = len(cols)
        w = cfg.corr_lookback
        raw_np = raw_df.to_numpy(dtype=float)
        out = np.ones((n, k), dtype=float)
        # State matrix for pairwise hysteresis: True if pair (i,j) currently throttled
        pair_active = np.zeros((k, k), dtype=bool)

        for t in range(w + 1, n):
            win = raw_np[t - w:t, :]  # strictly t-w .. t-1
            # Rolling Calmar proxy per sleeve on trailing window
            cals = np.zeros(k, dtype=float)
            stds = np.std(win, axis=0)
            active_cnt = np.sum(win != 0.0, axis=0)
            for i in range(k):
                cs = np.cumsum(win[:, i])
                pk = np.maximum.accumulate(np.insert(cs, 0, 0.0))[1:]
                dd = float(np.max(pk - cs))
                tot = float(cs[-1])
                cals[i] = (tot / dd) if dd > 1e-6 else (1e3 if tot > 0 else -1e3)

            if np.sum(stds > 1e-9) < 2:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = np.corrcoef(win.T)
            corr = np.nan_to_num(corr, nan=0.0)

            throttled = np.zeros(k, dtype=bool)
            for i in range(k):
                if active_cnt[i] < cfg.corr_min_active_days or stds[i] < 1e-9:
                    continue
                for j in range(i + 1, k):
                    if active_cnt[j] < cfg.corr_min_active_days or stds[j] < 1e-9:
                        continue
                    cval = corr[i, j]
                    if not pair_active[i, j] and cval >= cfg.corr_high_thr:
                        pair_active[i, j] = True
                    elif pair_active[i, j] and cval <= cfg.corr_low_thr:
                        pair_active[i, j] = False
                    if pair_active[i, j]:
                        # Throttle whichever sleeve has lower rolling Calmar
                        victim = i if cals[i] <= cals[j] else j
                        throttled[victim] = True
            for i in range(k):
                if throttled[i]:
                    out[t, i] = cfg.corr_throttled_mult

        return pd.DataFrame(out, index=raw_df.index, columns=cols)


@dataclass(frozen=True)
class UnifiedRegimeRiskConfig:
    """Single unified config for RegimeRiskEngine (both scale-UP and scale-DOWN)."""

    # Uniform textbook market-regime trend parameters (NOT tuned per sleeve)
    trend_ma_col: str = "above_sma100"
    prime_ma_col: str = "above_sma50"
    prime_atr_low: float = 0.25
    prime_atr_high: float = 0.85

    # Volatility gate for FX pivot sleeve
    fx_dead_atr_pctile: float = 0.20
    fx_active_atr_low: float = 0.50
    fx_active_atr_high: float = 0.90

    # Symmetric regime multipliers
    hostile_mult: float = 0.00   # scale DOWN / step aside in hostile regimes
    neutral_mult: float = 1.00   # baseline size in normal regimes
    prime_mult: float = 1.25     # scale UP in confirmed aligned strong regimes

    # Portfolio-wide safety valve (lagged static-base DD throttle + hysteresis)
    base_capital: float = 10000.0
    use_dd_throttle: bool = True
    dd_tiers: tuple[tuple[float, float], ...] = ((1.5, 0.70), (3.0, 0.45), (5.0, 0.25))
    dd_hysteresis_pct: float = 0.35

    # Ghost-tracked correlation redundancy guard
    use_corr_guard: bool = True
    corr_lookback: int = 63
    corr_high_thr: float = 0.45
    corr_low_thr: float = 0.30
    corr_throttled_mult: float = 0.40

    # Optional v2 logical per-strategy regime layers (all default False for backward compatibility)
    # 1) Long-only US100 swing/dip vol-regime scaling (S003_Apollo_NQ, D90_5_NQ_Dip):
    #    avoid top-quartile panic vol crashes, scale up in calm bull trends.
    use_nq_vol_regime: bool = False
    nq_vol_high_pctile: float = 0.75
    nq_vol_calm_pctile: float = 0.50
    nq_vol_high_mult: float = 0.25
    nq_vol_calm_mult: float = 1.50

    # 2) Intraday US100 ORB trend-efficiency scaling (S005_ORB30_24h):
    #    scale up out of noisy/choppy daily closes, scale down in smooth grinding trends.
    use_s005_er_regime: bool = False
    s005_er_thr: float = 0.30
    s005_chop_mult: float = 1.25
    s005_trend_mult: float = 0.50

    # 3) USDJPY breakout trend-efficiency scaling (D90_2_Yen_BO, D90_3_Lon_BO_r30):
    #    scale up when FX is trending cleanly, scale down in chop.
    use_fx_bo_er_regime: bool = False
    fx_bo_er_thr: float = 0.30
    fx_bo_trend_mult: float = 1.50
    fx_bo_chop_mult: float = 0.75

    # 4) Risk-off Brent short efficiency guard (H0_RISK_S_BR_2d):
    #    scale down during sustained directional equity trends.
    use_brent_er_regime: bool = False
    brent_er_thr: float = 0.30
    brent_chop_mult: float = 1.00
    brent_trend_mult: float = 0.50

    # 5) Gold breakout aligned-bull scale-up (D90_1_Gold_BO_H14)
    gold_prime_mult: float = 1.00

    # 6) Institutional FX session liquidity filter for London breakout (D90_3_Lon_BO_r30):
    #    trade London Open (07-09 UTC) & London/NY Overlap (12-13 UTC); skip dead lunch (10-11) & late fade (14+).
    use_lon_active_hrs: bool = False

    # 7) Chronological live-trading DD throttle parity: when True, freeze the portfolio DD tier
    #    at each trade's ENTRY timestamp using only closed equity realized up to that entry.
    dd_freeze_at_entry: bool = False

    # 8) Universal BB(3.6) coiled-range breakout scaling (D90_2_Yen_BO, BB_H2_US100, BB_H4_US100, BB_US30_120m):
    #    3.6-sigma breakouts erupt strongest out of coiled low-efficiency ranges (ER20 < 0.20 -> 1.50x).
    #    Optional US100 climax exhaustion guard (ER20 >= 0.50 -> bb_overext_mult).
    use_bb_coiled_er_regime: bool = False
    bb_coiled_er_thr: float = 0.20
    bb_coiled_mult: float = 1.50
    bb_overext_er_thr: float = 0.50
    bb_overext_mult: float = 1.00

    # 9) Top-quartile panic-vol guard for Gold breakout (D90_1_Gold_BO_H14):
    #    same physics as use_nq_vol_regime (avoid whipsaw blow-off vol >= 75th pctile -> 0.25x).
    use_gold_panic_vol_guard: bool = False
    gold_vol_high_pctile: float = 0.75
    gold_vol_high_mult: float = 0.25

    # Hard cap
    max_mult: float = 1.50

    @classmethod
    def champion_v3(cls, base_capital: float = 10000.0) -> "UnifiedRegimeRiskConfig":
        """Verified 05_C10_FULL_V3 production configuration (w156 Holdout #8)."""
        return cls(
            base_capital=base_capital,
            trend_ma_col="above_sma200",
            hostile_mult=0.0,
            neutral_mult=1.0,
            prime_mult=1.0,
            use_dd_throttle=True,
            dd_tiers=((4.0, 0.50), (8.0, 0.25)),
            dd_hysteresis_pct=0.75,
            use_corr_guard=False,
            use_nq_vol_regime=True,
            use_lon_active_hrs=True,
            dd_freeze_at_entry=True,
            use_bb_coiled_er_regime=True,
            bb_coiled_er_thr=0.20,
            bb_coiled_mult=1.50,
            bb_overext_er_thr=0.50,
            bb_overext_mult=0.50,
            use_gold_panic_vol_guard=True,
            gold_vol_high_pctile=0.75,
            gold_vol_high_mult=0.25,
        )

    @classmethod
    def champion_v5(cls, base_capital: float = 10000.0) -> "UnifiedRegimeRiskConfig":
        """Verified 02_V4_U80 production configuration (w181 Holdout #10):
        V3 engine + IBS_L_XAUUSD_1d (0.50x, explicit +23:55 UTC exit) + US100 x 0.80 asset balance.
        """
        return cls.champion_v3(base_capital=base_capital)

    @classmethod
    def champion_v6(cls, base_capital: float = 10000.0) -> "UnifiedRegimeRiskConfig":
        """Verified 03_V5+IBS2_U75_50 production configuration (w205 Holdout #12):
        V3 engine + IBS_L_XAUUSD_1d (0.50x) + IBS2_L_US100_1d (thr=0.25, 0.50x, zero swap)
        + US100 base rebalanced to 0.75x.
        """
        return cls.champion_v3(base_capital=base_capital)


# Asset-class balance multiplier for CHAMPION_V5 (02_V4_U80): reduces 4-sleeve US100
# concentration relative to 2-sleeve USDJPY and 3-sleeve XAUUSD.
CHAMPION_V5_US100_MULT: float = 0.80
CHAMPION_V5_IBS_AU_MULT: float = 0.50

# Asset-class balance multipliers for CHAMPION_V6 (03_V5+IBS2_U75_50, 12 sleeves).
CHAMPION_V6_US100_MULT: float = 0.75
CHAMPION_V6_IBS_AU_MULT: float = 0.50
CHAMPION_V6_IBS2_US100_MULT: float = 0.50



class RegimeRiskEngine:
    """ONE unified, strictly causal Risk Engine with BOTH scale-UP and scale-DOWN.

    Combines:
      1. Ex-ante per-strategy market-regime scaling ("why / how / when"):
         - Long-only trend/dip sleeves (S003, D90_5, D90_1, D90_2):
             hostile (close < SMA100)            -> 0.00x (step aside)
             neutral (close >= SMA100)           -> 1.00x
             prime   (>= SMA100 & >= SMA50 &
                      healthy ATR [0.25, 0.85])  -> 1.25x (scale up)
         - Volatility-sensitive FX pivot sleeve (D90_7_Yen_FR_nWed):
             hostile (ATR_pctile < 0.20)         -> 0.00x (dead/cost-eaten)
             neutral (0.20 <= ATR_pctile < 0.50) -> 1.00x
             prime   (0.50 <= ATR_pctile <= 0.90)-> 1.25x (active healthy range)
         - Already-conditioned / crisis sleeves (S005, D90_3, ROFF_AU, H0_RISK_BR):
             1.00x base (avoid over-filtering).
      2. Portfolio-wide smooth lagged DD throttle with hysteresis (protects in unseen crashes).
      3. Ghost-tracked pairwise correlation guard (throttles lower-Calmar redundant sleeve).
    """

    TREND_LONG_ASSET = {
        "S003_Apollo_NQ": "US100",
        "D90_5_NQ_Dip": "US100",
        "D90_1_Gold_BO_H14": "XAUUSD",
        "D90_2_Yen_BO": "USDJPY",
    }
    TREND_SHORT_ASSET = {
        "D90_2_Yen_BO_SHORT": "USDJPY",
    }
    VOL_FX_ASSET = {
        "D90_7_Yen_FR_nWed": "USDJPY",
    }

    def __init__(self, cfg: UnifiedRegimeRiskConfig | None = None):
        self.cfg = cfg or UnifiedRegimeRiskConfig()

    def _compute_regime_mults(
        self,
        cols: list[str],
        idx: pd.DatetimeIndex,
        regimes: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        cfg = self.cfg
        m = pd.DataFrame(cfg.neutral_mult, index=idx, columns=cols, dtype=float)

        for col in cols:
            if col in self.TREND_LONG_ASSET:
                r = regimes[self.TREND_LONG_ASSET[col]].reindex(idx, method="ffill")
                above_slow = r[cfg.trend_ma_col]
                above_fast = r[cfg.prime_ma_col]
                atrp = r["atr_pctile"]

                s = pd.Series(cfg.neutral_mult, index=idx, dtype=float)
                valid_slow = above_slow.notna()
                s.loc[valid_slow & (~above_slow.fillna(True).astype(bool))] = cfg.hostile_mult

                is_prime = (
                    valid_slow
                    & above_slow.fillna(False).astype(bool)
                    & above_fast.fillna(False).astype(bool)
                    & (atrp >= cfg.prime_atr_low)
                    & (atrp <= cfg.prime_atr_high)
                )
                s.loc[is_prime] = cfg.prime_mult
                m[col] = s

            elif col in self.TREND_SHORT_ASSET:
                # Exact symmetric bear-market mirror: 0x in bull, 1x in bear, 1.25x in prime bear
                r = regimes[self.TREND_SHORT_ASSET[col]].reindex(idx, method="ffill")
                above_slow = r[cfg.trend_ma_col]
                above_fast = r[cfg.prime_ma_col]
                atrp = r["atr_pctile"]

                s = pd.Series(cfg.hostile_mult, index=idx, dtype=float)
                valid_slow = above_slow.notna()
                is_bear = valid_slow & (~above_slow.fillna(True).astype(bool))
                s.loc[is_bear] = cfg.neutral_mult

                is_prime_bear = (
                    is_bear
                    & above_fast.notna()
                    & (~above_fast.fillna(True).astype(bool))
                    & (atrp >= cfg.prime_atr_low)
                    & (atrp <= cfg.prime_atr_high)
                )
                s.loc[is_prime_bear] = cfg.prime_mult
                m[col] = s

            elif col in self.VOL_FX_ASSET:
                r = regimes[self.VOL_FX_ASSET[col]].reindex(idx, method="ffill")
                atrp = r["atr_pctile"]
                s = pd.Series(cfg.neutral_mult, index=idx, dtype=float)
                s.loc[atrp.notna() & (atrp < cfg.fx_dead_atr_pctile)] = cfg.hostile_mult
                s.loc[atrp.notna() & (atrp >= cfg.fx_active_atr_low) & (atrp <= cfg.fx_active_atr_high)] = cfg.prime_mult
                m[col] = s

            # --- Optional v2 logical per-strategy regime layers ---
            if cfg.use_nq_vol_regime and col in ("S003_Apollo_NQ", "D90_5_NQ_Dip"):
                r = regimes["US100"].reindex(idx, method="ffill")
                atrp = r["atr_pctile"]
                above_slow = r[cfg.trend_ma_col]
                vm = pd.Series(1.0, index=idx, dtype=float)
                vm.loc[atrp.notna() & (atrp >= cfg.nq_vol_high_pctile)] = cfg.nq_vol_high_mult
                calm_bull = (
                    atrp.notna()
                    & (atrp < cfg.nq_vol_calm_pctile)
                    & (above_slow.isna() | above_slow.fillna(False).astype(bool))
                )
                vm.loc[calm_bull] = cfg.nq_vol_calm_mult
                m[col] = m[col] * vm

            if cfg.gold_prime_mult != 1.0 and col == "D90_1_Gold_BO_H14":
                r = regimes["XAUUSD"].reindex(idx, method="ffill")
                above_slow = r[cfg.trend_ma_col]
                above_fast = r[cfg.prime_ma_col]
                gp = above_slow.notna() & above_slow.fillna(False).astype(bool) & above_fast.notna() & above_fast.fillna(False).astype(bool)
                m.loc[gp, col] = m.loc[gp, col] * cfg.gold_prime_mult

            if cfg.use_fx_bo_er_regime and col in ("D90_2_Yen_BO", "D90_3_Lon_BO_r30"):
                r = regimes["USDJPY"].reindex(idx, method="ffill")
                er = r["er20"]
                fm = pd.Series(1.0, index=idx, dtype=float)
                fm.loc[er.notna() & (er >= cfg.fx_bo_er_thr)] = cfg.fx_bo_trend_mult
                fm.loc[er.notna() & (er < cfg.fx_bo_er_thr)] = cfg.fx_bo_chop_mult
                m[col] = m[col] * fm

            if cfg.use_s005_er_regime and col == "S005_ORB30_24h":
                r = regimes["US100"].reindex(idx, method="ffill")
                er = r["er20"]
                sm = pd.Series(1.0, index=idx, dtype=float)
                sm.loc[er.notna() & (er >= cfg.s005_er_thr)] = cfg.s005_trend_mult
                sm.loc[er.notna() & (er < cfg.s005_er_thr)] = cfg.s005_chop_mult
                m[col] = m[col] * sm

            if cfg.use_brent_er_regime and col == "H0_RISK_S_BR_2d":
                r = regimes["US100"].reindex(idx, method="ffill")
                er = r["er20"]
                bm = pd.Series(1.0, index=idx, dtype=float)
                bm.loc[er.notna() & (er >= cfg.brent_er_thr)] = cfg.brent_trend_mult
                bm.loc[er.notna() & (er < cfg.brent_er_thr)] = cfg.brent_chop_mult
                m[col] = m[col] * bm

            bb_asset_map = {
                "D90_2_Yen_BO": "USDJPY",
                "BB_H2_US100": "US100",
                "BB_H4_US100": "US100",
                "BB_US30_120m": "US30",
            }
            if cfg.use_bb_coiled_er_regime and col in bb_asset_map and bb_asset_map[col] in regimes:
                r = regimes[bb_asset_map[col]].reindex(idx, method="ffill")
                er = r["er20"]
                cm_s = pd.Series(1.0, index=idx, dtype=float)
                cm_s.loc[er.notna() & (er < cfg.bb_coiled_er_thr)] = cfg.bb_coiled_mult
                if cfg.bb_overext_mult != 1.0 and col in ("BB_H2_US100", "BB_H4_US100"):
                    cm_s.loc[er.notna() & (er >= cfg.bb_overext_er_thr)] = cfg.bb_overext_mult
                m[col] = m[col] * cm_s

            if cfg.use_gold_panic_vol_guard and col == "D90_1_Gold_BO_H14" and "XAUUSD" in regimes:
                r = regimes["XAUUSD"].reindex(idx, method="ffill")
                atrp = r["atr_pctile"]
                gm_v = pd.Series(1.0, index=idx, dtype=float)
                gm_v.loc[atrp.notna() & (atrp >= cfg.gold_vol_high_pctile)] = cfg.gold_vol_high_mult
                m[col] = m[col] * gm_v

        return m

    def apply_trades(
        self,
        trades_by_sleeve: dict[str, tuple[list, float]],
        idx: pd.DatetimeIndex,
        regimes: dict[str, pd.DataFrame],
        t_start_utc: pd.Timestamp,
        t_end_utc: pd.Timestamp,
    ) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
        """Strict zero-lookahead trade-level application of RegimeRiskEngine.

        Every trade's market-regime multiplier is FROZEN on its ENTRY day (t_in),
        using only information available at t_in - 1 close. PnL is then booked on
        its exit day (t_out), and causal portfolio DD/corr overlays are applied.

        Returns (portfolio_daily_series, gated_sleeve_df, regime_mult_df).
        """
        cfg = self.cfg
        cols = list(trades_by_sleeve.keys())
        reg_m = self._compute_regime_mults(cols, idx, regimes)

        entry_gated = pd.DataFrame(0.0, index=idx, columns=cols, dtype=float)
        for col in cols:
            trades, scale = trades_by_sleeve[col]
            gm = reg_m[col]
            for t in trades:
                xt = pd.Timestamp(t.exit_time)
                if not (t_start_utc <= xt <= t_end_utc):
                    continue
                et = pd.Timestamp(t.entry_time)
                d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
                d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
                mult_in = float(gm.loc[d_in]) if d_in in gm.index else cfg.neutral_mult
                if cfg.use_lon_active_hrs and col == "D90_3_Lon_BO_r30":
                    et_utc = et.tz_convert("UTC") if et.tz is not None else et
                    if et_utc.hour in (10, 11) or et_utc.hour >= 14:
                        mult_in = 0.0
                if d_out in entry_gated.index:
                    entry_gated.loc[d_out, col] += float(t.net_pnl_usd) * scale * mult_in

        if cfg.dd_freeze_at_entry and cfg.use_dd_throttle and not cfg.use_corr_guard:
            events = []  # (entry_ts, exit_ts, col, base_pnl)
            for col in cols:
                trades, scale = trades_by_sleeve[col]
                gm = reg_m[col]
                for t in trades:
                    xt = pd.Timestamp(t.exit_time)
                    if not (t_start_utc <= xt <= t_end_utc):
                        continue
                    et = pd.Timestamp(t.entry_time)
                    d_in = et.tz_convert(None).normalize() if et.tz is not None else et.normalize()
                    mult_in = float(gm.loc[d_in]) if d_in in gm.index else cfg.neutral_mult
                    if cfg.use_lon_active_hrs and col == "D90_3_Lon_BO_r30":
                        et_utc = et.tz_convert("UTC") if et.tz is not None else et
                        if et_utc.hour in (10, 11) or et_utc.hour >= 14:
                            mult_in = 0.0
                    if mult_in <= 0.0:
                        continue
                    events.append((et, xt, col, float(t.net_pnl_usd) * scale * mult_in))

            entries = sorted(range(len(events)), key=lambda i: events[i][0])
            exits = sorted(range(len(events)), key=lambda i: events[i][1])
            size_m = np.ones(len(events), dtype=float)
            eq = 0.0
            peak = 0.0
            tier_idx = -1
            tiers = sorted(cfg.dd_tiers, key=lambda x: x[0])
            ex_ptr = 0
            for ei in entries:
                et = events[ei][0]
                while ex_ptr < len(exits) and events[exits[ex_ptr]][1] <= et:
                    xi = exits[ex_ptr]
                    eq += events[xi][3] * size_m[xi]
                    if eq > peak:
                        peak = eq
                    ex_ptr += 1
                dd_pct = max(peak - eq, 0.0) / cfg.base_capital * 100.0
                new_idx = tier_idx
                for k, (thr, _) in enumerate(tiers):
                    if dd_pct >= thr:
                        new_idx = max(new_idx, k)
                while new_idx >= 0 and dd_pct < tiers[new_idx][0] - cfg.dd_hysteresis_pct:
                    new_idx -= 1
                tier_idx = new_idx
                size_m[ei] = 1.0 if tier_idx < 0 else tiers[tier_idx][1]

            final_df = pd.DataFrame(0.0, index=idx, columns=cols, dtype=float)
            for i, (_, xt, col, pnl) in enumerate(events):
                d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
                if d_out in final_df.index:
                    final_df.loc[d_out, col] += pnl * size_m[i]
            scaled = final_df.sum(axis=1)
            return scaled, final_df, reg_m

        overlay_cfg = RiskEngineConfig(
            min_mult=0.0,
            max_mult=cfg.max_mult,
            use_port_dd_throttle=cfg.use_dd_throttle,
            base_capital=cfg.base_capital,
            dd_tiers=cfg.dd_tiers,
            dd_hysteresis_pct=cfg.dd_hysteresis_pct,
            use_corr_throttle=cfg.use_corr_guard,
            corr_lookback=cfg.corr_lookback,
            corr_high_thr=cfg.corr_high_thr,
            corr_low_thr=cfg.corr_low_thr,
            corr_throttled_mult=cfg.corr_throttled_mult,
        )
        overlay_mult = RiskEngine(overlay_cfg).compute_multipliers(entry_gated)
        final_df = entry_gated * overlay_mult
        scaled = final_df.sum(axis=1)
        return scaled, final_df, reg_m

    def apply(
        self,
        raw_df: pd.DataFrame,
        regimes: dict[str, pd.DataFrame],
    ) -> tuple[pd.Series, pd.DataFrame]:
        """WARNING: Daily exit-booked approximation. Use apply_trades() for multi-day sleeves!

        For multi-day trades, multiplying exit-day PnL by the exit-day regime leaks future
        regime changes back onto already-open trades. Use `apply_trades()` for exact
        zero-lookahead entry-day gating.
        """
        cfg = self.cfg
        cols = list(raw_df.columns)
        idx = raw_df.index

        regime_mult = self._compute_regime_mults(cols, idx, regimes)

        overlay_cfg = RiskEngineConfig(
            min_mult=0.0,
            max_mult=cfg.max_mult,
            use_port_dd_throttle=cfg.use_dd_throttle,
            base_capital=cfg.base_capital,
            dd_tiers=cfg.dd_tiers,
            dd_hysteresis_pct=cfg.dd_hysteresis_pct,
            use_corr_throttle=cfg.use_corr_guard,
            corr_lookback=cfg.corr_lookback,
            corr_high_thr=cfg.corr_high_thr,
            corr_low_thr=cfg.corr_low_thr,
            corr_throttled_mult=cfg.corr_throttled_mult,
        )
        overlay_eng = RiskEngine(overlay_cfg)
        gated_df = raw_df * regime_mult
        overlay_mult = overlay_eng.compute_multipliers(gated_df)
        final_mult = (regime_mult * overlay_mult).clip(lower=0.0, upper=cfg.max_mult)
        scaled = (raw_df * final_mult).sum(axis=1)
        return scaled, final_mult

