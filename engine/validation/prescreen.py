"""Fast raw-concept prescreen (GUIDE.md / PRESCREEN.md) with 100-run Monte Carlo null."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.core_engine.execution_costs import ExecutionEngine
from engine.core_engine.position_manager import PositionManager, PositionManagerConfig


def run_prescreen(
    strategy_name: str,
    strategy_number: int,
    symbol: str,
    df: pd.DataFrame,
    signal_directions: pd.Series,
    exec_engine: ExecutionEngine,
    hold_bars: int = 5,
    atr_stop_mult: float = 1.5,
    n_random_trials: int = 100,
    z_min_threshold: float = -0.25,
    min_trades: int = 30,
    seed: int = 20261228,
) -> dict:
    """Evaluate a raw entry trigger (no filters) with full costs & 100-run MC baseline."""
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().shift(1)

    sig_pos = np.flatnonzero((signal_directions.to_numpy() != 0) & (~atr.isna().to_numpy()))
    sig_pos = sig_pos[sig_pos + hold_bars + 1 < len(df)]

    def _sim(indices: np.ndarray, dirs: np.ndarray, mode_label: str) -> tuple[float, int, object, list]:
        cfg = PositionManagerConfig(
            strategy_name=strategy_name if mode_label == "real" else f"{strategy_name}_mc",
            strategy_number=strategy_number,
            mode="prescreener",
        )
        pm = PositionManager(cfg, exec_engine)
        pair_id = pm.derive_pair_id(symbol)
        opens = df["open"].to_numpy()
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        closes = df["close"].to_numpy()
        spreads = df["spread"].to_numpy() if "spread" in df.columns else None
        atrs = atr.to_numpy()
        idx = df.index

        for i, d in zip(indices, dirs):
            t_in = idx[i + 1]
            if not pm.request_signal_slot(pair_id, t_in.strftime("%Y-%m-%d")):
                continue
            entry = float(opens[i + 1])
            sl_dist = max(float(atrs[i]) * atr_stop_mult, entry * 0.0005)
            sl = entry - d * sl_dist
            lots, risk_usd, eff_r = pm.calculate_position_size(symbol, entry, sl, 0.01)
            if lots <= 0:
                continue

            exit_i = i + 1 + hold_bars
            raw_exit = float(closes[exit_i])
            reason = "time"
            for k in range(i + 1, i + 1 + hold_bars + 1):
                hit = exec_engine.resolve_bar_exit(int(d), float(opens[k]), float(highs[k]), float(lows[k]), sl, None)
                if hit is not None:
                    raw_exit, reason = hit
                    exit_i = k
                    break

            res = exec_engine.execute_trade(
                symbol=symbol,
                direction=int(d),
                raw_entry=entry,
                raw_exit=raw_exit,
                lots=lots,
                entry_time=t_in,
                exit_time=idx[exit_i],
                exit_reason=reason,
                stop_price=sl,
                observed_entry_spread=float(spreads[i + 1]) if spreads is not None else None,
                observed_exit_spread=float(spreads[exit_i]) if spreads is not None else None,
                risk_usd_override=risk_usd,
            )
            pm.log_trade_from_execution(pair_id, t_in.strftime("%Y-%m-%d"), res, eff_r, risk_usd)
        summary = pm.finalize()
        return summary.average_monthly_return_pct, summary.total_trades, summary, pm.trades

    real_dirs = signal_directions.to_numpy()[sig_pos].astype(int)
    strat_mo, n_trades, real_summary, real_trades = _sim(sig_pos, real_dirs, "real")

    if n_trades < min_trades:
        return {
            "verdict": "REJECT",
            "reason": f"insufficient trade count ({n_trades} < {min_trades})",
            "z_score": 0.0,
            "summary": real_summary,
            "trades": real_trades,
            "rand_mean": 0.0,
            "rand_std": 0.0,
        }

    # Precompute eligible random pool for fast MC
    elig = np.flatnonzero(~atr.isna().to_numpy())
    elig = elig[elig + hold_bars + 1 < len(df)]
    rng = np.random.default_rng(seed)
    mc_vals = []
    sample_n = len(sig_pos)
    for _ in range(n_random_trials):
        r_idx = np.sort(rng.choice(elig, size=min(sample_n, len(elig)), replace=False))
        r_dir = rng.choice(np.array([-1, 1]), size=len(r_idx))
        # Fast estimate using full _sim for complete cost/PM parity
        mo, _, _, _ = _sim(r_idx, r_dir, "mc")
        mc_vals.append(mo)

    rand_mean = float(np.mean(mc_vals))
    rand_std = float(np.std(mc_vals, ddof=1)) if len(mc_vals) > 1 else 0.0
    z = float((strat_mo - rand_mean) / rand_std) if rand_std > 0 else 0.0

    if z >= 0.0:
        verdict = "PASS"
    elif z >= z_min_threshold:
        verdict = "BORDERLINE"
    else:
        verdict = "FAIL"

    return {
        "verdict": verdict,
        "reason": f"z={z:+.3f} vs threshold {z_min_threshold}",
        "z_score": round(z, 4),
        "rand_mean": round(rand_mean, 4),
        "rand_std": round(rand_std, 4),
        "summary": real_summary,
        "trades": real_trades,
    }
