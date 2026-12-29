from pathlib import Path
import numpy as np
import pandas as pd

from engine.auditor.audit import audit_script
from engine.validation.statistical_rigor import (
    top_n_removal_check,
    random_entry_coin_flip,
    deflated_sharpe_ratio,
    prop_firm_challenge_sim,
)
from engine.core_engine.position_manager import TradeRecord


def test_auditor_catches_lookahead_and_bad_costs(tmp_path: Path):
    bad = tmp_path / "bad_strat.py"
    bad.write_text(
        "def sig(df):\n"
        "    return df['close'].shift(-1) > df['close']\n"
        "x = '2024-05-01'\n"
        "eng = ExecutionEngine(cost_multiplier=-1.0)\n"
    )
    rep = audit_script(bad, brief_exists=False)
    codes = {i.code for i in rep.issues}
    assert not rep.passed
    assert "B_LOOKAHEAD_SHIFT" in codes
    assert "I_VAULT_DATE" in codes
    assert "U_NEGATIVE_COST" in codes
    assert "F_NO_PM_MODULE" in codes


def test_auditor_truncation_invariance():
    idx = pd.date_range("2019-01-01", periods=200, freq="1h", tz="UTC")
    df = pd.DataFrame({"close": np.linspace(100, 120, 200)}, index=idx)

    # Causal signal passes
    def causal(d):
        return d["close"] > d["close"].rolling(10).mean()

    # Non-causal signal fails
    def leaky(d):
        return d["close"] > d["close"].mean()

    tmp = Path("/tmp/dummy_ok.py")
    tmp.write_text("from engine.core_engine.execution_costs import ExecutionEngine\nfrom engine.core_engine.position_manager import PositionManager\nfrom engine.data_feeder.data_loader import load_bars\n")
    assert audit_script(tmp, df_sample=df, signal_fn=causal).passed
    assert not audit_script(tmp, df_sample=df, signal_fn=leaky).passed


def test_statistical_rigor_helpers():
    # Top-3 flips negative
    rs = [15.0, 12.0, 8.0] + [-1.0] * 30
    trades = [
        TradeRecord("X", "2019-01-01", 1, "2019-01-01", "2019-01-01", 1, 1, 1, 1, 0.5, 2, 1, 0.01, 100, 0, 0, 0, 0, 0, r * 100, r, 0, 0, "tp", 100000)
        for r in rs
    ]
    t3 = top_n_removal_check(trades, 3)
    assert t3["flipped_negative"] is True

    # DSR penalizes more trials
    rets = np.random.default_rng(42).normal(0.08, 1.0, size=200)
    d1 = deflated_sharpe_ratio(rets, n_trials=1)
    d100 = deflated_sharpe_ratio(rets, n_trials=100)
    assert d100["dsr_prob"] < d1["dsr_prob"]

    # Random coin flip
    r_days = np.random.default_rng(1).normal(0.0, 1.0, size=300)
    mask = np.zeros(300, dtype=bool)
    mask[:30] = True
    r_days[:30] += 1.5
    cf = random_entry_coin_flip(r_days, mask, n_trials=200, seed=1)
    assert cf["same_year_p"] < 0.05

    # Prop firm sim trailing >= fixed blown rate
    pf_fix = prop_firm_challenge_sim(np.array([1, 1, 1, -2, -2, 1, 1, 1, 1, 1] * 10), risk_pct_per_r=2.0, target_pct=10.0, max_loss_pct=6.0, trailing=False)
    pf_trl = prop_firm_challenge_sim(np.array([1, 1, 1, -2, -2, 1, 1, 1, 1, 1] * 10), risk_pct_per_r=2.0, target_pct=10.0, max_loss_pct=6.0, trailing=True)
    assert pf_trl["blown_pct"] >= pf_fix["blown_pct"]
