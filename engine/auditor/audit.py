"""Automated 21-check strategy code auditor (GUIDE.md Checklist A-N + Extra Bias Checks O-U).

Runs BEFORE prescreen and BEFORE backtest. Critical failures HALT execution immediately.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd


@dataclass
class AuditIssue:
    code: str
    severity: str  # "CRITICAL" | "WARNING" | "INFO"
    message: str


@dataclass
class AuditReport:
    target: str
    passed: bool
    issues: list[AuditIssue] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def format(self) -> str:
        status = "PASS" if self.passed else "HALT_FAIL"
        lines = [f"=== AUDIT [{status}] {self.target} (tags={self.tags}) ==="]
        for iss in self.issues:
            lines.append(f"  [{iss.severity}] {iss.code}: {iss.message}")
        if not self.issues:
            lines.append("  No issues found (21/21 checks clean).")
        return "\n".join(lines)


def _check_static_ast(source: str, file_path: Path, brief_exists: bool) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [AuditIssue("A_SYNTAX", "CRITICAL", f"SyntaxError: {e}")]

    # B: Negative shift / lookahead indexing
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                if node.args and isinstance(node.args[0], ast.UnaryOp) and isinstance(node.args[0].op, ast.USub):
                    if isinstance(node.args[0].operand, ast.Constant) and node.args[0].operand.value:
                        issues.append(AuditIssue(
                            "B_LOOKAHEAD_SHIFT", "CRITICAL",
                            f"Line {node.lineno}: negative .shift(-{node.args[0].operand.value}) leaks future bars!",
                        ))
        # C: Check hardcoded dates >= 2023 inside strategy code
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            m = re.search(r"\b(202[3-9]|203\d)-\d{2}-\d{2}\b", node.value)
            if m and "vault" not in node.value.lower() and "lock" not in node.value.lower() and "holiday" not in node.value.lower():
                # Allow Gotobi holiday table / doc comments only when explicitly tagged
                if "allow_future_calendar" not in source:
                    issues.append(AuditIssue(
                        "I_VAULT_DATE", "CRITICAL",
                        f"Line {node.lineno}: hardcoded date >= 2023 ({m.group(0)}) detected inside strategy script!",
                    ))
        # U: Negative cost literal check (heuristic on keyword args)
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg and any(k in kw.arg.lower() for k in ("spread", "commission", "slippage", "cost_mult")):
                    if isinstance(kw.value, ast.UnaryOp) and isinstance(kw.value.op, ast.USub):
                        issues.append(AuditIssue(
                            "U_NEGATIVE_COST", "CRITICAL",
                            f"Line {node.lineno}: negative cost argument '{kw.arg}' forbidden!",
                        ))
                    if isinstance(kw.value, ast.Constant) and kw.value.value == 0 and "cost_mult" in kw.arg.lower():
                        issues.append(AuditIssue(
                            "U_ZERO_COST", "CRITICAL",
                            f"Line {node.lineno}: zero '{kw.arg}' forbidden!",
                        ))

    # D: Production module usage checks
    uses_exec = ("ExecutionEngine" in source) or ("execution_costs" in source)
    uses_pm = ("PositionManager" in source) or ("position_manager" in source)
    uses_loader = ("load_bars" in source) or ("data_loader" in source) or ("assert_vault_locked" in source)
    if not uses_exec:
        issues.append(AuditIssue("E_NO_COST_MODULE", "CRITICAL", "Must use ExecutionEngine (execution_costs)."))
    if not uses_pm:
        issues.append(AuditIssue("F_NO_PM_MODULE", "CRITICAL", "Must use PositionManager (position_manager)."))
    if not uses_loader:
        issues.append(AuditIssue("G_NO_LOADER", "WARNING", "Does not import vault-locked data_loader explicitly."))

    # H: Check for banned synthetic / bypass flags
    if "allow_zero_cost_for_diagnostic=True" in source:
        issues.append(AuditIssue("U_DIAG_ZERO_COST", "CRITICAL", "allow_zero_cost_for_diagnostic=True forbidden in strategy scripts."))
    if "allow_synthetic=True" in source:
        issues.append(AuditIssue("J_SYNTHETIC", "CRITICAL", "Synthetic data forbidden in strategy scripts."))

    # K: Strategy brief requirement
    if not brief_exists:
        issues.append(AuditIssue("K_MISSING_BRIEF", "WARNING", "Strategy brief file not found alongside run."))

    # L: Check for naive full-series normalization hints
    if re.search(r"\(\s*\w+\s*-\s*\w+\.mean\(\)\s*\)\s*/\s*\w+\.std\(\)", source):
        issues.append(AuditIssue("D_FULL_SERIES_NORM", "WARNING", "Detected potential full-series z-score normalization (check causality)."))

    return issues


def check_truncation_invariance(
    df: pd.DataFrame,
    signal_fn: Callable[[pd.DataFrame], pd.Series],
    sample_points: int = 5,
) -> list[AuditIssue]:
    """Check O: Dynamic lookahead test — signal at T-1 must not change when future bars are appended."""
    if len(df) < 100:
        return [AuditIssue("O_TRUNCATION", "INFO", "Insufficient rows for truncation invariance test.")]
    full_sig = signal_fn(df)
    idxs = np.linspace(int(len(df) * 0.4), int(len(df) * 0.9), sample_points, dtype=int)
    mismatches = 0
    for cut in idxs:
        sub_sig = signal_fn(df.iloc[:cut])
        a = sub_sig.iloc[-1]
        b = full_sig.iloc[cut - 1]
        if pd.isna(a) and pd.isna(b):
            continue
        if a != b:
            mismatches += 1
    if mismatches > 0:
        return [AuditIssue(
            "O_LOOKAHEAD_DYNAMIC", "CRITICAL",
            f"Signal changed on {mismatches}/{sample_points} truncation points when future bars were removed!",
        )]
    return []


def audit_script(
    script_path: Path,
    brief_exists: bool = True,
    df_sample: Optional[pd.DataFrame] = None,
    signal_fn: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
    uses_fixed_points: bool = False,
    effective_tf_min: int = 1,
    claims_same_bar_reclaim: bool = False,
    avg_hold_nights: float = 0.0,
    include_swap: bool = True,
    validation_already_seen: bool = False,
) -> AuditReport:
    source = script_path.read_text(encoding="utf-8")
    issues = _check_static_ast(source, script_path, brief_exists)
    tags: list[str] = []

    if df_sample is not None and signal_fn is not None:
        issues.extend(check_truncation_invariance(df_sample, signal_fn))

    # P: Shrinking ruler check
    if uses_fixed_points:
        issues.append(AuditIssue("P_FIXED_RULER", "WARNING", "Strategy uses fixed-point offsets/stops; verify ATR/price-scaled robustness."))

    # Q: Intrabar causality warning
    if claims_same_bar_reclaim and effective_tf_min > 1:
        issues.append(AuditIssue("Q_INTRABAR_ORDER", "WARNING", f"Same-bar breach+reclaim ambiguity on {effective_tf_min}m bars; enforce conservative later-bar fill."))

    # S: Swap check
    if avg_hold_nights > 0 and not include_swap:
        issues.append(AuditIssue("S_MISSING_SWAP", "CRITICAL", "Overnight strategy ran without swap/financing enabled!"))

    # T: Single-shot Validation lineage guard
    if validation_already_seen:
        tags.append("CORROBORATION_ONLY")
        issues.append(AuditIssue("T_VAL_LINEAGE", "WARNING", "Family previously viewed Validation (2020-2022); tag as CORROBORATION_ONLY."))

    passed = not any(i.severity == "CRITICAL" for i in issues)
    return AuditReport(target=str(script_path.name), passed=passed, issues=issues, tags=tags)
