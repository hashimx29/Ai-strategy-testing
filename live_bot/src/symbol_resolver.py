"""4-Stage Multi-Broker Symbol Auto-Discovery & Startup Price Sanity Checker."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .mt5_gateway import MT5GatewayProtocol, SYMBOL_TRADE_MODE_FULL, SymbolSpec


@dataclass(frozen=True)
class ResolvedSymbol:
    canonical: str
    broker_symbol: str
    spec: SymbolSpec
    match_stage: str
    live_bid: float | None = None
    sanity_ok: bool = True
    sanity_note: str = ""


class SymbolResolutionError(RuntimeError):
    """Raised when a required symbol cannot be uniquely and safely resolved."""


class SymbolResolver:
    """Resolves canonical CHAMPION_V6 symbols (USDJPY, US100, XAUUSD, US30, BRENT)
    to the connected broker's exact MT5 symbol name across 150+ naming variants."""

    def __init__(self, aliases_path: Path):
        data = yaml.safe_load(aliases_path.read_text(encoding="utf-8"))
        self.prefixes: list[str] = sorted(data.get("prefixes", []), key=len, reverse=True)
        self.suffixes: list[str] = sorted(data.get("suffixes", []), key=len, reverse=True)
        self.instruments: dict[str, dict[str, Any]] = data.get("instruments", {})

    def _strip_affixes(self, name: str) -> str:
        s = name.strip().lower()
        changed = True
        while changed:
            changed = False
            for p in self.prefixes:
                if s.startswith(p.lower()) and len(s) > len(p) + 2:
                    s = s[len(p):]
                    changed = True
                    break
            for suf in self.suffixes:
                if s.endswith(suf.lower()) and len(s) > len(suf) + 2:
                    s = s[:-len(suf)]
                    changed = True
                    break
        return re.sub(r"[^a-z0-9]", "", s)

    def _is_excluded(self, spec: SymbolSpec, excludes: list[str]) -> bool:
        hay = f"{spec.broker_symbol} {spec.description}".lower()
        for kw in excludes:
            if kw.lower() in hay:
                # Don't exclude US30 because of "30" or US100 because of "100" when it's in its own excludes
                return True
        return False

    def resolve_all(
        self,
        gw: MT5GatewayProtocol,
        overrides: dict[str, str] | None = None,
        verify_price_bounds: bool = True,
    ) -> dict[str, ResolvedSymbol]:
        overrides = overrides or {}
        all_specs = gw.list_symbols()
        tradeable = [s for s in all_specs if s.trade_mode == SYMBOL_TRADE_MODE_FULL]
        if not tradeable:
            tradeable = all_specs  # Fallback for limited demo servers

        # Detect dominant broker suffix from any active EURUSD / USDJPY symbol to break ties
        dominant_suffix = self._detect_dominant_suffix(tradeable)

        resolved: dict[str, ResolvedSymbol] = {}
        for canonical, meta in self.instruments.items():
            ov = (overrides.get(canonical) or "").strip()
            spec, stage = self._resolve_one(canonical, meta, tradeable, all_specs, ov, dominant_suffix)
            gw.ensure_symbol_selected(spec.broker_symbol)
            tick = gw.get_tick(spec.broker_symbol)
            bid = tick.bid if tick else None

            sanity_ok = True
            sanity_note = "OK"
            bounds = meta.get("price_bounds")
            if verify_price_bounds and bounds and bid is not None:
                lo, hi = float(bounds[0]), float(bounds[1])
                if not (lo <= bid <= hi):
                    sanity_ok = False
                    sanity_note = f"Price {bid} outside expected sanity bounds [{lo}, {hi}]"

            resolved[canonical] = ResolvedSymbol(
                canonical=canonical,
                broker_symbol=spec.broker_symbol,
                spec=spec,
                match_stage=stage,
                live_bid=bid,
                sanity_ok=sanity_ok,
                sanity_note=sanity_note,
            )
        return resolved

    def _detect_dominant_suffix(self, specs: list[SymbolSpec]) -> str:
        for s in specs:
            low = s.broker_symbol.lower()
            if low.startswith("eurusd") and len(low) > 6:
                return s.broker_symbol[6:]
        return ""

    def _resolve_one(
        self,
        canonical: str,
        meta: dict[str, Any],
        tradeable: list[SymbolSpec],
        all_specs: list[SymbolSpec],
        override: str,
        dominant_suffix: str,
    ) -> tuple[SymbolSpec, str]:
        # Stage 1: Explicit user override
        if override:
            for s in all_specs:
                if s.broker_symbol.lower() == override.lower():
                    return s, "override"
            raise SymbolResolutionError(f"Configured override '{override}' for {canonical} not found in MT5.")

        aliases = [a.lower() for a in meta.get("aliases", [canonical])]
        alias_norm = {re.sub(r"[^a-z0-9]", "", a) for a in aliases}
        desc_kws = [k.lower() for k in meta.get("description_keywords", [])]
        excludes = meta.get("exclude_keywords", [])

        # Stage 2: Exact case-insensitive match against aliases
        exact_hits = [s for s in tradeable if s.broker_symbol.lower() in aliases]
        if exact_hits:
            return self._pick_best(canonical, exact_hits, dominant_suffix), "exact_alias"

        # Stage 3: Affix-stripped match against normalized aliases (excluding forbidden keywords)
        stripped_hits = [
            s for s in tradeable
            if self._strip_affixes(s.broker_symbol) in alias_norm and not self._is_excluded(s, excludes)
        ]
        if stripped_hits:
            return self._pick_best(canonical, stripped_hits, dominant_suffix), "affix_stripped"

        # Stage 4: Description keyword match (strictly excluding negative keywords)
        desc_hits = [
            s for s in tradeable
            if any(kw in s.description.lower() for kw in desc_kws) and not self._is_excluded(s, excludes)
        ]
        if desc_hits:
            return self._pick_best(canonical, desc_hits, dominant_suffix), "description_match"

        sample = [s.broker_symbol for s in tradeable[:15]]
        raise SymbolResolutionError(
            f"Could not resolve {canonical} on this broker. "
            f"Set symbols.overrides.{canonical} in config.yaml. Sample symbols: {sample}"
        )

    @staticmethod
    def _pick_best(canonical: str, candidates: list[SymbolSpec], dominant_suffix: str) -> SymbolSpec:
        if len(candidates) == 1:
            return candidates[0]
        # Prefer exact canonical name first
        for c in candidates:
            if c.broker_symbol.upper() == canonical.upper():
                return c
        # Prefer matching the broker's dominant suffix (e.g. .r, m, c)
        if dominant_suffix:
            suf_hits = [c for c in candidates if c.broker_symbol.endswith(dominant_suffix)]
            if len(suf_hits) == 1:
                return suf_hits[0]
        # Prefer shortest clean name (e.g. US100 over US100Cash.pro)
        candidates_sorted = sorted(candidates, key=lambda c: (len(c.broker_symbol), c.broker_symbol))
        return candidates_sorted[0]
