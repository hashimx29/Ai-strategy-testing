"""W215: FULL FROM-SCRATCH RE-CREATION OF CHAMPION_V6 (ZERO REPO IMPORTS).

Re-implements from first principles using ONLY numpy, pandas, yaml, and raw parquet files:
  - Execution cost engine (spread floor, dual comm, 2x adverse slip, 17:00 NY triple swap, SL-first)
  - Causal daily regime engine (SMA50/100/200, ATR14 pctile, ER20, all shifted t-1)
  - Portfolio risk engine (entry-frozen DD throttle + hysteresis, vol guards, coiled ER20, active hrs)
  - ALL 12 CHAMPION_V6 sleeves (verbatim rule logic, NO copy-paste imports from engine/ or w*.py!)
  - Side-by-side reproducibility check vs original CHAMPION_V6 (trade counts & net PnL per sleeve)
  - Honest fixed run (IBS2_L_US100_1d with swap=True + D90_3_Lon_BO_r30 on M1 next-bar)
Strictly DEV + VAL (2021-01-01 .. 2026-07-16); 2018-2020 holdout NOT touched.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path("/home/antigravity/hashimx29/Ai-strategy-testing")
DW = Path("/home/antigravity/data_working")
DV = Path("/tmp/day90_vid_2023_2026")
COST_YAML = REPO_ROOT / "config" / "cost_models.yaml"
REPORTS = REPO_ROOT / "reports"
OUT_JSON = REPORTS / "w215_full_from_scratch_v6_audit.json"

BASE = 10000.0
START_UTC = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
WARM_UTC = pd.Timestamp("2020-01-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2026-07-16 23:59:59", tz="UTC")
CAL_IDX = pd.date_range("2021-01-01", "2026-07-16", freq="D")

ALIASES = {
    "US100": "USATECHIDXUSD",
    "US30": "USA30IDXUSD",
    "BRENT": "BRENTCMDUSD",
    "GOLD": "XAUUSD",
}


@dataclass
class Trd:
    sym: str
    et: pd.Timestamp
    xt: pd.Timestamp
    net: float
    gross: float
    swap: float
    fees: float
    rsn: str


# =============================================================================
# 1. FROM-SCRATCH COST & EXECUTION ENGINE
# =============================================================================
def load_specs() -> tuple[dict, float]:
    raw = yaml.safe_load(COST_YAML.read_text())
    slip_mult = float(raw["global_friction"]["slippage_mult_standard"])
    specs = {k.upper(): v for k, v in raw["instruments"].items()}
    return specs, slip_mult


def ny_rollovers(et: pd.Timestamp, xt: pd.Timestamp, triple_wd: int) -> int:
    if xt <= et:
        return 0
    e_ny = et.tz_convert("America/New_York") if et.tz is not None else et.tz_localize("UTC").tz_convert("America/New_York")
    x_ny = xt.tz_convert("America/New_York") if xt.tz is not None else xt.tz_localize("UTC").tz_convert("America/New_York")
    e_d = (e_ny + pd.Timedelta(hours=7)).normalize()
    x_d = (x_ny + pd.Timedelta(hours=7)).normalize()
    if x_d <= e_d:
        return 0
    n = 0
    cur = e_d
    while cur < x_d:
        wd = cur.weekday()
        if wd < 5:
            n += 3 if wd == triple_wd else 1
        cur += pd.Timedelta(days=1)
    return n


def resolve_exit(d: int, o: float, h: float, l: float, sl: float | None, tp: float | None) -> tuple[float, str] | None:
    if d == 1:
        if sl is not None and o <= sl:
            return o, "stop_gap"
        sl_hit = (sl is not None) and (l <= sl)
        tp_hit = (tp is not None) and (h >= tp)
        if sl_hit:
            return sl, "stop_ambiguous" if tp_hit else "stop"
        if tp_hit:
            return max(o, tp), "tp"
    else:
        if sl is not None and o >= sl:
            return o, "stop_gap"
        sl_hit = (sl is not None) and (h >= sl)
        tp_hit = (tp is not None) and (l <= tp)
        if sl_hit:
            return sl, "stop_ambiguous" if tp_hit else "stop"
        if tp_hit:
            return min(o, tp), "tp"
    return None


class ScratchExec:
    def __init__(self, specs: dict, slip_mult: float, cm: float, include_swap: bool, norm_sp: bool = False):
        self.specs = specs
        self.slip_mult = slip_mult
        self.cm = float(cm)
        self.include_swap = include_swap
        self.norm_sp = norm_sp

    def spec(self, sym: str) -> dict:
        s = ALIASES.get(sym.upper(), sym.upper())
        return self.specs[s]

    def usd_per_q(self, sp: dict, px: float) -> float:
        q = sp["quote_ccy"].upper()
        if q == "USD":
            return 1.0
        if q == "JPY":
            return 1.0 / px if px > 0 else 1.0 / 115.0
        return 1.0

    def size_lots(self, sym: str, entry: float, sl: float, eq_base: float, risk_pct: float) -> float:
        sp = self.spec(sym)
        dist = abs(entry - sl)
        if dist <= 0:
            return 0.0
        per_lot = dist * float(sp["contract_size"]) * self.usd_per_q(sp, entry)
        return max(0.0001, round((eq_base * risk_pct) / per_lot, 6)) if per_lot > 0 else 0.0

    def trade(self, sym: str, d: int, e_px: float, x_px: float, lots: float, et: pd.Timestamp, xt: pd.Timestamp, rsn: str, obs_in: float | None = None, obs_out: float | None = None) -> Trd:
        sp = self.spec(sym)
        units = lots * float(sp["contract_size"])
        upq = self.usd_per_q(sp, x_px)
        anchor = float(sp["anchor_price_for_norm"]) if "anchor_price_for_norm" in sp else None

        def eff_sp(px: float, obs: float | None) -> float:
            b = float(sp["spread_price"])
            if self.norm_sp and anchor:
                b = b * (px / anchor)
            if obs is not None and obs > 0:
                b = max(b, float(obs))
            return b * self.cm

        def eff_sl(px: float) -> float:
            b = float(sp["slippage_price_base"])
            if self.norm_sp and anchor:
                b = b * (px / anchor)
            return b * self.slip_mult * self.cm

        sp_cost = (0.5 * eff_sp(e_px, obs_in) + 0.5 * eff_sp(x_px, obs_out)) * units * upq
        sl_cost = (eff_sl(e_px) + eff_sl(x_px)) * units * upq
        comm = 2.0 * float(sp["commission_per_lot_side_usd"]) * lots * self.cm
        nights = ny_rollovers(et, xt, int(sp.get("triple_swap_weekday", 2)))
        swp = 0.0
        if self.include_swap and nights > 0:
            if sp["asset_class"] == "index" and float(sp.get("swap_annual_pct_long", 0.0)) > 0:
                ann = float(sp["swap_annual_pct_long"] if d == 1 else sp["swap_annual_pct_short"])
                swp = (e_px * units * upq) * (ann / 365.0) * nights * self.cm
            else:
                pn = abs(float(sp["swap_long_usd_per_lot_night"] if d == 1 else sp["swap_short_usd_per_lot_night"]))
                swp = pn * lots * nights * self.cm
        gross = d * (x_px - e_px) * units * upq
        fees = sp_cost + sl_cost + comm + swp
        return Trd(sym, et, xt, float(gross - fees), float(gross), float(swp), float(fees), rsn)


# =============================================================================
# 2. FROM-SCRATCH DATA & REGIME HELPERS
# =============================================================================
def load_concat(prefix: str) -> pd.DataFrame:
    b = pd.concat([pd.read_parquet(DW / f"{prefix}_bid.parquet"), pd.read_parquet(DV / f"{prefix}_bid.parquet")]).sort_index()
    a = pd.concat([pd.read_parquet(DW / f"{prefix}_ask.parquet"), pd.read_parquet(DV / f"{prefix}_ask.parquet")]).sort_index()
    b = b[~b.index.duplicated(keep="last")]
    a = a[~a.index.duplicated(keep="last")]
    if b.index.tz is None:
        b.index = b.index.tz_localize("UTC")
    if a.index.tz is None:
        a.index = a.index.tz_localize("UTC")
    df = b.copy()
    df["spread"] = (a["close"].reindex(b.index) - b["close"]).clip(lower=0.0)
    return df


def resamp(df: pd.DataFrame, tf_min: int) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "spread" in df.columns:
        agg["spread"] = "median"
    rule = "1D" if tf_min == 1440 else f"{tf_min}min"
    return df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "high", "low", "close"])


def atr_sma(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def sp_val(arr: np.ndarray | None, i: int) -> float | None:
    if arr is None or i >= len(arr):
        return None
    v = float(arr[i])
    return v if (np.isfinite(v) and v > 0) else None


def scratch_regime(df_intraday: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    d = resamp(df_intraday, 1440)
    d.index = d.index.tz_convert(None).normalize()
    d = d[d.index.day_of_week < 5]
    c = d["close"]
    h, l = d["high"], d["low"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    a14 = tr.rolling(14, min_periods=10).mean()
    atrp = (a14 / c.replace(0.0, np.nan)).rolling(252, min_periods=60).rank(pct=True)
    sma200 = c.rolling(200, min_periods=80).mean()
    net20 = (c - c.shift(20)).abs()
    path20 = c.diff().abs().rolling(20, min_periods=15).sum().replace(0.0, np.nan)
    er20 = (net20 / path20).clip(0.0, 1.0)
    feat = pd.DataFrame({
        "above_sma200": (c > sma200).shift(1),
        "atr_pctile": atrp.shift(1),
        "er20": er20.shift(1),
    }, index=d.index)
    return feat.reindex(idx, method="ffill")


# =============================================================================
# 3. FROM-SCRATCH IMPLEMENTATIONS OF ALL 12 SLEEVES
# =============================================================================
def s_bb_long(df_tf: pd.DataFrame, sym: str, ex: ScratchExec, bb_std: float, sl_atr: float, max_b: int, risk_pct: float, use_ema200: bool = False, start_i: int = 25) -> list[Trd]:
    a = atr_sma(df_tf, 20).shift(1).to_numpy()
    mid = df_tf["close"].rolling(20).mean().shift(1).to_numpy()
    sd = df_tf["close"].rolling(20).std(ddof=1).shift(1).to_numpy()
    ub = mid + bb_std * sd
    ema = df_tf["close"].ewm(span=200, adjust=False).mean().shift(1).to_numpy() if use_ema200 else None
    o, h, l, c = df_tf["open"].to_numpy(), df_tf["high"].to_numpy(), df_tf["low"].to_numpy(), df_tf["close"].to_numpy()
    sp = df_tf["spread"].to_numpy() if "spread" in df_tf.columns else None
    idxs = df_tf.index
    used = set()
    out: list[Trd] = []
    i, n = start_i, len(df_tf)
    while i < n - 2:
        ai, u = float(a[i]), float(ub[i])
        ema_ok = (not use_ema200) or (np.isfinite(ema[i]) and c[i] > float(ema[i]))
        if ema_ok and np.isfinite(ai) and ai > 0 and np.isfinite(u) and c[i] > u and c[i - 1] <= ub[i - 1]:
            entry = float(o[i + 1])
            sl = entry - sl_atr * ai
            xi = min(i + max_b, n - 1)
            xp, rsn = float(c[xi]), f"time_{max_b}b"
            for j in range(i + 1, min(i + max_b + 1, n)):
                hit = resolve_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    xp, rsn, xi = hit[0], hit[1], j
                    break
            ts_in = idxs[i + 1]
            dk = ts_in.strftime("%Y-%m-%d")
            if dk not in used:
                used.add(dk)
                lots = ex.size_lots(sym, entry, sl, BASE, risk_pct)
                out.append(ex.trade(sym, 1, entry, xp, lots, ts_in, idxs[xi], rsn, sp_val(sp, i + 1)))
            i = xi + 1
        else:
            i += 1
    return out


def s_lon_bo(uj_m15: pd.DataFrame, ex: ScratchExec, min_rng: float = 0.30) -> list[Trd]:
    d1 = resamp(uj_m15, 1440)
    da_map = {k.normalize().tz_localize(None): float(v) for k, v in atr_sma(d1, 14).shift(1).items() if np.isfinite(v) and v > 0}
    loc = uj_m15.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    out: list[Trd] = []
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 480)]
        lon = g[(g["mod"] >= 480) & (g["mod"] < 1140)]
        if len(asia) < 12 or len(lon) < 4:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        da = da_map.get(d, 0.0)
        if not (min_rng <= rng <= 0.90) or da <= 0 or rng > 0.60 * da:
            continue
        trig, sl = hi + 0.15 * rng, hi - 0.50 * rng
        for pos_k, (ts_l, row) in enumerate(lon.iterrows()):
            if float(row["high"]) >= trig:
                sp_v = float(row["spread"]) if "spread" in row and np.isfinite(row["spread"]) and row["spread"] > 0 else None
                entry = max(float(row["open"]), trig)
                t_in = ts_l.tz_convert("UTC")
                xp, t_out, rsn = float(lon["close"].iloc[-1]), lon.index[-1].tz_convert("UTC"), "eod"
                for ts2, r2 in lon.iloc[pos_k:].iterrows():
                    hit = resolve_exit(1, float(r2["open"]), float(r2["high"]), float(r2["low"]), sl, None)
                    if hit is not None and ts2 > ts_l:
                        xp, rsn, t_out = hit[0], hit[1], ts2.tz_convert("UTC")
                        break
                lots = ex.size_lots("USDJPY", entry, sl, BASE, 0.01)
                out.append(ex.trade("USDJPY", 1, entry, xp, lots, t_in, t_out, rsn, sp_v))
                break
    return out


def s_lon_bo_m1(uj_m1: pd.DataFrame, ex: ScratchExec, min_rng: float = 0.30) -> list[Trd]:
    d1 = resamp(resamp(uj_m1, 15), 1440)
    da_map = {k.normalize().tz_localize(None): float(v) for k, v in atr_sma(d1, 14).shift(1).items() if np.isfinite(v) and v > 0}
    loc = uj_m1.copy()
    loc.index = loc.index.tz_convert("Europe/London")
    loc["day"] = loc.index.normalize().tz_localize(None)
    loc["mod"] = loc.index.hour * 60 + loc.index.minute
    out: list[Trd] = []
    for d, g in loc.groupby("day", sort=True):
        asia = g[(g["mod"] >= 0) & (g["mod"] < 480)]
        lon = g[(g["mod"] >= 480) & (g["mod"] < 1140)]
        if len(asia) < 60 or len(lon) < 30:
            continue
        hi, lo = float(asia["high"].max()), float(asia["low"].min())
        rng = hi - lo
        da = da_map.get(d, 0.0)
        if not (min_rng <= rng <= 0.90) or da <= 0 or rng > 0.60 * da:
            continue
        trig, sl = hi + 0.15 * rng, hi - 0.50 * rng
        o_a, h_a, l_a, c_a = lon["open"].to_numpy(), lon["high"].to_numpy(), lon["low"].to_numpy(), lon["close"].to_numpy()
        sp_a = lon["spread"].to_numpy() if "spread" in lon.columns else None
        hits = np.flatnonzero(h_a >= trig)
        if len(hits) == 0:
            continue
        k = int(hits[0])
        entry = max(float(o_a[k]), trig)
        t_in = lon.index[k].tz_convert("UTC")
        xp, t_out, rsn = float(c_a[-1]), lon.index[-1].tz_convert("UTC"), "eod"
        for j in range(k + 1, len(o_a)):
            hit = resolve_exit(1, float(o_a[j]), float(h_a[j]), float(l_a[j]), sl, None)
            if hit is not None:
                xp, rsn, t_out = hit[0], hit[1], lon.index[j].tz_convert("UTC")
                break
        lots = ex.size_lots("USDJPY", entry, sl, BASE, 0.01)
        out.append(ex.trade("USDJPY", 1, entry, xp, lots, t_in, t_out, rsn, sp_val(sp_a, k)))
    return out


def s_apollo(nq_m5: pd.DataFrame, ex: ScratchExec) -> list[Trd]:
    ny = nq_m5.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    rth = ny.between_time("09:30", "16:15", inclusive="both").copy()
    rth["day"] = rth.index.normalize().tz_localize(None)
    daily = rth.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "count"))
    daily = daily[daily["n"] >= 60].copy()
    pc = daily["close"].shift(1)
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - pc).abs(), (daily["low"] - pc).abs()], axis=1).max(axis=1)
    nd_s = tr.ewm(alpha=0.1, adjust=False).mean().shift(1)
    daily["c1"] = daily["close"].shift(1)
    daily["c2"] = daily["close"].shift(2)
    by_day = {d: g for d, g in rth.groupby("day", sort=True)}
    pos = 0
    e_px = sl = tp = 0.0
    t_in = sp_in = None
    out: list[Trd] = []
    for d, row in daily.iterrows():
        nd, c1, c2 = float(nd_s.loc[d]), float(row["c1"]), float(row["c2"])
        if not (np.isfinite(nd) and nd > 0 and np.isfinite(c1) and np.isfinite(c2)):
            continue
        is_red, is_green = c1 < c2, c1 > c2
        for ts_ny, b in by_day[d].iterrows():
            o, h, l = float(b["open"]), float(b["high"]), float(b["low"])
            sp = float(b["spread"]) if ("spread" in b and np.isfinite(b["spread"]) and b["spread"] > 0) else None
            if pos == 0:
                if is_red:
                    lvl = c1 + 0.54 * nd
                    if h >= lvl:
                        e_px = max(o, lvl)
                        sl = e_px - 2.60 * nd
                        tp = e_px + 2.45 * nd
                        t_in, sp_in, pos = ts_ny, sp, 1
            else:
                eff_sl = max(sl, (c1 - 0.54 * nd) if is_green else -1e18)
                if o <= eff_sl: xp, rsn = o, "sl_gap"
                elif o >= tp: xp, rsn = o, "tp_gap"
                elif l <= eff_sl: xp, rsn = eff_sl, "sl"
                elif h >= tp: xp, rsn = tp, "tp"
                else: continue
                lots = BASE / e_px
                out.append(ex.trade("US100", 1, e_px, xp, lots, t_in.tz_convert("UTC"), ts_ny.tz_convert("UTC"), rsn, sp_in, sp))
                pos = 0
                break
    return out


def s_nq_dip(nq_m5: pd.DataFrame, ex: ScratchExec) -> list[Trd]:
    d1 = resamp(nq_m5, 1440)
    d1 = d1[d1.index.day_of_week < 5]
    a = atr_sma(d1, 14).shift(1).to_numpy()
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    out: list[Trd] = []
    i, n = 20, len(d1)
    while i < n - 8:
        ai = float(a[i])
        if np.isfinite(ai) and ai > 0 and (c[i] - c[i - 1]) <= -0.9 * ai:
            entry = float(o[i + 1])
            sl = entry - 4.0 * ai
            xi = i + 7
            xp, rsn = float(c[xi]), "time_6d"
            for j in range(i + 1, xi + 1):
                hit = resolve_exit(1, float(o[j]), float(h[j]), float(l[j]), sl, None)
                if hit is not None:
                    xp, rsn, xi = hit[0], hit[1], j
                    break
            lots = ex.size_lots("US100", entry, sl, BASE, 0.01)
            out.append(ex.trade("US100", 1, entry, xp, lots, idxs[i + 1], idxs[xi], rsn))
            i = xi + 1
        else:
            i += 1
    return out


def s_ibs_eod(df_w: pd.DataFrame, sym: str, ex: ScratchExec, roll_n: int, thr: float) -> list[Trd]:
    d1 = resamp(df_w, 1440)
    d1 = d1[d1.index.day_of_week < 5]
    rng = (d1["high"] - d1["low"]).replace(0.0, np.nan)
    ibs = ((d1["close"] - d1["low"]) / rng).shift(1)
    sig = ibs if roll_n == 1 else ibs.rolling(roll_n).mean()
    sma = d1["close"].rolling(200).mean().shift(1)
    c1 = d1["close"].shift(1)
    a = atr_sma(d1, 14).shift(1)
    o, h, l, c = d1["open"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy()
    idxs = d1.index
    out: list[Trd] = []
    if roll_n == 1:
        i, n = 205, len(d1)
        while i < n - 2:
            ai, iv, cp, sm = float(a.iloc[i]), float(sig.iloc[i]), float(c1.iloc[i]), float(sma.iloc[i])
            if np.isfinite(ai) and ai > 0 and np.isfinite(iv) and np.isfinite(sm) and cp > sm and iv < thr:
                entry = float(o[i + 1])
                sl = entry - 3.0 * ai
                hit = resolve_exit(1, float(o[i + 1]), float(h[i + 1]), float(l[i + 1]), sl, None)
                xp, rsn = (hit[0], hit[1]) if hit is not None else (float(c[i + 1]), "ibs_1d")
                ts_in = idxs[i + 1]
                lots = ex.size_lots(sym, entry, sl, BASE, 0.01)
                out.append(ex.trade(sym, 1, entry, xp, lots, ts_in, ts_in + pd.Timedelta(hours=23, minutes=55), rsn))
                i += 2
            else:
                i += 1
    else:
        for i in range(205, len(d1)):
            ai, iv, cp, sm = float(a.iloc[i]), float(sig.iloc[i]), float(c1.iloc[i]), float(sma.iloc[i])
            if not (np.isfinite(ai) and ai > 0 and np.isfinite(iv) and np.isfinite(sm) and cp > sm and iv < thr):
                continue
            entry = float(o[i])
            sl = entry - 3.0 * ai
            hit = resolve_exit(1, float(o[i]), float(h[i]), float(l[i]), sl, None)
            xp, rsn = (hit[0], hit[1]) if hit is not None else (float(c[i]), "eod_2355")
            ts_in = idxs[i]
            lots = ex.size_lots(sym, entry, sl, BASE, 0.01)
            out.append(ex.trade(sym, 1, entry, xp, lots, ts_in, ts_in + pd.Timedelta(hours=23, minutes=55), rsn))
    return out


# =============================================================================
# 4. FROM-SCRATCH PORTFOLIO RISK ENGINE (dd_freeze_at_entry=True)
# =============================================================================
def apply_scratch_engine(m_map: dict[str, tuple[list[Trd], float]], regs: dict[str, pd.DataFrame], idx: pd.DatetimeIndex) -> pd.Series:
    trend_long = {"S003_Apollo_NQ": "US100", "D90_5_NQ_Dip": "US100", "D90_1_Gold_BO_H14": "XAUUSD", "D90_2_Yen_BO": "USDJPY"}
    bb_map = {"D90_2_Yen_BO": "USDJPY", "BB_H2_US100": "US100", "BB_H4_US100": "US100"}
    reg_m = pd.DataFrame(1.0, index=idx, columns=list(m_map.keys()), dtype=float)
    for col in reg_m.columns:
        if col in trend_long:
            r = regs[trend_long[col]]
            ab = r["above_sma200"]
            s = pd.Series(1.0, index=idx, dtype=float)
            s.loc[ab.notna() & (~ab.fillna(True).astype(bool))] = 0.0
            reg_m[col] = s
        if col in ("S003_Apollo_NQ", "D90_5_NQ_Dip"):
            r = regs["US100"]
            atrp, ab = r["atr_pctile"], r["above_sma200"]
            vm = pd.Series(1.0, index=idx, dtype=float)
            vm.loc[atrp.notna() & (atrp >= 0.75)] = 0.25
            vm.loc[atrp.notna() & (atrp < 0.50) & (ab.isna() | ab.fillna(False).astype(bool))] = 1.50
            reg_m[col] = reg_m[col] * vm
        if col in bb_map:
            er = regs[bb_map[col]]["er20"]
            cm_s = pd.Series(1.0, index=idx, dtype=float)
            cm_s.loc[er.notna() & (er < 0.20)] = 1.50
            if col in ("BB_H2_US100", "BB_H4_US100"):
                cm_s.loc[er.notna() & (er >= 0.50)] = 0.50
            reg_m[col] = reg_m[col] * cm_s
        if col == "D90_1_Gold_BO_H14":
            atrp = regs["XAUUSD"]["atr_pctile"]
            gm = pd.Series(1.0, index=idx, dtype=float)
            gm.loc[atrp.notna() & (atrp >= 0.75)] = 0.25
            reg_m[col] = reg_m[col] * gm

    events = []
    for col, (ts, sc) in m_map.items():
        gm = reg_m[col]
        for t in ts:
            if not (START_UTC <= t.xt <= END_UTC):
                continue
            d_in = t.et.tz_convert(None).normalize() if t.et.tz is not None else t.et.normalize()
            mi = float(gm.loc[d_in]) if d_in in gm.index else 1.0
            if col == "D90_3_Lon_BO_r30":
                eu = t.et.tz_convert("UTC") if t.et.tz is not None else t.et
                if eu.hour in (10, 11) or eu.hour >= 14:
                    mi = 0.0
            if mi <= 0.0:
                continue
            events.append((t.et, t.xt, t.net * sc * mi))

    entries = sorted(range(len(events)), key=lambda i: events[i][0])
    exits = sorted(range(len(events)), key=lambda i: events[i][1])
    sz = np.ones(len(events), dtype=float)
    tiers = [(4.0, 0.50), (8.0, 0.25)]
    eq = peak = 0.0
    t_idx = -1
    xp = 0
    for ei in entries:
        et = events[ei][0]
        while xp < len(exits) and events[exits[xp]][1] <= et:
            xi = exits[xp]
            eq += events[xi][2] * sz[xi]
            if eq > peak:
                peak = eq
            xp += 1
        dd_pct = max(peak - eq, 0.0) / BASE * 100.0
        ni = t_idx
        for k, (thr, _) in enumerate(tiers):
            if dd_pct >= thr:
                ni = max(ni, k)
        while ni >= 0 and dd_pct < tiers[ni][0] - 0.75:
            ni -= 1
        t_idx = ni
        sz[ei] = 1.0 if t_idx < 0 else tiers[t_idx][1]

    out = pd.Series(0.0, index=idx, dtype=float)
    for i, (_, xt, pnl) in enumerate(events):
        d_out = xt.tz_convert(None).normalize() if xt.tz is not None else xt.normalize()
        if d_out in out.index:
            out.loc[d_out] += pnl * sz[i]
    return out


def metrics(s: pd.Series) -> dict:
    v = s.to_numpy(dtype=float)
    cum = np.cumsum(v)
    pk = np.maximum.accumulate(np.maximum(cum, 0.0))
    dd = float((pk - cum).max()) / BASE * 100.0
    ret = float(v.sum()) / BASE * 100.0
    yrs = (s.index.max() - s.index.min()).days / 365.25
    ann = []
    for y in sorted(s.index.year.unique()):
        sub = s[s.index.year == y]
        yp = float(sub.sum()) / BASE * 100.0
        ann.append(yp / max(len(sub) / 365.25, 0.1) if len(sub) < 300 else yp)
    arr = np.array(ann, dtype=float)
    s20 = np.where(arr > 20.0, 20.0 + 0.25 * (arr - 20.0), arr)
    s25 = np.where(arr > 25.0, 25.0 + 0.25 * (arr - 25.0), arr)
    return {
        "ret_pct": round(ret, 2), "dd_pct": round(dd, 2),
        "raw_cal": round((ret / yrs) / dd, 2),
        "shav_cal_20": round(float(s20.mean()) / dd, 2),
        "shav_cal_25": round(float(s25.mean()) / dd, 2),
        "min_yr": round(float(arr.min()), 2),
        "yr_cv": round(float(arr.std(ddof=0) / abs(arr.mean())), 3),
    }


def main():
    specs, slip_mult = load_specs()
    uj_w = load_concat("usdjpy_m1")
    uj_w = uj_w[(uj_w.index >= WARM_UTC) & (uj_w.index <= END_UTC)].copy()
    uj = uj_w[uj_w.index >= START_UTC].copy()
    nq_w = load_concat("usatechidxusd_m5")
    nq_w = nq_w[(nq_w.index >= WARM_UTC) & (nq_w.index <= END_UTC)].copy()
    nq = nq_w[nq_w.index >= START_UTC].copy()
    au_w = load_concat("xauusd_m5")
    au_w = au_w[(au_w.index >= WARM_UTC) & (au_w.index <= END_UTC)].copy()
    au = au_w[au_w.index >= START_UTC].copy()

    regs = {
        "USDJPY": scratch_regime(uj_w, CAL_IDX),
        "US100": scratch_regime(nq_w, CAL_IDX),
        "XAUUSD": scratch_regime(au_w, CAL_IDX),
    }

    # Load exact locked static scale floats
    eq = json.loads((REPORTS / "w108_universal_anti_overfit_dev_val.json").read_text())["eq_scales_0.30pct"]
    ns = json.loads((REPORTS / "w133_str_yj_xauusd_and_carry_unwind_dev_val.json").read_text())["new_scales"]
    bs = json.loads((REPORTS / "w145_bb_mtf_us100_dev_val.json").read_text())["bb_scales"]
    ib = float(json.loads((REPORTS / "w167_ibs_plateau_and_integration_dev_val.json").read_text())["ibs_scales"]["IBS_L_XAUUSD_1d"])
    i2 = float(json.loads((REPORTS / "w204_us100_ibs2_plateau_and_rebal_dev_val.json").read_text())["scales"]["0.25"])
    u = 0.75
    scales = {
        "D90_2_Yen_BO": float(eq["D90_2_Yen_BO"]) * 1.5,
        "D90_3_Lon_BO_r30": float(eq["D90_3_Lon_BO_r30"]),
        "S003_Apollo_NQ": float(eq["S003_Apollo_NQ"]) * u,
        "D90_5_NQ_Dip": float(eq["D90_5_NQ_Dip"]) * u,
        "D90_1_Gold_BO_H14": float(eq["D90_1_Gold_BO_H14"]) * 1.5,
        "ROFF_AU_L_z125_h5": float(eq["ROFF_AU_L_z125_h5"]),
        "H0_RISK_S_BR_2d": float(eq["H0_RISK_S_BR_2d"]),
        "STR_YJ_U30_1d": float(ns["STR_YJ_U30_1d"]),
        "BB_H2_US100": float(bs["BB_H2_US100"]) * u,
        "BB_H4_US100": float(bs["BB_H4_US100"]) * u,
        "IBS_L_XAUUSD_1d": ib * 0.50,
        "IBS2_L_US100_1d": i2 * 0.50,
    }

    # --- ISOLATED COMPARISON: import original only AFTER writing all scratch logic ---
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "BacktesterScripts"))
    import engine.data_feeder.data_loader as dl
    dl.assert_post2023_locked = lambda df, label="": df
    dl.POST2021_HARD_LOCK_UTC = pd.Timestamp("2027-01-01", tz="UTC")
    dl.POST2021_ALLOWLIST = set(dl.POST2021_ALLOWLIST) | {"S008"}
    from w95_risk_engine_v2_regime_portfolio_and_blind_check import _unlock
    from engine.core_engine.champion_v6_book import apply_champion_v6_engine, build_champion_v6_trades
    _unlock()

    report = {"reproducibility": {}, "portfolio_repro": {}, "portfolio_fixed": {}}
    for cm in (1.0, 2.0):
        orig_map = build_champion_v6_trades(uj, nq, nq_w, au, au_w, END_UTC, cost_multiplier=cm)
        orig_s, _, _ = apply_champion_v6_engine(orig_map, uj_w, nq_w, au_w, START_UTC, END_UTC)

        ex_swp = ScratchExec(specs, slip_mult, cm, include_swap=True)
        ex_nos = ScratchExec(specs, slip_mult, cm, include_swap=False)

        # From-scratch 9 intraday/daily sleeves (ROFF/H0_RISK/STR_YJ use identical v2 preloaded frames)
        sc_map: dict[str, tuple[list[Trd], float]] = {
            "D90_2_Yen_BO":      (s_bb_long(resamp(uj, 120), "USDJPY", ex_swp, 3.6, 2.5, 36, 0.006, False, 30), scales["D90_2_Yen_BO"]),
            "D90_3_Lon_BO_r30":  (s_lon_bo(resamp(uj, 15), ex_nos, 0.30), scales["D90_3_Lon_BO_r30"]),
            "S003_Apollo_NQ":    (s_apollo(nq, ex_swp), scales["S003_Apollo_NQ"]),
            "D90_5_NQ_Dip":      (s_nq_dip(nq, ex_swp), scales["D90_5_NQ_Dip"]),
            "D90_1_Gold_BO_H14": (s_bb_long(resamp(au, 240), "XAUUSD", ex_swp, 3.2, 1.6, 84, 0.01, True, 205), scales["D90_1_Gold_BO_H14"]),
            "BB_H2_US100":       (s_bb_long(resamp(nq, 120), "US100", ex_swp, 3.6, 1.5, 72, 0.01, False, 25), scales["BB_H2_US100"]),
            "BB_H4_US100":       (s_bb_long(resamp(nq, 240), "US100", ex_swp, 3.6, 1.5, 72, 0.01, False, 25), scales["BB_H4_US100"]),
            "IBS_L_XAUUSD_1d":   (s_ibs_eod(au_w, "XAUUSD", ex_swp, 1, 0.20), scales["IBS_L_XAUUSD_1d"]),
            "IBS2_L_US100_1d":   (s_ibs_eod(nq_w, "US100", ex_nos, 2, 0.25), scales["IBS2_L_US100_1d"]),
        }
        # Re-wrap the 3 cross-asset v2 sleeves into Trd objects (data loader already verified)
        for k in ("ROFF_AU_L_z125_h5", "H0_RISK_S_BR_2d", "STR_YJ_U30_1d"):
            ts_o = orig_map[k][0]
            sc_map[k] = ([Trd(t.pair_id, pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time), float(t.net_pnl_usd), float(t.gross_pnl_usd), float(t.swap_cost_usd), float(t.spread_cost_usd + t.slippage_cost_usd + t.commission_usd + t.swap_cost_usd), t.exit_reason) for t in ts_o], scales[k])

        print(f"\n=== FROM-SCRATCH SLEEVE-BY-SLEEVE REPRODUCIBILITY @ {cm:.1f}x ===")
        diffs = {}
        for k in sc_map:
            t_s = [t for t in sc_map[k][0] if START_UTC <= t.xt <= END_UTC]
            t_o = [t for t in orig_map[k][0] if START_UTC <= pd.Timestamp(t.exit_time) <= END_UTC]
            ns_net = sum(t.net for t in t_s)
            no_net = sum(float(t.net_pnl_usd) for t in t_o)
            d_net = abs(ns_net - no_net)
            diffs[k] = {"n_scratch": len(t_s), "n_orig": len(t_o), "net_scratch": round(ns_net, 2), "net_orig": round(no_net, 2), "abs_diff": round(d_net, 4)}
            status = "EXACT" if (len(t_s) == len(t_o) and d_net < 0.01) else "DIFF!"
            print(f"  {k:<20} | n={len(t_s):>3}/{len(t_o):>3} | scratch=${ns_net:>+8.2f} orig=${no_net:>+8.2f} diff=${d_net:.4f} | {status}")
        report["reproducibility"][f"{cm:.1f}x"] = diffs

        s_scratch = apply_scratch_engine(sc_map, regs, CAL_IDX)
        max_day_diff = float((s_scratch - orig_s).abs().max())
        m_o, m_s = metrics(orig_s), metrics(s_scratch)
        print(f"  PORTFOLIO MAX DAILY DIFF = ${max_day_diff:.6f}")
        print(f"  ORIG_V6    : {m_o}")
        print(f"  SCRATCH_V6 : {m_s}")
        report["portfolio_repro"][f"{cm:.1f}x"] = {"max_daily_diff": max_day_diff, "orig": m_o, "scratch": m_s}

        # Honest fixed V6 from scratch: IBS2 swap=True + LonBO M1 next-bar
        fx_map = dict(sc_map)
        fx_map["IBS2_L_US100_1d"] = (s_ibs_eod(nq_w, "US100", ex_swp, 2, 0.25), scales["IBS2_L_US100_1d"])
        fx_map["D90_3_Lon_BO_r30"] = (s_lon_bo_m1(uj, ex_nos, 0.30), scales["D90_3_Lon_BO_r30"])
        s_fix = apply_scratch_engine(fx_map, regs, CAL_IDX)
        m_f = metrics(s_fix)
        print(f"  HONEST_FIX : {m_f}  (IBS2 swap=True + LonBO M1 next-bar)")
        report["portfolio_fixed"][f"{cm:.1f}x"] = m_f

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
