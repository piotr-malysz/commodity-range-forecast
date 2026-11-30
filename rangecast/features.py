from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .calendars import EVENTS, event_features

TAUS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
TARGETS = ("up", "down")
BASE = ["har_1", "har_5", "har_22", "regime", "ret", "gap", "up_today", "down_today", "close_location", "calendar_gap"]
TABULAR = BASE + list(EVENTS)
SEQUENCE = ["up_today", "down_today", "ret", "gap"]
# candidate features tested in `rangecast experiments`; not used by the default models
GAPS = ["gap_share", "cc_ratio", "one_sided_22"]
TREND = ["trend_5", "trend_22"]
EXTRA = GAPS + TREND
PARKINSON = 1.0 / (4.0 * np.log(2.0))


def _market(df: pd.DataFrame, com: float, max_gap: float) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    prev = np.r_[np.nan, c[:-1]]
    park = PARKINSON * np.log(h / lo) ** 2
    var = pd.Series(park).ewm(com=com, min_periods=20).mean()
    sigma = np.sqrt(var.to_numpy())
    out = pd.DataFrame({"market": df["market"], "date": df["date"], "open": o, "high": h, "low": lo, "close": c, "sigma": sigma})
    out["har_1"] = 0.5 * np.log(np.maximum(park, 1e-12) / var)
    out["har_5"] = 0.5 * np.log(pd.Series(park).rolling(5).mean() / var)
    out["har_22"] = 0.5 * np.log(pd.Series(park).rolling(22).mean() / var)
    out["regime"] = 0.5 * np.log(var / var.rolling(250, min_periods=120).mean())
    out["ret"] = np.log(c / prev) / sigma
    out["gap"] = np.log(o / prev) / sigma
    out["up_today"] = np.log(h / prev) / sigma
    out["down_today"] = np.log(prev / lo) / sigma
    out["close_location"] = (c - lo) / (h - lo) - 0.5
    # share of the variance that happens between sessions, and how often a whole session stays on one side of the
    # previous close (the market gaps and does not come back)
    gap2 = pd.Series(np.log(o / prev) ** 2)
    ret2 = pd.Series(np.log(c / prev) ** 2)
    out["gap_share"] = 0.5 * np.log((gap2.ewm(com=com, min_periods=20).mean() + 1e-12) / var)
    out["cc_ratio"] = 0.5 * np.log((ret2.ewm(com=com, min_periods=20).mean() + 1e-12) / var)
    one_sided = pd.Series(((h < prev) | (lo > prev)).astype(float)).where(np.isfinite(prev))
    out["one_sided_22"] = one_sided.rolling(22, min_periods=10).mean()
    logc = pd.Series(np.log(c))
    out["trend_5"] = (logc - logc.shift(5)) / (sigma * np.sqrt(5.0))
    out["trend_22"] = (logc - logc.shift(22)) / (sigma * np.sqrt(22.0))
    nxt = df["date"].shift(-1)
    nxt.iloc[-1] = df["date"].iloc[-1] + pd.offsets.CustomBusinessDay(calendar=USFederalHolidayCalendar())
    out["calendar_gap"] = np.log((nxt - df["date"]).dt.days.clip(1, 10).fillna(1.0))
    out["next_date"] = nxt
    ev = event_features(str(df["market"].iloc[0]), df["date"], nxt)
    for col in EVENTS:
        out[col] = ev[col].to_numpy()
    out["next_high"] = df["high"].shift(-1)
    out["next_low"] = df["low"].shift(-1)
    out["next_open"] = df["open"].shift(-1)
    out["up"] = np.log(out["next_high"] / c) / sigma
    out["down"] = np.log(c / out["next_low"]) / sigma
    out["roll_or_error"] = np.abs(np.log(out["next_open"] / c)) / sigma > max_gap
    return out


def build(df: pd.DataFrame, com: float = 20.0, max_gap: float = 10.0) -> pd.DataFrame:
    parts = [_market(g, com, max_gap) for _, g in df.groupby("market", sort=True)]
    out = pd.concat(parts, ignore_index=True)
    for col in TABULAR + EXTRA + ["up", "down"]:
        out[col] = out[col].clip(-15.0, 15.0)
    return out


def usable(feat: pd.DataFrame, need_target: bool = True, drop_gaps: bool = True) -> pd.Series:
    """Rows with finite features (and targets). `roll_or_error` flags days whose next open gaps by more than
    `max_gap` volatility units; it is known only after the next open, so it may filter training data but the
    scores are also reported with those days included (drop_gaps=False)."""
    cols = TABULAR + (list(TARGETS) if need_target else [])
    ok = np.isfinite(feat[cols]).all(axis=1) & np.isfinite(feat["sigma"])
    if need_target and drop_gaps:
        ok &= ~feat["roll_or_error"]
    return ok


def sequences(feat: pd.DataFrame, rows: np.ndarray, length: int) -> np.ndarray:
    out = np.zeros((len(rows), length, len(SEQUENCE)), np.float32)
    values = feat[SEQUENCE].to_numpy(np.float32)
    sigma = feat["sigma"].to_numpy(np.float32)
    market = feat["market"].to_numpy()
    for k, i in enumerate(rows):
        lo = max(0, i - length + 1)
        while lo < i and market[lo] != market[i]:
            lo += 1
        block = values[lo : i + 1] * (sigma[lo : i + 1] / sigma[i])[:, None]
        out[k, length - len(block) :] = np.nan_to_num(np.clip(block, -15, 15))
    return out
