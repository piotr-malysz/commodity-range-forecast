from __future__ import annotations

from importlib import resources

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

OIL = frozenset({"CL", "BZ", "HO", "RB", "QS", "CO"})
GAS = frozenset({"NG"})
EVENTS = ("event_eia", "event_opec", "event_fomc", "event_nfp")
GAS_STORAGE_START = "2002-05-09"


def _csv(name: str) -> pd.DataFrame:
    with resources.files("rangecast.eventdata").joinpath(name).open() as fh:
        return pd.read_csv(fh, parse_dates=["date"])


def fomc(scheduled_only: bool = True) -> pd.DatetimeIndex:
    df = _csv("fomc.csv")
    if scheduled_only:
        df = df[df["scheduled"] == 1]
    return pd.DatetimeIndex(df["date"]).sort_values()


def nfp() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(_csv("nfp.csv")["date"]).sort_values()


def opec() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(_csv("opec.csv")["date"]).sort_values()


def _holidays(start: str, end: str) -> pd.DatetimeIndex:
    return USFederalHolidayCalendar().holidays(start=start, end=end)


def eia_petroleum(start: str = "2000-01-01", end: str = "2027-12-31") -> pd.DatetimeIndex:
    hol = set(_holidays(start, end))
    out = []
    for wed in pd.date_range(start, end, freq="W-WED"):
        week = [wed - pd.Timedelta(days=k) for k in (2, 1, 0)]
        day = wed + pd.Timedelta(days=1) if any(d in hol for d in week) else wed
        if day in hol:
            day += pd.Timedelta(days=1)
        out.append(day)
    return pd.DatetimeIndex(out)


def eia_gas_storage(start: str = GAS_STORAGE_START, end: str = "2027-12-31") -> pd.DatetimeIndex:
    hol = set(_holidays(start, end))
    out = []
    for thu in pd.date_range(start, end, freq="W-THU"):
        out.append(thu - pd.Timedelta(days=1) if thu in hol else thu)
    return pd.DatetimeIndex(out)


def _flags(dates: pd.Series, nxt: pd.Series, events: pd.DatetimeIndex) -> np.ndarray:
    ev = events.values.astype("datetime64[ns]")
    d = dates.values.astype("datetime64[ns]")
    n = nxt.values.astype("datetime64[ns]")
    has_next = ~np.isnat(n)
    n_fill = np.where(has_next, n, d + np.timedelta64(1, "D"))
    lo = np.searchsorted(ev, d, side="right")
    hi = np.searchsorted(ev, n_fill, side="right")
    return (hi > lo).astype(float)


def event_features(market: str, dates: pd.Series, nxt: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=dates.index)
    if market in OIL:
        out["event_eia"] = _flags(dates, nxt, eia_petroleum())
        out["event_opec"] = _flags(dates, nxt, opec())
    elif market in GAS:
        out["event_eia"] = _flags(dates, nxt, eia_gas_storage())
        out["event_opec"] = 0.0
    else:
        out["event_eia"] = 0.0
        out["event_opec"] = 0.0
    out["event_fomc"] = _flags(dates, nxt, fomc())
    out["event_nfp"] = _flags(dates, nxt, nfp())
    return out
