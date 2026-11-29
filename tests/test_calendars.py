import pandas as pd

from rangecast import calendars


def test_eia_petroleum_matches_published_2025_holiday_schedule():
    days = calendars.eia_petroleum("2025-01-01", "2025-11-30")
    moved = sorted(d.date().isoformat() for d in days if d.dayofweek != 2)
    assert moved == ["2025-01-02", "2025-01-23", "2025-02-20", "2025-05-29", "2025-09-04", "2025-10-16", "2025-11-13"]


def test_gas_storage_moves_before_thanksgiving():
    days = calendars.eia_gas_storage("2024-11-01", "2024-11-30")
    assert pd.Timestamp("2024-11-27") in days
    assert pd.Timestamp("2024-11-28") not in days


def test_calendar_files_are_sorted_and_complete():
    f, n, o = calendars.fomc(), calendars.nfp(), calendars.opec()
    assert f.is_monotonic_increasing and n.is_monotonic_increasing and o.is_monotonic_increasing
    years = pd.Series(f.year).value_counts()
    assert years.loc[2005] == 8 and years.loc[2024] == 8
    assert pd.Timestamp("2008-01-22") not in f
    assert pd.Timestamp("2008-01-22") in calendars.fomc(scheduled_only=False)
    assert pd.Timestamp("2013-10-22") in n


def test_weekend_events_map_to_next_session():
    dates = pd.Series(pd.to_datetime(["2020-03-13", "2020-03-16"]))
    nxt = pd.Series(pd.to_datetime(["2020-03-16", "2020-03-17"]))
    flags = calendars._flags(dates, nxt, pd.DatetimeIndex(["2020-03-15"]))
    assert flags.tolist() == [1.0, 0.0]


def test_relevance_by_market():
    dates = pd.Series(pd.to_datetime(["2024-06-11"]))
    nxt = pd.Series(pd.to_datetime(["2024-06-12"]))
    oil = calendars.event_features("CL", dates, nxt)
    gold = calendars.event_features("GC", dates, nxt)
    assert oil.loc[0, "event_eia"] == 1.0 and oil.loc[0, "event_fomc"] == 1.0
    assert gold.loc[0, "event_eia"] == 0.0 and gold.loc[0, "event_fomc"] == 1.0
