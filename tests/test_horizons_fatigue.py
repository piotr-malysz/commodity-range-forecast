import numpy as np
import pandas as pd

from rangecast import fatigue, horizons
from rangecast.features import TABULAR, TAUS


def _bars(n=400, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    high = close * np.exp(np.abs(rng.normal(0, 0.006, n)))
    low = close * np.exp(-np.abs(rng.normal(0, 0.006, n)))
    df = pd.DataFrame({"market": "A", "date": pd.bdate_range("2000-01-03", periods=n), "open": close, "high": high, "low": low, "close": close, "sigma": 0.01, "roll_or_error": False})
    for c in TABULAR:
        df[c] = 0.0
    return df


def test_horizon_targets_are_the_extremes_of_the_next_sessions():
    df = _bars()
    f = horizons.targets(df, 3)
    row = f.iloc[10]
    t = df.index[df["date"] == row["date"]][0]
    hi = df["high"].iloc[t + 1 : t + 4].max()
    lo = df["low"].iloc[t + 1 : t + 4].min()
    assert np.isclose(row["up"], np.log(hi / df["close"].iloc[t]) / (0.01 * np.sqrt(3)))
    assert np.isclose(row["down"], np.log(df["close"].iloc[t] / lo) / (0.01 * np.sqrt(3)))
    # the last H rows have no complete window
    assert f["date"].max() == df["date"].iloc[-4]


def test_a_flagged_gap_inside_the_window_drops_it():
    df = _bars()
    df.loc[50, "roll_or_error"] = True
    f = horizons.targets(df, 5)
    # day 50 flags the gap into day 51: the windows of days 46 to 50 contain it, those of 45 and 51 do not
    assert not set(df["date"].iloc[46:51]) & set(f["date"])
    assert {df["date"].iloc[45], df["date"].iloc[51]} <= set(f["date"])


def test_diffusion_recovers_the_scale_of_a_brownian_maximum():
    rng = np.random.default_rng(1)
    y = 0.8 * np.abs(rng.normal(size=20000))  # max of a Brownian motion over unit time ~ |N(0, 1)|
    train = pd.DataFrame({"up": y, "down": y})
    model = horizons.Diffusion().fit(train)
    assert abs(model.q["up"][3] / 0.6745 - 0.8) < 0.02


def test_touch_probability_reads_the_quantile_function():
    q = np.array([[0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5]])
    assert np.isclose(horizons.touch_probability(q, 1.0)[0], 0.5)
    assert np.isclose(horizons.touch_probability(q, 1.25)[0], 1 - 0.625)
    assert np.isclose(horizons.touch_probability(q, 9.0)[0], 1 - TAUS[-1])
    assert np.isclose(horizons.touch_probability(q, -1.0)[0], 1 - TAUS[0])


def test_rainflow_on_a_hand_counted_series():
    cycles = sorted(fatigue.rainflow(np.array([0.0, 2.0, 1.0, 3.0, 0.0])))
    assert cycles == [(1.0, 1.0), (3.0, 0.5), (3.0, 0.5)]
    # monotone series: one half cycle
    assert fatigue.rainflow(np.array([0.0, 1.0, 2.0, 5.0])) == [(5.0, 0.5)]


def test_failures_age_and_damage_reset_after_a_failure():
    df = _bars(60)
    df["high"] = df["close"] * 1.001
    df["low"] = df["close"] * 0.999
    df.loc[30, "high"] = df.loc[29, "close"] * np.exp(5 * 0.01)  # a 5 sigma session
    df["up"], df["down"] = 0.0, 0.0
    f = fatigue.failures(df)
    assert f.loc[30, "sessions_since_failure"] == 0
    assert f.loc[35, "sessions_since_failure"] == 5
    assert np.isnan(f.loc[29, "sessions_since_failure"])
    assert f.loc[30, "damage_m2"] == 0.0


def test_first_touch_counts_sessions_and_censors():
    ext = np.array([[0.5, 1.2, 2.0], [0.1, 0.2, 0.3]])
    out = fatigue._first_touch(ext, 1.0, True)
    assert out[0] == 2 and np.isinf(out[1])
