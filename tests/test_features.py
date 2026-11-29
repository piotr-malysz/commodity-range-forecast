import numpy as np
import pandas as pd

from rangecast import data, features


def _ohlc(n=400, seed=0, market="X"):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    prev = np.r_[close[0], close[:-1]]
    opn = prev * np.exp(rng.normal(0, 0.003, n))
    high = np.maximum(opn, close) * np.exp(np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(opn, close) * np.exp(-np.abs(rng.normal(0, 0.005, n)))
    return pd.DataFrame({"market": market, "date": pd.bdate_range("2010-01-01", periods=n), "open": opn, "high": high, "low": low, "close": close})


def test_targets_use_next_day_only():
    df = _ohlc()
    feat = features.build(df)
    i = 300
    assert np.isclose(feat.loc[i, "up"] * feat.loc[i, "sigma"], np.log(df.loc[i + 1, "high"] / df.loc[i, "close"]))
    assert np.isclose(feat.loc[i, "down"] * feat.loc[i, "sigma"], np.log(df.loc[i, "close"] / df.loc[i + 1, "low"]))


def test_features_do_not_look_ahead():
    df = _ohlc()
    base = features.build(df)
    shocked = df.copy()
    shocked.loc[301:, ["open", "high", "low", "close"]] *= 3.0
    alt = features.build(shocked)
    cols = features.TABULAR[:-1] + ["sigma"]
    assert np.allclose(base.loc[:300, cols].to_numpy(), alt.loc[:300, cols].to_numpy(), equal_nan=True)


def test_clean_drops_inconsistent_bars():
    df = _ohlc(50)
    df.loc[10, "high"] = df.loc[10, "low"] * 0.9
    df.loc[11, ["open", "high", "low"]] = df.loc[11, "close"]
    cleaned, report = data.clean(df, "2000-01-01")
    assert len(cleaned) == 48
    assert int(report.inconsistent.iloc[0]) == 1 and int(report.zero_range.iloc[0]) == 1


def test_sequences_stay_within_market():
    feat = features.build(pd.concat([_ohlc(100, 1, "A"), _ohlc(100, 2, "B")], ignore_index=True))
    seq = features.sequences(feat, np.array([130]), 40)
    assert np.all(seq[0, :9] == 0.0)
    assert np.all(np.abs(seq[0, -5:]).sum(axis=1) > 0)


def test_roll_jumps_are_flagged():
    df = _ohlc()
    df.loc[200:, ["open", "high", "low", "close"]] *= 1.5
    feat = features.build(df)
    assert bool(feat.loc[199, "roll_or_error"])
    assert not features.usable(feat).loc[199]
