"""The parts of the foundation-model comparison that need no downloaded network."""
import numpy as np
import pandas as pd

from rangecast import features, foundation
from rangecast.features import TARGETS, TAUS
from tests.test_features import _ohlc


def _feat():
    return features.build(pd.concat([_ohlc(400, 0, "A"), _ohlc(300, 1, "B")], ignore_index=True))


def test_forecast_rows_point_at_the_forecast_day():
    feat = _feat()
    ser = foundation.series(feat)
    stored = feat[feat["date"] >= "2011-01-03"][["market", "date"]]
    rows = foundation.forecast_rows(ser, stored, stride=1)
    assert len(rows) == len(stored)
    for m, d, i in rows[::50]:
        assert ser[m]["date"].iloc[i] == d
    assert foundation.forecast_rows(ser, stored, stride=10) == rows[::10]


def test_target_context_stops_before_the_forecast_row():
    g = foundation.series(_feat())["A"]
    ctx = foundation.target_context(g, "up", 250, 100)
    assert len(ctx) == 100
    assert np.allclose(ctx, g["up"].to_numpy()[150:250], equal_nan=True)
    # the last value is set by the session of row 250 itself, known at its close; row 250's own target is not
    assert np.isclose(ctx[-1] * g["sigma"].iloc[249], np.log(g["high"].iloc[250] / g["close"].iloc[249]))


def test_memory_features_are_zero_when_the_range_is_constant():
    n = 400
    close = np.full(n, 100.0)
    df = pd.DataFrame({"market": "C", "date": pd.bdate_range("2010-01-01", periods=n), "open": close,
                       "high": close * 1.01, "low": close / 1.01, "close": close})
    f = foundation.memory_features(features.build(df))
    assert np.allclose(f[foundation.MEMORY].iloc[300:].to_numpy(), 0.0, atol=1e-9)


def test_score_against_itself_and_a_worse_forecast():
    feat = _feat().dropna(subset=["up", "down", "sigma"]).iloc[300:].reset_index(drop=True)
    stored = feat[["market", "date", "next_date", "sigma", "roll_or_error", *TARGETS]].copy()
    rng = np.random.default_rng(0)
    for name, noise in (("har_quantile", 0.0), ("ensemble", 0.0)):
        for t in TARGETS:
            base = feat[t].quantile(list(TAUS)).to_numpy()
            for k, tau in enumerate(TAUS):
                stored[f"{name}:{t}:{tau}"] = base[k] + noise
    out = {t: np.tile(feat[t].quantile(list(TAUS)).to_numpy() + 0.5, (len(feat), 1)) + rng.normal(0, 0.01, (len(feat), len(TAUS))) for t in TARGETS}
    rows = list(zip(feat["market"], feat["date"], range(len(feat))))
    worse = foundation.to_frame(rows, "worse", out)
    assert (np.diff(worse[[f"worse:up:{tau}" for tau in TAUS]].to_numpy(), axis=1) >= 0).all()
    table = foundation.score(stored, [worse]).set_index(["target", "model"])
    assert np.isclose(table.loc[("up", "ensemble"), "skill_vs_har_pct"], 0.0)
    assert table.loc[("up", "worse"), "skill_vs_har_pct"] < 0
    assert table.loc[("down", "worse"), "dm_t_vs_har"] < 0
