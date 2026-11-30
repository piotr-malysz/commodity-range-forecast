import numpy as np
import pandas as pd
from scipy import stats

from rangecast import calibrate
from rangecast.features import TAUS
from rangecast.models import pinball


def _biased(n=6000, shift=0.4, seed=0):
    y = np.random.default_rng(seed).normal(0, 1, n)
    q = np.tile(stats.norm.ppf(TAUS), (n, 1)) + shift
    return y, q


def test_tracking_fixes_a_biased_forecast_and_lowers_the_loss():
    y, q = _biased()
    adj, chosen, _, _ = calibrate.track(y, q)
    late = slice(2000, None)
    below = (y[late, None] <= adj[late]).mean(axis=0)
    assert np.abs(below - np.array(TAUS)).max() < 0.03
    assert np.abs((y[late, None] <= q[late]).mean(axis=0) - np.array(TAUS)).max() > 0.1
    assert pinball(y[late], adj[late]).mean() < pinball(y[late], q[late]).mean()
    assert (chosen[late] > 0).all()


def test_tracking_uses_only_past_outcomes():
    y, q = _biased(n=500)
    adj, *_ = calibrate.track(y, q)
    y2 = y.copy()
    y2[300:] += 5.0
    adj2, *_ = calibrate.track(y2, q)
    np.testing.assert_allclose(adj[:301], adj2[:301])
    assert not np.allclose(adj[301:], adj2[301:])


def test_zero_step_leaves_forecasts_unchanged_and_quantiles_stay_ordered():
    y, q = _biased(n=300)
    adj, *_ = calibrate.track(y, q, gammas=(0.0,))
    np.testing.assert_allclose(adj, q)
    adj, *_ = calibrate.track(y, q)
    assert (np.diff(adj, axis=1) >= 0).all()


def test_recalibrate_and_live_offsets_match_the_next_tracked_forecast():
    y, q = _biased(n=800)
    rows = []
    for m in ("A", "B"):
        df = pd.DataFrame({"market": m, "next_date": pd.bdate_range("2010-01-04", periods=len(y)), "up": y, "down": y, "sigma": 0.01})
        for k, tau in enumerate(TAUS):
            df[f"base:up:{tau}"] = q[:, k]
            df[f"base:down:{tau}"] = q[:, k]
        rows.append(df)
    pred = pd.concat(rows, ignore_index=True)
    out, state = calibrate.recalibrate(pred, "base")
    assert len(state) == 4
    # the stored offsets applied to the base forecast give the forecast the tracker would make next
    y_next = np.r_[y, 0.0]
    q_next = np.vstack([q, q[-1]])
    adj_next, *_ = calibrate.track(y_next, q_next)
    live = calibrate.apply_offsets({"up": q[-1:], "down": q[-1:]}, ["A"], state, "base")
    np.testing.assert_allclose(live["up"][0], adj_next[-1])


def test_backtests_flag_wrong_rates_and_clustered_exceedances():
    rng = np.random.default_rng(1)
    n, p = 4000, 0.05
    fair = rng.random(n) < p
    _, p_fair = calibrate.kupiec(fair, p)
    _, p_wide = calibrate.kupiec(rng.random(n) < 0.02, p)
    assert p_fair > 0.01 and p_wide < 1e-6
    clustered = np.repeat(rng.random(n // 5) < p, 5)
    assert calibrate.christoffersen(clustered)[1] < 1e-6
    assert calibrate.christoffersen(fair)[1] > 0.01
    q = rng.normal(size=n)
    assert calibrate.dq(clustered, q, p)[1] < 1e-6
    assert calibrate.dq(fair, q, p)[1] > 0.01
