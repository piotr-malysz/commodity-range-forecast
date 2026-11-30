import numpy as np
import pandas as pd

from rangecast import econ


def _paths(n=3000, steps=300, seed=0):
    rng = np.random.default_rng(seed)
    c = np.full(n, 100.0)
    # the session starts after an overnight gap, then moves in small steps
    open_ = c * np.exp(rng.normal(0, 0.004, n))
    paths = open_[:, None] * np.exp(np.cumsum(rng.normal(0, 0.012 / np.sqrt(steps), (n, steps)), axis=1))
    paths = np.column_stack([open_, paths])
    frame = pd.DataFrame({"market": "CL", "next_date": pd.bdate_range("2000-01-03", periods=n), "close": c, "sigma": 0.01, "next_open": open_, "next_high": paths.max(1), "next_low": paths.min(1), "next_close": paths[:, -1]})
    frame["m:down:0.5"] = 0.6
    frame["m:up:0.5"] = 0.6
    return frame, paths


def _explicit(paths, lower, upper, side, tick):
    """Order-by-order simulation of the two resting orders along each path, flattening at the last price."""
    pnl = np.zeros(len(paths))
    for i, path in enumerate(paths):
        pos, cash, buy_open, sell_open = 0, 0.0, True, True
        for k, x in enumerate(path):
            if side == "fade":
                if buy_open and x <= lower - tick:
                    price = x if k == 0 else lower
                    pos, cash, buy_open = pos + 1, cash - price, False
                if sell_open and x >= upper + tick:
                    price = x if k == 0 else upper
                    pos, cash, sell_open = pos - 1, cash + price, False
            else:
                if buy_open and x >= upper:
                    price = (x if k == 0 else upper) + tick
                    pos, cash, buy_open = pos + 1, cash - price, False
                if sell_open and x <= lower:
                    price = (x if k == 0 else lower) - tick
                    pos, cash, sell_open = pos - 1, cash + price, False
        pnl[i] = cash + pos * path[-1]
    return pnl


def test_band_profit_matches_an_order_by_order_simulation():
    frame, paths = _paths(n=400, steps=200)
    lower = 100.0 * np.exp(-0.01 * 0.6)
    upper = 100.0 * np.exp(0.01 * 0.6)
    for side in ("fade", "breakout"):
        tr = econ.band_trades(frame, "m", 0.5, side, ticks={"CL": 0.01}, close_ticks=0.0)
        explicit = _explicit(paths, lower, upper, side, 0.01)
        # log returns against price differences on a price of about 100: equal up to second-order terms
        np.testing.assert_allclose(tr["pnl_bps"].to_numpy() / 1e4, explicit / 100.0, rtol=0.03, atol=2e-4)


def test_band_profit_is_zero_on_a_martingale_without_costs():
    frame, _ = _paths(n=3000)
    for side in ("fade", "breakout"):
        tr = econ.band_trades(frame, "m", 0.5, side, ticks={"CL": 0.0}, close_ticks=0.0)
        mean, se = tr["pnl_bps"].mean(), tr["pnl_bps"].std() / np.sqrt(len(tr))
        assert abs(mean) < 3 * se + 1.0


def test_risk_budget_breaches_and_exposure():
    n = 5000
    rng = np.random.default_rng(2)
    y = np.abs(rng.normal(0, 1, n))
    q95 = np.quantile(y, 0.95)
    frame = pd.DataFrame({"market": "CL", "sigma": 0.01, "up": y, "down": y, "m:up:0.95": q95, "m:down:0.95": q95, "w:up:0.95": 2 * q95, "w:down:0.95": 2 * q95})
    out = econ.risk_budget(frame, ["m", "w"]).set_index(["model", "direction"])
    assert abs(out.loc[("m", "long"), "breach_rate"] - 0.05) < 0.005
    assert out.loc[("w", "long"), "breach_rate"] < 0.01
    assert out.loc[("m", "long"), "mean_exposure"] > 1.9 * out.loc[("w", "long"), "mean_exposure"]
