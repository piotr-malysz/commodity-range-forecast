import numpy as np
import pandas as pd

from rangecast import evaluate, features, models


def _panel(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in ("A", "B"):
        sig = np.exp(rng.normal(0, 0.7, n))
        tab = rng.normal(0, 1, (n, len(features.TABULAR)))
        tab[:, 0] = np.log(sig)
        up = np.abs(rng.normal(0, 1, n)) * sig + 0.1
        down = np.abs(rng.normal(0, 1, n)) * sig + 0.1
        df = pd.DataFrame(tab, columns=features.TABULAR)
        df["market"] = m
        df["up"], df["down"] = up, down
        df["sigma"] = 0.01
        df["date"] = pd.bdate_range("2005-01-03", periods=n)
        df["next_date"] = df["date"] + pd.Timedelta(days=1)
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    for col in features.SEQUENCE:
        if col not in out:
            out[col] = 0.0
    return out


def test_pinball_is_minimized_at_true_quantile():
    y = np.random.default_rng(0).normal(0, 1, 200000)
    grid = np.linspace(-2, 2, 81)
    loss = [models.pinball(y, np.full((len(y), 7), g)).mean(axis=0)[5] for g in grid]
    assert abs(grid[int(np.argmin(loss))] - 1.2816) < 0.06


def test_quantile_regression_uses_signal_and_does_not_cross():
    df = _panel()
    train, test = df.iloc[: len(df) // 2], df.iloc[len(df) // 2 :]
    har = models.HarQuantile().fit(train).predict(test)
    emp = models.Empirical().fit(train).predict(test)
    assert np.all(np.diff(har["up"], axis=1) >= 0)
    y = test["up"].to_numpy()
    assert models.pinball(y, har["up"]).mean() < models.pinball(y, emp["up"]).mean()


def test_torch_model_quantiles_are_monotone_and_learn():
    df = _panel(1500)
    train, test = df.iloc[:2000], df.iloc[2000:]
    net = models.TorchModel(kind="mlp", epochs=40, seeds=(0,)).fit(train, df)
    pred = net.predict(test, df)
    assert np.all(np.diff(pred["up"], axis=1) >= -1e-6)
    y = test["up"].to_numpy()
    emp = models.Empirical().fit(train).predict(test)
    assert models.pinball(y, pred["up"]).mean() < models.pinball(y, emp["up"]).mean()


def test_newey_west_size():
    rng = np.random.default_rng(1)
    t = np.array([evaluate.newey_west_t(rng.normal(0, 1, 500)) for _ in range(400)])
    assert 0.02 < np.mean(np.abs(t) > 1.96) < 0.09
