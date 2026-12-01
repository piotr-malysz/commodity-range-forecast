"""How far the price gets within H sessions: the highest high and the lowest low of the next H sessions.

This is the Wöhler (S-N) curve of fatigue testing read as a forecast: for a level at distance S from today's close
it gives the probability that the price reaches it within N sessions, i.e. P(touch within N | S, today's state).

Targets, in units of sigma_t * sqrt(H) so that one model shape serves all volatility levels:

    up_H   = log(max(high_{t+1..t+H}) / close_t) / (sigma_t sqrt(H))
    down_H = log(close_t / min(low_{t+1..t+H})) / (sigma_t sqrt(H))

Models, walk-forward in 2-year blocks with an H-session purge before each block (a training target must end before
the first forecast of the block):
    diffusion   the running maximum of a Brownian motion, q_tau = c * Phi^-1((1 + tau) / 2), one fitted scale c per
                target: the textbook S-N curve, N proportional to S^2
    empirical   unconditional quantiles of the scaled target (the volatility-scaled benchmark)
    har         HAR quantile regression on the repo's features
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .evaluate import newey_west_t
from .features import TABULAR, TARGETS, TAUS  # noqa: F401  (TAUS is re-exported for the CLI)
from .models import Empirical, HarQuantile, pinball

HORIZONS = (1, 5, 10)
MODELS = ("diffusion", "empirical", "har")


def targets(feat: pd.DataFrame, H: int) -> pd.DataFrame:
    """Scaled H-session targets. Windows that contain a flagged gap (`roll_or_error`) are dropped."""
    out = []
    for _, g in feat.groupby("market", sort=False):
        g = g.copy()
        hi = g["high"][::-1].rolling(H, min_periods=H).max()[::-1].shift(-1)
        lo = g["low"][::-1].rolling(H, min_periods=H).min()[::-1].shift(-1)
        # roll_or_error on day t flags the gap into day t + 1, so the window of day t covers the flags of t .. t+H-1
        flag = g["roll_or_error"].astype(float)[::-1].rolling(H, min_periods=1).max()[::-1]
        scale = g["sigma"] * np.sqrt(H)
        g["up"] = np.log(hi / g["close"]) / scale
        g["down"] = np.log(g["close"] / lo) / scale
        g["window_flagged"] = flag.fillna(1.0).astype(bool)
        out.append(g)
    f = pd.concat(out)
    ok = np.isfinite(f[TABULAR + list(TARGETS)]).all(axis=1) & np.isfinite(f["sigma"]) & ~f["window_flagged"]
    return f[ok].reset_index(drop=True)


class Diffusion:
    """Quantiles of the maximum of a Brownian motion over the horizon, with one scale per target fitted by the
    pinball loss on the training data."""

    name = "diffusion"
    GRID = np.linspace(0.3, 2.0, 171)

    def fit(self, train: pd.DataFrame):
        z = stats.norm.ppf((1 + np.array(TAUS)) / 2)
        self.q = {}
        for t in TARGETS:
            y = train[t].to_numpy(float)
            loss = [pinball(y, np.tile(c * z, (len(y), 1))).mean() for c in self.GRID]
            self.q[t] = self.GRID[int(np.argmin(loss))] * z
        return self

    def predict(self, df: pd.DataFrame) -> dict:
        return {t: np.tile(self.q[t], (len(df), 1)) for t in TARGETS}


def make(name: str):
    return {"diffusion": Diffusion, "empirical": Empirical, "har": lambda: HarQuantile(TABULAR)}[name]()


def walk_forward(feat: pd.DataFrame, H: int, first_test_year: int = 2010, step: int = 2, models=MODELS, log=print) -> pd.DataFrame:
    f = targets(feat, H)
    blocks = []
    for y0 in range(first_test_year, int(f["date"].dt.year.max()) + 1, step):
        start, end = pd.Timestamp(f"{y0}-01-01"), pd.Timestamp(f"{y0 + step}-01-01")
        test = f[(f["date"] >= start) & (f["date"] < end)]
        train = f[f["date"] < start - pd.tseries.offsets.BDay(H + 1)]
        if test.empty or train["date"].dt.year.nunique() < 5:
            continue
        block = test[["market", "date", "close", "sigma", *TARGETS]].copy()
        block["H"] = H
        for name in models:
            pred = make(name).fit(train).predict(test)
            for t in TARGETS:
                for k, tau in enumerate(TAUS):
                    block[f"{name}:{t}:{tau}"] = pred[t][:, k]
        blocks.append(block)
        log(f"H={H} {y0}-{y0 + step - 1}: {len(train)} train rows")
    return pd.concat(blocks, ignore_index=True)


def scores(pred: pd.DataFrame, models=MODELS, reference: str = "empirical") -> pd.DataFrame:
    """Pinball loss of the high and the low together in % of price, gains against the reference with Newey-West t
    (lags H + 5 for the overlapping windows) and 90% coverage."""
    H = int(pred["H"].iloc[0])
    scale = 100.0 * pred["sigma"].to_numpy(float) * np.sqrt(H)
    days = pred["date"].to_numpy()
    loss = {m: sum(pinball(pred[t].to_numpy(float), pred[[f"{m}:{t}:{tau}" for tau in TAUS]].to_numpy(float)).mean(axis=1) * scale for t in TARGETS) / 2 for m in models}
    rows = []
    for m in models:
        d = loss[reference] - loss[m]
        row = {"H": H, "model": m, "pinball_pct": float(loss[m].mean()), f"gain_vs_{reference}_pct": float(100 * d.mean() / loss[reference].mean())}
        row[f"t_vs_{reference}"] = newey_west_t(pd.Series(d).groupby(days).sum().to_numpy(), lags=H + 5) if m != reference else np.nan
        for t in TARGETS:
            y = pred[t].to_numpy(float)
            row[f"coverage_90_{t}"] = float(np.mean((y >= pred[f"{m}:{t}:0.05"]) & (y <= pred[f"{m}:{t}:0.95"])))
        rows.append(row)
    return pd.DataFrame(rows)


def touch_probability(quantiles: np.ndarray, z: np.ndarray | float) -> np.ndarray:
    """P(target >= z) from quantiles at TAUS, by linear interpolation of the quantile function. Outside the
    5%-95% quantiles the probability is reported at the bound (0.95 or 0.05), so read it as "at least" or "at most"."""
    q = np.atleast_2d(np.asarray(quantiles, float))
    z = np.broadcast_to(np.asarray(z, float), (q.shape[0],))
    taus = np.asarray(TAUS, float)
    cdf = np.array([np.interp(zi, qi, taus, left=taus[0], right=taus[-1]) for qi, zi in zip(q, z)])
    return 1.0 - cdf


def reliability(pred: pd.DataFrame, model: str = "har", levels=(0.5, 1.0, 1.5, 2.0)) -> pd.DataFrame:
    """Forecast and realized touch frequencies for fixed distances (in sigma*sqrt(H)) above and below the close."""
    rows = []
    for t, side in (("up", "above"), ("down", "below")):
        q = pred[[f"{model}:{t}:{tau}" for tau in TAUS]].to_numpy(float)
        y = pred[t].to_numpy(float)
        for x in levels:
            p = touch_probability(q, x)
            rows.append({"H": int(pred["H"].iloc[0]), "model": model, "level": f"{x:g} sigma sqrt(H) {side}", "forecast": float(p.mean()), "realized": float(np.mean(y >= x))})
    return pd.DataFrame(rows)


def live(feat: pd.DataFrame, market: str, levels, horizons=HORIZONS) -> pd.DataFrame:
    """Touch probabilities of price levels from the last close of `market`, from HAR models fitted on all data."""
    rows = []
    for H in horizons:
        f = targets(feat, H)
        model = HarQuantile(TABULAR).fit(f)
        last = feat[(feat["market"] == market) & np.isfinite(feat[TABULAR + ["sigma"]]).all(axis=1)].tail(1)
        if last.empty:
            raise SystemExit(f"no usable data for {market}")
        pred = model.predict(last)
        close, sigma = float(last["close"].iloc[0]), float(last["sigma"].iloc[0])
        for level in levels:
            if level >= close:
                z = np.log(level / close) / (sigma * np.sqrt(H))
                p = touch_probability(pred["up"], z)[0]
            else:
                z = np.log(close / level) / (sigma * np.sqrt(H))
                p = touch_probability(pred["down"], z)[0]
            rows.append({"market": market, "last_date": last["date"].iloc[0].date(), "close": close, "level": level, "sessions": H, "p_touch": p})
    return pd.DataFrame(rows)
