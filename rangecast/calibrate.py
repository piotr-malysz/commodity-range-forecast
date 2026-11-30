"""Online recalibration of quantile forecasts and backtests of their tails.

The price models are pooled across markets, so a quantile that is right on average can be too wide for one market and
too narrow for another. The recalibration shifts each quantile of each market and target by an offset that is
updated after every outcome (quantile tracking, as in adaptive conformal inference):

    offset <- offset + gamma * (tau - 1{y <= adjusted quantile})

An offset grows while outcomes fall above the quantile more often than 1 - tau and shrinks in the opposite case.
The step `gamma` is not tuned on the test years: several trackers run side by side, from gamma = 0 (no change) up,
and every day the forecast comes from the tracker with the lowest discounted pinball loss on the days before.
Every adjusted forecast therefore uses only outcomes that were known when it was made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .features import TARGETS, TAUS

CALIBRATED = ("har_quantile", "torch_mlp", "torch_gru", "gbm_quantile", "ensemble")
GAMMAS = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02)
DISCOUNT = 0.999
SUFFIX = "_cal"


def track(y: np.ndarray, q: np.ndarray, taus=TAUS, gammas=GAMMAS, discount: float = DISCOUNT):
    """Recalibrated quantiles for one series in time order.

    y: outcomes (n,), q: base quantiles (n, k). Returns the adjusted quantiles (n, k), the index of the tracker used
    each day, the final offsets of every tracker (len(gammas), k) and their discounted losses, which together give
    the forecast for the next day.
    """
    taus = np.asarray(taus, float)
    gam = np.asarray(gammas, float)[:, None]
    off = np.zeros((len(gammas), len(taus)))
    score = np.zeros(len(gammas))
    out = np.empty_like(q, dtype=float)
    chosen = np.empty(len(y), int)
    for i in range(len(y)):
        cand = np.sort(q[i][None, :] + off, axis=1)
        g = int(np.argmin(score))
        out[i], chosen[i] = cand[g], g
        diff = y[i] - cand
        score = discount * score + np.maximum(taus * diff, (taus - 1.0) * diff).mean(axis=1)
        off += gam * (taus[None, :] - (y[i] <= cand))
    return out, chosen, off, score


def recalibrate(pred: pd.DataFrame, model: str, gammas=GAMMAS, discount: float = DISCOUNT, name: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adds the columns `{model}_cal:{target}:{tau}` to a walk-forward prediction frame, per market in date order.
    Also returns the offsets for the next forecast of every market and target (the tracker in use at the end)."""
    name = name or model + SUFFIX
    pred = pred.copy()
    state = []
    for market, g in pred.groupby("market", sort=True):
        g = g.sort_values("next_date")
        for t in TARGETS:
            cols = [f"{model}:{t}:{tau}" for tau in TAUS]
            adj, chosen, off, score = track(g[t].to_numpy(float), g[cols].to_numpy(float), gammas=gammas, discount=discount)
            pred.loc[g.index, [f"{name}:{t}:{tau}" for tau in TAUS]] = adj
            best = int(np.argmin(score))
            state.append({"model": model, "market": market, "target": t, "gamma": gammas[best], "last_date": g["next_date"].max(), **{f"offset_{tau}": off[best, k] for k, tau in enumerate(TAUS)}})
    return pred, pd.DataFrame(state)


def apply_offsets(quantiles: dict, markets, offsets: pd.DataFrame, model: str) -> dict:
    """Shift live forecasts (dict target -> (n, k) array) by the stored offsets of each market."""
    out = {}
    for t in TARGETS:
        q = np.array(quantiles[t], float)
        for i, m in enumerate(markets):
            row = offsets[(offsets.model == model) & (offsets.market == m) & (offsets.target == t)]
            if len(row):
                q[i] = np.sort(q[i] + row[[f"offset_{tau}" for tau in TAUS]].to_numpy(float)[0])
        out[t] = q
    return out


def kupiec(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Unconditional coverage: LR statistic and p-value (chi2, 1 df)."""
    n, x = len(hits), int(hits.sum())
    pi = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = ((n - x) * np.log(1 - pi) if x < n else 0.0) + (x * np.log(pi) if x else 0.0)
    lr = float(-2 * (ll0 - ll1))
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray) -> tuple[float, float]:
    """Independence of exceedances (first-order Markov alternative): LR statistic and p-value (chi2, 1 df)."""
    h = np.asarray(hits, int)
    a, b = h[:-1], h[1:]
    n00, n01, n10, n11 = (((a == i) & (b == j)).sum() for i in (0, 1) for j in (0, 1))

    def ll(k0, k1):
        p = k1 / (k0 + k1) if k0 + k1 else 0.0
        return (k0 * np.log(1 - p) if k0 and p < 1 else 0.0) + (k1 * np.log(p) if k1 else 0.0)

    lr = float(-2 * (ll(n00 + n10, n01 + n11) - ll(n00, n01) - ll(n10, n11)))
    return lr, float(stats.chi2.sf(lr, 1))


def dq(hits: np.ndarray, quantile: np.ndarray, p: float, lags: int = 4) -> tuple[float, float]:
    """Dynamic quantile test of Engle and Manganelli (2004): the demeaned hits should not be predictable from their
    own lags and the forecast itself. Wald statistic and p-value (chi2, lags + 2 df)."""
    hit = np.asarray(hits, float) - p
    n = len(hit)
    X = np.column_stack([np.ones(n - lags)] + [hit[lags - j : n - j] for j in range(1, lags + 1)] + [quantile[lags:]])
    y = hit[lags:]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    stat = float(beta @ X.T @ X @ beta / (p * (1 - p)))
    return stat, float(stats.chi2.sf(stat, X.shape[1]))


TAILS = ((0.05, "below"), (0.95, "above"))


def backtests(pred: pd.DataFrame, models, by: str = "market") -> pd.DataFrame:
    """Tail backtests of the 5% and 95% quantiles of tomorrow's high and low, per market (outcomes outside the
    quantile are the exceedances)."""
    if "roll_or_error" in pred:
        pred = pred[~pred["roll_or_error"].astype(bool)]
    rows = []
    for key, g in pred.groupby(by, sort=True):
        g = g.sort_values("next_date")
        for m in models:
            for t in TARGETS:
                y = g[t].to_numpy(float)
                for tau, side in TAILS:
                    q = g[f"{m}:{t}:{tau}"].to_numpy(float)
                    hits = (y < q) if side == "below" else (y > q)
                    p = tau if side == "below" else 1 - tau
                    lr_uc, p_uc = kupiec(hits, p)
                    lr_ind, p_ind = christoffersen(hits)
                    s_dq, p_dq = dq(hits, q, p)
                    rows.append({by: key, "model": m, "target": t, "quantile": tau, "expected": p, "hit_rate": float(hits.mean()), "kupiec_lr": lr_uc, "kupiec_p": p_uc, "independence_lr": lr_ind, "independence_p": p_ind, "dq_stat": s_dq, "dq_p": p_dq, "obs": len(hits)})
    return pd.DataFrame(rows)


def rejections(tests: pd.DataFrame, level: float = 0.05) -> pd.DataFrame:
    """Number of market-target-tail cells in which each test rejects at `level`, per model."""
    cols = {"kupiec_p": "kupiec", "independence_p": "independence", "dq_p": "dq"}
    out = tests.groupby("model")[list(cols)].agg(lambda s: int((s < level).sum())).rename(columns=cols)
    out["cells"] = tests.groupby("model").size()
    return out.reset_index()


def sensitivity(pred: pd.DataFrame, model: str, gammas=GAMMAS) -> pd.DataFrame:
    """Pinball loss (in % of price) and the spread of 90% coverage across markets for each fixed step, next to the
    online choice. Reported to show that the result does not hinge on one step size."""
    from .models import pinball

    rows = []
    for label, grid in [(f"gamma={g}", (g,)) for g in gammas] + [("online choice", tuple(gammas))]:
        cal, _ = recalibrate(pred, model, gammas=grid, name="x")
        cal = cal[~cal["roll_or_error"].astype(bool)] if "roll_or_error" in cal else cal
        row = {"step": label}
        cover = []
        for t in TARGETS:
            q = cal[[f"x:{t}:{tau}" for tau in TAUS]].to_numpy(float)
            y = cal[t].to_numpy(float)
            row[f"pinball_{t}"] = float((pinball(y, q).mean(axis=1) * 100 * cal["sigma"].to_numpy(float)).mean())
            inside = (y >= q[:, 0]) & (y <= q[:, -1])
            cover.append(pd.Series(inside).groupby(cal["market"].to_numpy()).mean())
        cover = pd.concat(cover)
        row["coverage_90_min"], row["coverage_90_max"] = float(cover.min()), float(cover.max())
        rows.append(row)
    return pd.DataFrame(rows)
