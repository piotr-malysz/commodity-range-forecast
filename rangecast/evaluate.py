from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .calendars import EVENTS
from .features import BASE, EXTRA, TABULAR, TARGETS, TAUS, usable
from .models import BoostedQuantile, Empirical, Ensemble, HarQuantile, TorchModel, Unscaled, pinball

MODELS = ("unscaled", "empirical", "har_quantile_base", "har_quantile", "torch_mlp_base", "torch_mlp", "torch_gru", "gbm_quantile", "ensemble")
ENSEMBLE = ("har_quantile", "torch_mlp", "gbm_quantile")


def make(name: str):
    if name == "unscaled":
        return Unscaled()
    if name == "empirical":
        return Empirical()
    if name == "har_quantile":
        return HarQuantile()
    if name == "har_quantile_base":
        return HarQuantile(BASE)
    if name == "gbm_quantile":
        return BoostedQuantile(TABULAR + EXTRA)
    if name == "ensemble":
        return Ensemble()
    kind = name.split("_")[1]
    if name.endswith("_base"):
        return TorchModel(kind=kind, columns=list(BASE))
    return TorchModel(kind=kind)


def _fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame, feat: pd.DataFrame, factories: dict | None = None) -> dict:
    model = factories[name]() if factories and name in factories else make(name)
    if isinstance(model, (TorchModel, Ensemble)):
        return model.fit(train, feat).predict(test, feat)
    return model.fit(train).predict(test)


def walk_forward(feat: pd.DataFrame, first_test_year: int = 2010, step: int = 2, models=MODELS, min_train_years: int = 5, log=print, factories: dict | None = None) -> pd.DataFrame:
    """Refits every model every `step` years on all earlier data and forecasts the next block. `factories` maps extra
    model names to constructors (used by the experiments)."""
    data = feat[usable(feat)]
    scored = feat[usable(feat, drop_gaps=False)]
    last = int(data["next_date"].dt.year.max())
    frames = []
    for year in range(first_test_year, last + 1, step):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + step}-01-01")
        train = data[data["next_date"] < start]
        test = scored[(scored["next_date"] >= start) & (scored["next_date"] < end)]
        if test.empty or train["next_date"].dt.year.nunique() < min_train_years:
            continue
        block = test[["market", "date", "next_date", "close", "sigma", "next_high", "next_low", "roll_or_error", *TARGETS, *EVENTS]].copy()
        for name in models:
            t0 = time.time()
            if name == "ensemble" and all(m in models for m in ENSEMBLE):
                # the members were fitted on the same block already: average their quantiles
                pred = {t: np.sort(np.mean([block[[f"{m}:{t}:{tau}" for tau in TAUS]].to_numpy(float) for m in ENSEMBLE], axis=0), axis=1) for t in TARGETS}
            else:
                pred = _fit_predict(name, train, test, feat, factories)
            for t in TARGETS:
                for k, tau in enumerate(TAUS):
                    block[f"{name}:{t}:{tau}"] = pred[t][:, k]
            log(f"{year}-{year + step - 1} {name}: {len(train)} train rows, {time.time() - t0:.0f}s")
        frames.append(block)
    return pd.concat(frames, ignore_index=True)


def columns(pred: pd.DataFrame, name: str, target: str) -> np.ndarray:
    return pred[[f"{name}:{target}:{tau}" for tau in TAUS]].to_numpy(float)


def newey_west_t(d: np.ndarray, lags: int = 5) -> float:
    d = np.asarray(d, float)
    u = d - d.mean()
    n = len(d)
    s = u @ u / n
    for lag in range(1, lags + 1):
        s += 2.0 * (1.0 - lag / (lags + 1.0)) * (u[lag:] @ u[:-lag]) / n
    return float(d.mean() / np.sqrt(s / n))


def scores(pred: pd.DataFrame, models=MODELS, reference: str = "har_quantile", by: str | None = None, include_gaps: bool = False) -> pd.DataFrame:
    """Scores on the forecast days. Days flagged `roll_or_error` (next open gaps by more than 10 volatility units,
    mostly contract rolls in unadjusted series) are left out unless include_gaps=True."""
    if "roll_or_error" in pred and not include_gaps:
        pred = pred[~pred["roll_or_error"].astype(bool)]
    if by == "event":
        groups = [(e, pred[pred[e] > 0]) for e in EVENTS] + [("no_event", pred[(pred[list(EVENTS)] == 0).all(axis=1)])]
        groups = [(n, g) for n, g in groups if len(g)]
    else:
        groups = [("all", pred)] if by is None else list(pred.groupby(by))
    rows = []
    for gname, g in groups:
        for t in TARGETS:
            y = g[t].to_numpy(float)
            scale = 100.0 * g["sigma"].to_numpy(float)
            losses = {m: pinball(y, columns(g, m, t)).mean(axis=1) * scale for m in models}
            for m in models:
                q = columns(g, m, t)
                row = {
                    "group": gname,
                    "target": t,
                    "model": m,
                    "obs": len(g),
                    "pinball_pct": float(losses[m].mean()),
                    "skill_vs_unscaled_pct": float(100.0 * (1.0 - losses[m].mean() / losses["unscaled"].mean())) if "unscaled" in losses else np.nan,
                    "skill_vs_empirical_pct": float(100.0 * (1.0 - losses[m].mean() / losses["empirical"].mean())) if "empirical" in losses else np.nan,
                    "coverage_90": float(np.mean((y >= q[:, 0]) & (y <= q[:, -1]))),
                    "coverage_80": float(np.mean((y >= q[:, 1]) & (y <= q[:, -2]))),
                    "below_median": float(np.mean(y <= q[:, 3])),
                }
                if m != reference:
                    daily = pd.Series(losses[reference] - losses[m]).groupby(g["next_date"].to_numpy()).sum()
                    row["dm_t_vs_" + reference] = newey_west_t(daily.to_numpy())
                rows.append(row)
    return pd.DataFrame(rows)


def price_errors(pred: pd.DataFrame, models=MODELS) -> pd.DataFrame:
    rows = []
    for m in models:
        high = pred["close"] * np.exp(pred["sigma"] * pred[f"{m}:up:0.5"])
        low = pred["close"] * np.exp(-pred["sigma"] * pred[f"{m}:down:0.5"])
        err_h = np.abs(high / pred["next_high"] - 1.0)
        err_l = np.abs(low / pred["next_low"] - 1.0)
        rows.append({"model": m, "median_abs_error_high_pct": 100 * float(np.median(err_h)), "mean_abs_error_high_pct": 100 * float(np.mean(err_h)), "median_abs_error_low_pct": 100 * float(np.median(err_l))})
    return pd.DataFrame(rows)


def naive_price_errors(pred: pd.DataFrame) -> dict:
    err = np.abs(pred["close"] / pred["next_high"] - 1.0)
    return {"model": "tomorrow high = today's close", "median_abs_error_high_pct": 100 * float(np.median(err)), "mean_abs_error_high_pct": 100 * float(np.mean(err)), "median_abs_error_low_pct": 100 * float(np.median(np.abs(pred["close"] / pred["next_low"] - 1.0)))}


