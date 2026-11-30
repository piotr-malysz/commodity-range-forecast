"""Candidate improvements of the price model, compared in the same walk-forward as the main models.

Every candidate is scored on the pinball loss of the high and the low together, against the HAR quantile regression
with events, before and after the per-market recalibration. Candidates that do not survive are kept in the table,
so the README can say what was tried.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import calibrate
from .evaluate import ENSEMBLE, newey_west_t, walk_forward
from .features import EXTRA, GAPS, TABULAR, TARGETS, TAUS, TREND
from .models import BoostedQuantile, HarQuantile, pinball

FACTORIES = {
    "har_market": lambda: HarQuantile(market_effects=True),
    "har_gaps": lambda: HarQuantile(TABULAR + GAPS),
    "har_trend": lambda: HarQuantile(TABULAR + TREND),
    "har_all": lambda: HarQuantile(TABULAR + EXTRA, market_effects=True),
    "gbm_har_features": lambda: BoostedQuantile(TABULAR),
}
MODELS = ("har_quantile", "torch_mlp", "gbm_quantile", *FACTORIES)
COMBINATIONS = {
    "avg_har_mlp": ("har_quantile", "torch_mlp"),
    "avg_har_gbm": ("har_quantile", "gbm_quantile"),
    "avg_har_mlp_gbm_har_features": ("har_quantile", "torch_mlp", "gbm_har_features"),
    "ensemble": ENSEMBLE,
}
DESCRIPTIONS = {
    "har_quantile": "HAR quantile regression + events (reference)",
    "torch_mlp": "PyTorch MLP + events",
    "har_market": "HAR + one intercept per market",
    "har_gaps": "HAR + overnight share of variance, close-to-close vs range variance, share of one-sided sessions",
    "har_trend": "HAR + 5- and 22-day trend in volatility units",
    "har_all": "HAR + all of the above",
    "gbm_quantile": "gradient-boosted trees (pinball loss) on the HAR features, the candidate features and the market",
    "gbm_har_features": "gradient-boosted trees on the HAR features and the market only",
    "avg_har_mlp": "average of the HAR and MLP quantiles",
    "avg_har_gbm": "average of the HAR and boosted-tree quantiles",
    "avg_har_mlp_gbm_har_features": "average of HAR, MLP and trees on the HAR features only",
    "ensemble": "average of HAR, MLP and trees on all features (the ensemble of the main results)",
}


def combine(pred: pd.DataFrame, members, name: str) -> pd.DataFrame:
    cols = {f"{name}:{t}:{tau}": np.mean([pred[f"{m}:{t}:{tau}"].to_numpy(float) for m in members], axis=0) for t in TARGETS for tau in TAUS}
    return pd.concat([pred, pd.DataFrame(cols, index=pred.index)], axis=1)


def _loss(pred: pd.DataFrame, model: str) -> np.ndarray:
    scale = 100.0 * pred["sigma"].to_numpy(float)
    return sum(pinball(pred[t].to_numpy(float), pred[[f"{model}:{t}:{tau}" for tau in TAUS]].to_numpy(float)).mean(axis=1) * scale for t in TARGETS) / 2.0


def compare(pred: pd.DataFrame, models, reference: str = "har_quantile") -> pd.DataFrame:
    """Loss of the high and the low together, gain against the reference and its DM statistic, raw and
    recalibrated, plus the spread of 90% coverage across market-target pairs."""
    for m in models:
        pred, _ = calibrate.recalibrate(pred, m)
    pred = pred[~pred["roll_or_error"].astype(bool)]
    days = pred["next_date"].to_numpy()
    ref = _loss(pred, reference)
    ref_cal = _loss(pred, reference + calibrate.SUFFIX)
    rows = []
    for m in models:
        row = {"model": m, "description": DESCRIPTIONS.get(m, "")}
        for tag, name in (("", m), ("_cal", m + calibrate.SUFFIX)):
            loss = _loss(pred, name)
            for base_tag, base in (("ref", ref), ("ref_cal", ref_cal)):
                if tag == "" and base_tag == "ref_cal":
                    continue
                d = base - loss
                row[f"gain{tag}_vs_{base_tag}_pct"] = float(100.0 * d.mean() / base.mean())
                row[f"dm_t{tag}_vs_{base_tag}"] = newey_west_t(pd.Series(d).groupby(days).sum().to_numpy()) if np.any(d) else np.nan
            row[f"pinball{tag}"] = float(loss.mean())
            cover = []
            for t in TARGETS:
                y = pred[t].to_numpy(float)
                inside = (y >= pred[f"{name}:{t}:0.05"].to_numpy()) & (y <= pred[f"{name}:{t}:0.95"].to_numpy())
                cover.append(pd.Series(inside).groupby(pred["market"].to_numpy()).mean())
            cover = pd.concat(cover)
            row[f"coverage90_min{tag}"], row[f"coverage90_max{tag}"] = float(cover.min()), float(cover.max())
        rows.append(row)
    return pd.DataFrame(rows)


def run(feat: pd.DataFrame, first_test_year: int = 2010, step: int = 2, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = walk_forward(feat, first_test_year, step, MODELS, log=log, factories=FACTORIES)
    for name, members in COMBINATIONS.items():
        pred = combine(pred, members, name)
    return pred, compare(pred, list(MODELS) + list(COMBINATIONS))
