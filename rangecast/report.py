from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import TAUS

INK = "#1f2933"
MUTED = "#7b8794"
COLORS = {"unscaled": "#9aa5b1", "empirical": "#7b8794", "har_quantile_base": "#9fbfe0", "har_quantile": "#2f6fae", "torch_mlp_base": "#e8a77f", "torch_mlp": "#c2571a", "torch_gru": "#3a8f5c", "gbm_quantile": "#8e5bb5", "ensemble": "#1f2933"}
COLORS.update({m + "_cal": c for m, c in list(COLORS.items())})


def plot_market_coverage(pred: pd.DataFrame, model: str, path: Path) -> None:
    """Coverage of the 90% interval by market and target, before and after recalibration."""
    if "roll_or_error" in pred:
        pred = pred[~pred["roll_or_error"].astype(bool)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    markets = sorted(pred["market"].unique())
    x = np.arange(len(markets))
    for ax, target in zip(axes, ("up", "down")):
        for name, color, marker, label in ((model, MUTED, "o", "pooled model"), (model + "_cal", COLORS[model], "D", "recalibrated per market")):
            cover = []
            for mk in markets:
                g = pred[pred.market == mk]
                y = g[target].to_numpy()
                cover.append(100 * np.mean((y >= g[f"{name}:{target}:0.05"]) & (y <= g[f"{name}:{target}:0.95"])))
            ax.plot(x, cover, lw=0, marker=marker, ms=6, color=color, label=label)
        ax.axhline(90, color=INK, lw=0.8, ls="--")
        ax.set_xticks(x, markets)
        ax.set_title("tomorrow's high" if target == "up" else "tomorrow's low", fontsize=10, color=INK)
        _style(ax)
    axes[0].set_ylabel("outcomes inside the 90% interval (%)", fontsize=9)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(alpha=0.25, linewidth=0.6)


def plot_example(pred: pd.DataFrame, market: str, model: str, path: Path, start: str, end: str) -> None:
    g = pred[(pred.market == market) & (pred.next_date >= start) & (pred.next_date <= end)].sort_values("next_date")
    c, s = g["close"].to_numpy(), g["sigma"].to_numpy()
    q = {tau: c * np.exp(s * g[f"{model}:up:{tau}"].to_numpy()) for tau in TAUS}
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(g.next_date, q[0.05], q[0.95], color=COLORS[model], alpha=0.15, lw=0, label="90% interval for tomorrow's high")
    ax.fill_between(g.next_date, q[0.25], q[0.75], color=COLORS[model], alpha=0.3, lw=0, label="50% interval")
    ax.plot(g.next_date, q[0.5], color=COLORS[model], lw=1.2, label="median forecast")
    ax.plot(g.next_date, g.next_high, color=INK, lw=0, marker="o", ms=2.5, label="actual high")
    ax.plot(g.next_date, g.close, color=MUTED, lw=0.8, label="previous close")
    ax.set_title(f"{market}: tomorrow's high, {model}", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False, ncol=3)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(pred: pd.DataFrame, models, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, target in zip(axes, ("up", "down")):
        y = pred[target].to_numpy()
        for m in models:
            hit = [np.mean(y <= pred[f"{m}:{target}:{tau}"].to_numpy()) for tau in TAUS]
            ax.plot(TAUS, hit, marker="o", ms=3, color=COLORS[m], label=m)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        ax.set_xlabel("nominal quantile", fontsize=9)
        ax.set_ylabel("share of outcomes below the forecast", fontsize=9)
        ax.set_title("tomorrow's high" if target == "up" else "tomorrow's low", fontsize=10, color=INK)
        _style(ax)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(df: pd.DataFrame, digits: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |")
    return "\n".join(lines)


def write_summary(out: Path) -> Path:
    parts = ["# Results\n"]
    for name, title in (("data_quality.csv", "Data quality"), ("scores.csv", "Pooled scores"), ("scores_including_gap_days.csv", "Pooled scores including days with a gap above 10 volatility units"), ("scores_by_market.csv", "Scores by market"), ("scores_by_event.csv", "Scores on event days"), ("price_errors.csv", "Price errors of the median forecast"), ("calibration_rejections.csv", "Tail backtests: rejections at 5% out of 24 market-target-tail cells"), ("calibration_sensitivity.csv", "Recalibration with fixed steps and with the online choice"), ("experiments.csv", "Candidate improvements"), ("horizons_scores.csv", "Range of the next H sessions"), ("horizons_reliability.csv", "Touch probabilities: forecast and realized"), ("fatigue_sn_slopes.csv", "S-N curve exponents"), ("fatigue_hazard.csv", "Hazard of a failure by sessions since the last one"), ("fatigue_hazard_test.csv", "Does fatigue predict failures?"), ("fatigue_levels_raw.csv", "Break rate of recent highs and lows by number of tests"), ("fatigue_levels_test.csv", "Do tests predict breaks?"), ("fatigue_damage.csv", "Miner damage in the range model"), ("econ_risk_budget.csv", "Intraday risk budget"), ("econ_bands.csv", "Limit and stop bands at the forecast quantiles"), ("econ_bands_by_period.csv", "Bands by period"), ("calibration_tests.csv", "Tail backtests by market")):
        p = out / name
        if p.exists():
            parts += [f"## {title}\n", markdown(pd.read_csv(p)) + "\n"]
    path = out / "summary.md"
    path.write_text("\n".join(parts))
    return path
