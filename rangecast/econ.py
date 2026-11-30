"""What the range forecast is worth to a trader: a band of resting limit orders around the previous close.

After the close of day t a trader rests a buy limit at a low quantile of tomorrow's low and a sell limit at the
matching high quantile of tomorrow's high, both in price units, and flattens any position at the next settlement.
The profit of a day does not depend on the order in which the two limits are reached:

    both filled     log(sell / buy)                       the band is captured, no position at the close
    buy filled      log(next close / buy) - close cost    long from the limit, sold at the settlement
    sell filled     log(sell / next close) - close cost   short from the limit, bought at the settlement
    none            0

so daily open, high, low and close bars are enough. A limit counts as filled only if the market trades one tick
through it. An order that the session opens through is filled at the opening price, as a resting order would be;
otherwise it fills at the limit. Flattening at the settlement costs one tick. Under a martingale every such rule earns nothing before costs, so a profit can only
come from intraday mean reversion, and the forecast decides how much of it the band catches.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import newey_west_t

TICKS = {"CL": 0.01, "BZ": 0.01, "HO": 0.0001, "RB": 0.0001, "NG": 0.001, "GC": 0.10}
BANDS = (0.25, 0.5, 0.75, 0.9)


def add_next_bar(pred: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """Adds the open and close of the forecast session (the walk-forward frame stores only its high and low)."""
    nxt = feat[["market", "date", "open", "close"]].copy()
    nxt["next_open"] = nxt.groupby("market")["open"].shift(-1)
    nxt["next_close"] = nxt.groupby("market")["close"].shift(-1)
    merged = pred[["market", "date"]].merge(nxt[["market", "date", "next_open", "next_close"]], on=["market", "date"], how="left")
    out = pred.drop(columns=["next_open", "next_close"], errors="ignore").copy()
    out["next_open"] = merged["next_open"].to_numpy()
    out["next_close"] = merged["next_close"].to_numpy()
    return out


def band_trades(pred: pd.DataFrame, model: str, tau: float, side: str = "fade", ticks: dict = TICKS, close_ticks: float = 1.0) -> pd.DataFrame:
    """Daily profit in basis points of the previous close for a band at the `tau` quantiles of the fall to tomorrow's
    low and the rise to tomorrow's high, so that each side is reached with probability about 1 - tau.

    side="fade": resting limits, buy at the lower edge and sell at the upper edge. A limit fills only if the market
    trades one tick through it, at the limit or at the open if the session opens through it.
    side="breakout": stop orders at the same prices, buy at the upper edge and sell at the lower edge, as soon as
    the market touches them, at the stop or at the open if the session opens through it, plus one tick of slippage.
    Either way the position is flat after both orders fill and is closed at the settlement otherwise, for one tick.
    """
    c = pred["close"].to_numpy(float)
    s = pred["sigma"].to_numpy(float)
    tick = pred["market"].map(ticks).fillna(0.0).to_numpy(float)
    lower = c * np.exp(-s * pred[f"{model}:down:{tau}"].to_numpy(float))
    upper = c * np.exp(s * pred[f"{model}:up:{tau}"].to_numpy(float))
    n, o = pred["next_close"].to_numpy(float), pred["next_open"].to_numpy(float)
    hi, lo = pred["next_high"].to_numpy(float), pred["next_low"].to_numpy(float)
    if side == "fade":
        bought, sold = lo <= lower - tick, hi >= upper + tick
        buy, sell = np.minimum(lower, o), np.maximum(upper, o)
    elif side == "breakout":
        bought, sold = hi >= upper, lo <= lower
        buy, sell = np.maximum(upper, o) + tick, np.minimum(lower, o) - tick
    else:
        raise ValueError(side)
    cost = close_ticks * tick / c
    pnl = np.where(bought & sold, np.log(sell / buy), 0.0)
    pnl = np.where(bought & ~sold, np.log(n / buy) - cost, pnl)
    pnl = np.where(sold & ~bought, np.log(sell / n) - cost, pnl)
    return pd.DataFrame({"market": pred["market"].to_numpy(), "next_date": pred["next_date"].to_numpy(), "sigma": s, "bought": bought, "sold": sold, "pnl_bps": 1e4 * pnl})


def summary(pred: pd.DataFrame, models, bands=BANDS, side: str = "fade") -> pd.DataFrame:
    """Per model and band: fill rates against their nominal level, mean profit per market-day, and the annualized
    Sharpe ratio and t statistic of a portfolio that gives every market the same risk (profit divided by the
    market's volatility, averaged across markets each day)."""
    pred = pred[~pred["roll_or_error"].astype(bool) & np.isfinite(pred["next_close"])]
    rows = []
    for m in models:
        for tau in bands:
            tr = band_trades(pred, m, tau, side)
            daily = (tr["pnl_bps"] / (1e4 * tr["sigma"])).groupby(tr["next_date"]).mean()
            rows.append(
                {
                    "side": side,
                    "model": m,
                    "tau": tau,
                    "nominal_fill": 1 - tau,
                    "buy_fill": float(tr["bought"].mean()),
                    "sell_fill": float(tr["sold"].mean()),
                    "both_fill": float((tr["bought"] & tr["sold"]).mean()),
                    "pnl_bps_per_day": float(tr["pnl_bps"].mean()),
                    "sharpe": float(np.sqrt(252) * daily.mean() / daily.std()),
                    "t": newey_west_t(daily.to_numpy()),
                    "days": int(daily.size),
                }
            )
    return pd.DataFrame(rows)


def by_market(pred: pd.DataFrame, model: str, tau: float = 0.5, side: str = "fade") -> pd.DataFrame:
    pred = pred[~pred["roll_or_error"].astype(bool) & np.isfinite(pred["next_close"])]
    tr = band_trades(pred, model, tau, side)
    rows = []
    for mk, g in tr.groupby("market"):
        daily = (g["pnl_bps"] / (1e4 * g["sigma"])).to_numpy()
        rows.append({"market": mk, "side": side, "model": model, "tau": tau, "buy_fill": float(g["bought"].mean()), "sell_fill": float(g["sold"].mean()), "pnl_bps_per_day": float(g["pnl_bps"].mean()), "sharpe": float(np.sqrt(252) * daily.mean() / daily.std()), "t": newey_west_t(daily)})
    return pd.DataFrame(rows)


def risk_budget(pred: pd.DataFrame, models, tau: float = 0.95, budget: float = 0.01) -> pd.DataFrame:
    """Intraday risk budget. A long position is sized so that a fall to the `tau` quantile of tomorrow's low costs
    `budget` of capital, a short one so that a rise to the `tau` quantile of the high does. A good forecast keeps the
    breach rate at 1 - tau in every market and, among calibrated forecasts, the sharper one allows more exposure on
    average for the same risk. Exposure is the notional per unit of capital."""
    if "roll_or_error" in pred:
        pred = pred[~pred["roll_or_error"].astype(bool)]
    s = pred["sigma"].to_numpy(float)
    rows = []
    for m in models:
        for direction, target in (("long", "down"), ("short", "up")):
            move = np.abs(np.expm1((-1 if target == "down" else 1) * s * pred[f"{m}:{target}:{tau}"].to_numpy(float)))
            exposure = budget / np.maximum(move, 1e-6)
            breach = pred[target].to_numpy(float) > pred[f"{m}:{target}:{tau}"].to_numpy(float)
            by_mkt = pd.Series(breach).groupby(pred["market"].to_numpy()).mean()
            rows.append({"model": m, "direction": direction, "breach_rate": float(breach.mean()), "breach_min_market": float(by_mkt.min()), "breach_max_market": float(by_mkt.max()), "mean_exposure": float(exposure.mean()), "median_exposure": float(np.median(exposure))})
    return pd.DataFrame(rows)


PERIODS = (("2010", "2016"), ("2017", "2020"), ("2021", "2026"))


def by_period(pred: pd.DataFrame, models, tau: float = 0.5, periods=PERIODS) -> pd.DataFrame:
    """Both band rules in sub-periods, to see whether a result is stable or belongs to a few years."""
    out = []
    for first, last in periods:
        part = pred[(pred["next_date"] >= f"{first}-01-01") & (pred["next_date"] <= f"{last}-12-31")]
        for side in ("fade", "breakout"):
            out.append(summary(part, models, (tau,), side).assign(period=f"{first}-{last}"))
    return pd.concat(out, ignore_index=True)


def report(pred: pd.DataFrame, feat: pd.DataFrame, models, risk_models) -> dict[str, pd.DataFrame]:
    pred = add_next_bar(pred, feat)
    bands = pd.concat([summary(pred, models, side=side) for side in ("fade", "breakout")], ignore_index=True)
    return {"econ_bands.csv": bands, "econ_bands_by_period.csv": by_period(pred, models), "econ_risk_budget.csv": risk_budget(pred, risk_models)}
