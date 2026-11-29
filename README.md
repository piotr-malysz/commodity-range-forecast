# Commodity range forecast

Quantile forecasts of tomorrow's high and low for commodity futures. Given today's close, the model returns the
distribution of tomorrow's high and low, for example "the high will be below 83.54 with 90% probability and above
81.69 with 90% probability", instead of a single number.

The project started as an idea for a language model that, given a commodity and a price, would name the probable
high. A language model is the wrong tool for this. It reads numbers as text fragments, needs far more data than
exists, and returns a single guess without its uncertainty. The task is conditional distribution forecasting, so this
repository compares small, purpose-built models: from a volatility-scaled benchmark and a linear quantile regression
up to neural networks in PyTorch.

## Problem

After the close of day `t` the model forecasts

```
up_t   = log(High_{t+1} / Close_t)  / sigma_t
down_t = log(Close_t / Low_{t+1}) / sigma_t
```

where `sigma_t` is an exponentially weighted average (centre of mass 20 days) of the Parkinson range variance
`log(High / Low)^2 / (4 log 2)` up to and including day `t`. Forecasting in volatility units makes markets and periods
comparable. The forecast is turned back into prices with `High = Close * exp(sigma * q_up)` and
`Low = Close * exp(-sigma * q_down)`.

Every model returns the 5, 10, 25, 50, 75, 90 and 95% quantiles of both targets.

| model | description |
|---|---|
| `unscaled` | historical quantiles of `log(High / Close)`, ignoring the current volatility |
| `empirical` | historical quantiles in volatility units, scaled by today's `sigma_t` |
| `har_quantile` | linear quantile regression on range features (HAR-style averages over 1, 5 and 22 days, the volatility regime against its 1-year level, today's return, gap, high, low and close location, and the number of calendar days to the next session) |
| `torch_mlp` | PyTorch MLP on the same features plus a learned embedding per market; two seeds |
| `torch_gru` | the same with a GRU over the last 40 days of normalized open, high, low and close moves |

The neural networks output all quantiles at once. Monotonicity is built in (the first quantile plus cumulative
softplus increments), they are trained with the pinball loss and AdamW, and they stop early on the last 15% of each
training window.

## Evaluation

- Walk-forward: models are refitted every two years on all earlier data and forecast the following two years,
  2010 to 2026. No forecast uses data from its own test period.
- Pinball loss averaged over the seven quantiles, in percent of price. Skill is the reduction of that loss relative
  to a benchmark.
- Coverage of the 80% and 90% intervals.
- Diebold-Mariano statistics against `har_quantile` on the daily sum of losses across markets (Newey-West, 5 lags).
  Negative values mean the model is worse than `har_quantile`.
- Error of the median forecast in percent of price, compared with the naive forecast "tomorrow's high equals today's
  close".

## Data

| market | source | sample |
|---|---|---|
| WTI crude (CL), Brent (BZ), heating oil (HO), RBOB gasoline (RB), natural gas (NG) | Yahoo Finance front-month OHLC as published in the Kaggle "Oil, Gas & Other Fuels Futures Data" set, mirrored in [Ilnaroka2605/energy-analytics-dashboard](https://github.com/Ilnaroka2605/energy-analytics-dashboard) | 2000 to June 2024 |
| gold (GC) | Bloomberg generic first contract, back-adjusted, from [ArturSepp/TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems) | 2000 to July 2026 |

Files are downloaded at run time from pinned commits and verified with SHA-256; they are not redistributed here.
Bars with inconsistent prices (high below open or close, low above them; 130 rows, mostly Brent and natural gas) and
zero-range bars (214 rows, mostly stale Brent and gasoline prints) are removed. Days whose next open gaps by more than
10 volatility units, typically a contract roll in an unadjusted series, are excluded from training and scoring.

Your own data can be added with `--csv` (columns `date, open, high, low, close`, optionally `market`).

## Results

22,162 forecast days across six markets, 2010-2026.

| model | pinball, high (% of price) | skill vs unscaled | skill vs empirical | DM t vs HAR | 90% coverage | pinball, low | DM t vs HAR |
|---|---|---|---|---|---|---|---|
| unscaled | 0.375 | | -17.2% | -12.5 | 90.6% | 0.388 | -14.2 |
| empirical (volatility-scaled) | 0.320 | 14.7% | | -7.2 | 90.5% | 0.344 | -6.0 |
| **HAR quantile regression** | **0.314** | **16.4%** | **2.0%** | | 90.3% | **0.339** | |
| PyTorch MLP | 0.315 | 16.1% | 1.7% | -2.3 | 91.9% | 0.340 | -2.0 |
| PyTorch GRU | 0.314 | 16.2% | 1.8% | -1.1 | 91.3% | 0.340 | -1.2 |

| median forecast | median error, high | mean error, high | median error, low |
|---|---|---|---|
| tomorrow's high = today's close | 1.09% | 1.58% | 1.07% |
| unscaled | 0.77% | 1.16% | 0.80% |
| HAR quantile regression | 0.65% | 1.04% | 0.69% |
| PyTorch MLP | 0.65% | 1.04% | 0.70% |

![WTI forecasts, first half of 2024](results/example_cl.png)

- **Most of the skill comes from the current volatility.** Scaling by `sigma_t` alone cuts the pinball loss by 15%
  for the high and 11% for the low. Everything else (recent range dynamics, gaps, close location, a neural network)
  adds about 2% more.
- **The neural networks do not beat a linear quantile regression.** Pooled across markets the MLP and the GRU are
  slightly worse than `har_quantile` (DM t between -1.1 and -2.3). By market they are significantly better for gold
  (t = 2.2 to 3.4) and for the low of natural gas (t = 1.6 to 2.2), and worse or equal elsewhere. With six markets
  and about 33,000 training days there is too little data for a network to find structure that a linear model on
  good features misses.
- **All volatility-aware models are well calibrated.** The 90% intervals contain the outcome on 90-92% of days and the
  median splits outcomes close to 50/50. The unscaled benchmark is calibrated on average, but its intervals are too
  wide in calm periods and too narrow in turbulent ones, which is why its pinball loss is 15% higher.
- **Price accuracy:** the median forecast of tomorrow's high misses by 0.65% of price on a typical day (0.77% without
  volatility scaling, 1.09% for "high = today's close"). Errors are larger for natural gas (pinball about 0.50%) and
  smaller for gold (about 0.15%).

The full tables, including results by market, are in `results/`.

## Usage

```bash
pip install -e .                                  # or pip install -r requirements-lock.txt
rangecast download
rangecast predict CL NG GC                        # quantiles of tomorrow's high and low after the last available day
rangecast predict --model torch_gru CL
rangecast --csv my_wheat.csv --csv-market ZW predict ZW
rangecast evaluate                                # walk-forward 2010-2026, about 10 minutes on 2 CPU cores
pytest
```

`predict` trains the chosen model on all available history and prints, for each market, the last date, close, current
volatility and the seven quantiles of tomorrow's high and low in price units. The public energy data end in June 2024,
so for live use pass a current file with `--csv`.

Tested with Python 3.13, numpy 2.5, pandas 3.0, statsmodels 0.15, torch 2.15 (CPU), matplotlib 3.11.

## Limitations

- Six markets, five of them energy. Grains, softs, livestock and base metals behave differently (daily limits,
  report days, seasonality) and need their own data.
- The energy series are unadjusted front-month prices from Yahoo Finance, so roll days create artificial gaps. They
  are excluded with a gap filter, which can also remove a few genuine large gaps.
- Daily bars only. The high and low of a session depend on its trading hours; electronic and pit sessions differ
  across the sample.
- No scheduled events (EIA inventories, OPEC meetings, USDA reports) are used. They are the most promising extra
  features, because the volatility on those days is predictably higher.
- The forecast is for the next session after the close. A forecast made intraday, after part of the range is already
  known, is a different problem.
- Nothing here is a trading strategy, and no costs or slippage are evaluated.

## References

- Parkinson M. (1980), The extreme value method for estimating the variance of the rate of return, Journal of
  Business 53(1).
- Koenker R., Bassett G. (1978), Regression quantiles, Econometrica 46(1).
- Alizadeh S., Brandt M., Diebold F. (2002), Range-based estimation of stochastic volatility models, Journal of
  Finance 57(3).
- Corsi F. (2009), A simple approximate long-memory model of realized volatility, Journal of Financial Econometrics
  7(2).
- Chou R. (2005), Forecasting financial volatilities with extreme values: the conditional autoregressive range (CARR)
  model, Journal of Money, Credit and Banking 37(3).
- Gneiting T., Raftery A. (2007), Strictly proper scoring rules, prediction, and estimation, JASA 102.
- Diebold F., Mariano R. (1995), Comparing predictive accuracy, Journal of Business and Economic Statistics 13.
