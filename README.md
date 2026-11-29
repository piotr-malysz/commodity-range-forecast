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
| `har_quantile_base` | linear quantile regression on range features (HAR-style averages over 1, 5 and 22 days, the volatility regime against its 1-year level, today's return, gap, high, low and close location, and the number of calendar days to the next session) |
| `har_quantile` | the same plus scheduled-event flags for the next session (see below) |
| `torch_mlp_base` | PyTorch MLP on the range features plus a learned embedding per market; two seeds |
| `torch_mlp` | the same plus the event flags |
| `torch_gru` | the MLP with event flags plus a GRU over the last 40 days of normalized open, high, low and close moves |

### Scheduled events

The range of a session is larger when news is scheduled for it. Four flags mark whether the next session contains:

| flag | markets | dates |
|---|---|---|
| `event_eia` | oil markets: the EIA Weekly Petroleum Status Report. Natural gas: the EIA Weekly Natural Gas Storage Report | Rule-based. Petroleum report on Wednesday, moved to Thursday when a federal holiday falls on Monday to Wednesday of that week. The rule reproduces every 2025 holiday date in the EIA schedule. Gas storage on Thursday from May 2002, moved to Wednesday when Thursday is a holiday |
| `event_opec` | oil markets | 148 OPEC announcement days 1990-2025 from Känzig (2021, AER), [oil supply news vintage 2025M12](https://github.com/dkaenzig/oilsupplynews). Weekend announcements count for the next session |
| `event_fomc` | all | scheduled FOMC statement days 2000-2026, from the Federal Reserve calendar, a register of FOMC decisions and [statement release times](https://github.com/gauthiersr/Data). Unscheduled meetings are excluded because they are not known the day before |
| `event_nfp` | all | US Employment Situation release days 2000-2026 from the BLS archive and schedule |

The dates are stored in `rangecast/eventdata/*.csv` with their sources. Every flag refers to a date that is published in
advance, so the forecast uses no information from the future. Future OPEC meetings are not in the file: add their
dates to `opec.csv` to use the flag live.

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
| unscaled | 0.3751 | | -17.2% | -12.6 | 90.6% | 0.3878 | -14.2 |
| empirical (volatility-scaled) | 0.3200 | 14.7% | | -7.5 | 90.5% | 0.3443 | -6.2 |
| HAR quantile regression, no events | 0.3137 | 16.4% | 2.0% | -2.1 | 90.3% | 0.3388 | -1.1 |
| **HAR quantile regression + events** | **0.3131** | **16.5%** | **2.2%** | | 90.4% | **0.3384** | |
| PyTorch MLP, no events | 0.3146 | 16.1% | 1.7% | -3.1 | 91.9% | 0.3403 | -2.4 |
| PyTorch MLP + events | 0.3135 | 16.4% | 2.0% | -0.9 | 91.8% | 0.3390 | -0.8 |
| PyTorch GRU + events | 0.3137 | 16.4% | 2.0% | -1.1 | 91.2% | 0.3390 | -0.6 |

Pinball loss for tomorrow's high on the days with a scheduled event:

| next session | days | volatility-scaled | HAR, no events | HAR + events | MLP, no events | MLP + events | GRU + events |
|---|---|---|---|---|---|---|---|
| OPEC announcement | 216 | 0.552 | 0.526 | **0.510** | 0.536 | 0.524 | 0.539 |
| FOMC statement | 706 | 0.339 | 0.337 | 0.333 | 0.337 | 0.333 | **0.329** |
| US employment report | 1,068 | 0.303 | 0.296 | 0.295 | 0.295 | 0.294 | **0.294** |
| EIA report | 3,775 | 0.367 | 0.360 | **0.359** | 0.361 | **0.359** | **0.359** |
| none | 16,897 | 0.310 | 0.304 | **0.303** | 0.305 | 0.304 | 0.304 |

| median forecast | median error, high | mean error, high | median error, low |
|---|---|---|---|
| tomorrow's high = today's close | 1.09% | 1.58% | 1.07% |
| unscaled | 0.77% | 1.16% | 0.80% |
| HAR quantile regression + events | 0.65% | 1.03% | 0.69% |
| PyTorch MLP + events | 0.65% | 1.04% | 0.70% |

![WTI forecasts, first half of 2024](results/example_cl.png)

- **Most of the skill comes from the current volatility.** Scaling by `sigma_t` alone cuts the pinball loss by 15%
  for the high and 11% for the low. Everything else (recent range dynamics, gaps, close location, a neural network)
  adds about 2% more.
- **Scheduled events help, mostly where the news is large.** Adding the event flags improves the quantile regression
  significantly for the high (DM t = 2.1) and the MLP for both the high and the low. The gain is 3% of the pinball
  loss on OPEC days (2% for the MLP) and 1-1.4% on FOMC days, but only 0.2-0.4% on EIA and employment-report days,
  which are frequent and already priced into the normal range. On OPEC days the upside move averages about 1.0
  volatility units instead of 0.74.
- **The neural networks still do not beat a linear quantile regression.** With events the MLP and the GRU close most
  of the gap (DM t between -0.6 and -1.1, no longer significant), and the GRU has the lowest loss on FOMC and
  employment-report days. By market the networks are significantly better for gold (t = 2.0 to 2.6) and for the low of
  natural gas (t = 1.8 to 1.9), and worse for Brent. With six markets and about 33,000 training days there is too
  little data for a network to find structure that a linear model on good features misses.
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
rangecast predict CL NG GC                        # quantiles of tomorrow's high and low after the last available day, with scheduled events
rangecast predict --model torch_gru CL
rangecast --csv my_wheat.csv --csv-market ZW predict ZW
rangecast evaluate                                # walk-forward 2010-2026, about 10 minutes on 2 CPU cores
pytest
```

`predict` trains the chosen model on all available history and prints, for each market, the last date, the next
session and the events scheduled for it, the close, current volatility and the seven quantiles of tomorrow's high and
low in price units. The public energy data end in June 2024,
so for live use pass a current file with `--csv`.

Tested with Python 3.13, numpy 2.5, pandas 3.0, statsmodels 0.15, torch 2.15 (CPU), matplotlib 3.11.

## Limitations

- Six markets, five of them energy. Grains, softs, livestock and base metals behave differently (daily limits,
  report days, seasonality) and need their own data.
- The energy series are unadjusted front-month prices from Yahoo Finance, so roll days create artificial gaps. They
  are excluded with a gap filter, which can also remove a few genuine large gaps.
- Daily bars only. The high and low of a session depend on its trading hours; electronic and pit sessions differ
  across the sample.
- Event flags are on or off. Their size (an OPEC surprise, a payroll miss) is not known in advance and is not used,
  and the EIA dates follow a holiday rule rather than an archive of actual release days.
- USDA reports (WASDE, crop progress) matter for grains and softs but are not used, because no grain OHLC data are
  included.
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
- Känzig D. (2021), The macroeconomic effects of oil supply news: evidence from OPEC announcements, American Economic
  Review 111(4).
- Andersen T., Bollerslev T., Diebold F., Vega C. (2003), Micro effects of macro announcements: real-time price
  discovery in foreign exchange, American Economic Review 93(1).
- Bjursell J., Gentle J., Wang G. (2015), Inventory announcements, jump dynamics, volatility and trading volume in
  U.S. energy futures markets, Energy Economics 48.
