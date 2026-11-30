# Commodity range forecast

Quantile forecasts of tomorrow's high and low for commodity futures, and PyTorch models that read the news. Given
today's close, the price model returns the distribution of tomorrow's high and low, for example "the high will be
below 83.54 with 90% probability and above 81.69 with 90% probability", instead of a single number. The news models
read Reuters commodity headlines, MarketWatch gold headlines and FOMC statements and minutes, and adjust that
forecast and the probability that the price rises.

The project started as an idea for a language model that, given a commodity and a price, would name the probable
high. A language model is the wrong tool for the numbers: it reads them as text fragments, needs far more data than
exists, and returns a single guess without its uncertainty. The task is conditional distribution forecasting, so the
price layer compares small, purpose-built models, from a volatility-scaled benchmark and a linear quantile
regression up to neural networks. Text is where a language model belongs, so the news layer uses it on top of the
price forecast and tests honestly whether it adds anything.

| layer | input | output |
|---|---|---|
| price model | daily OHLC, scheduled-event calendar | 5-95% quantiles of tomorrow's high and low |
| headline tagger | one headline | commodity, event type, direction for the price, magnitude: a PyTorch transformer distilled from LLM labels |
| news model | headlines or Fed text known at the close (or before the next open), tagger output | shifted and rescaled quantiles, probability of a higher close |

**Headline results.** The price model beats a volatility-scaled benchmark by 2% and the naive "high = close" by 40%
in median error. Pooled across markets it is calibrated on average but not market by market: its 90% interval for
the high holds 86.7% of Brent outcomes and 92.9% of heating oil outcomes. An online recalibration per market brings
every market to 89-92%, cuts the rejected tail backtests from 14 to 4 of 24 and lowers the loss of every model it
is applied to (DM t from 2.2 to 5.3). Headlines known at the close do not improve tomorrow's forecast: markets have already priced them.
Headlines published overnight, before the next session opens, do, but only because many of them report the
overnight price move itself ("oil rises in Asian trade"). A small transformer distilled from an LLM tags every
headline; its daily tags improve the range forecast by 1.0% (Diebold-Mariano t = 3.3) and predict the direction of
the next close 55.1% of the time (AUC 0.58, t = 5.0 against the same network without text). Split by tag, the whole
gain comes from the reports of price moves (55.3%, t = 5.4); the tags for actual news (supply, OPEC, inventories,
demand, macro, geopolitics, forecasts) add nothing (50.5%, t = -1.0). Once the gap to the next open is a price
feature, the text adds no range skill and only a small direction gain, again from move reports. FOMC text adds
nothing to the range and at most a weak five-day directional signal.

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
| `*_cal` | `har_quantile`, `torch_mlp` or `torch_gru`, recalibrated online per market (see [Calibration by market](#calibration-by-market)) |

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
- Tail backtests of the 5% and 95% quantiles of the high and the low in every market: Kupiec (1995) for the rate of
  exceedances, Christoffersen (1998) for their independence, and the dynamic quantile test of Engle and Manganelli
  (2004), which asks whether exceedances can be predicted from their own four lags and the forecast itself.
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
10 volatility units, typically a contract roll in an unadjusted series, are excluded from training; scores with those
days included are in `results/scores_including_gap_days.csv`. In the current data no day exceeds the threshold, so the
two sets of scores are identical.

Text sources:

| text | source | sample | timing |
|---|---|---|---|
| Reuters headlines about oil, natural gas and gold | [mike0sv/Reuters-full-data-set](https://github.com/mike0sv/Reuters-full-data-set), 8.5 million Reuters titles with timestamps, pinned commit | 142,606 commodity headlines, January 2007 to August 2016 | minute timestamps |
| MarketWatch gold headlines | dated MarketWatch gold headlines, period and format as in the gold headline set of Sinha and Khandait (2021), mirrored in [sm-aparna/Gold-Price-Prediction-using-Natural-Language-Processing](https://github.com/sm-aparna/Gold-Price-Prediction-using-Natural-Language-Processing) | 6,274 headlines, 2000 to January 2019 | date only |
| FOMC statements and minutes | [vtasca/fed-statement-scraping](https://github.com/vtasca/fed-statement-scraping), from federalreserve.gov | 227 statements and 245 minutes, 2000 to October 2026 | release date |
| word vectors | GloVe 100d, Wikipedia and Gigaword (Pennington et al. 2014, PDDL), [gensim-data release](https://github.com/RaRe-Technologies/gensim-data) | 400,000 words | |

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
| HAR + events, recalibrated | 0.3125 | 16.7% | 2.3% | 2.9 | 90.6% | 0.3383 | 0.7 |
| **MLP + events, recalibrated** | **0.3123** | **16.7%** | **2.4%** | 1.7 | 90.7% | **0.3382** | 0.4 |
| GRU + events, recalibrated | 0.3129 | 16.6% | 2.2% | 0.4 | 90.6% | 0.3385 | -0.0 |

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

### Calibration by market

The models are fitted on all six markets together, which is what makes them stable, but a quantile that is right on
average can be too wide in one market and too narrow in another. Across the twelve market-target pairs the 90%
interval of the HAR model holds between 85.6% (the low of Brent) and 92.9% (the high of heating oil) of outcomes,
and the Kupiec test rejects the 5% or 95% quantile in 14 of the 24 tails.

The recalibration (`rangecast/calibrate.py`) shifts every quantile of every market and target by an offset that is
updated after each outcome, as in adaptive conformal inference (Gibbs and Candès 2021) and quantile tracking
(Angelopoulos, Candès and Tibshirani 2023):

```
offset <- offset + gamma * (tau - 1{outcome <= adjusted quantile})
```

The step `gamma` is not tuned on the test years. Six trackers run side by side (`gamma` = 0, 0.001, 0.0025, 0.005,
0.01, 0.02), and every day the forecast comes from the one with the lowest discounted pinball loss (factor 0.999)
on the days before, so `gamma` = 0, no change, is always an option. Every adjusted forecast uses only outcomes known
when it was made.

![Coverage of the 90% interval by market](results/coverage_by_market.png)

| model | Kupiec rejects | Christoffersen rejects | DQ rejects |
|---|---|---|---|
| volatility-scaled benchmark | 14 | 11 | 21 |
| HAR + events | 14 | 3 | 16 |
| HAR + events, recalibrated | **4** | 3 | **12** |
| MLP + events | 13 | 0 | 14 |
| MLP + events, recalibrated | **5** | 1 | **11** |
| GRU + events | 11 | 1 | 17 |
| GRU + events, recalibrated | **6** | 3 | **12** |

Rejections at the 5% level out of 24 tails (six markets, high and low, 5% and 95% quantiles).

- **Coverage becomes right in every market.** After recalibration the 90% interval holds 89.2% to 91.6% of outcomes in
  each market and target. Brent, whose intervals were too narrow, gains the most; crude and heating oil, whose
  intervals were too wide, get narrower ones.
- **The loss falls for every model.** For the high and the low together the gain is 0.12% for the HAR model (DM t =
  2.2 against the same model without recalibration), 0.31% for the MLP (t = 5.3) and 0.20% for the GRU (t = 3.5).
  The recalibrated MLP has the lowest loss of all models; against the HAR reference the difference is not
  significant (t = 1.7 for the high, 0.4 for the low).
- **The result does not depend on the step.** With any fixed step between 0.001 and 0.01 the loss is within 0.0003
  of the online choice; `results/calibration_sensitivity.csv` lists all of them.
- **What recalibration cannot fix.** A shift moves the level of a quantile but not its dynamics. The dynamic
  quantile test still rejects in 12 of the 24 tails, nine of them the inner 5% quantile of the high or of the low.
  That quantile is crossed on the days when the whole next session trades on one side of the close (98% of the
  exceedances for the high, more than 99% for the low): the market gaps and never returns to the previous close.
  When this happens can be predicted from the forecast and the past exceedances, so the shape of the distribution
  around gaps is a model problem, not a calibration problem.

`rangecast predict --calibrated` applies the last offsets of each market from the walk-forward
(`results/calibration_offsets.csv`) to the live forecast. They describe the models up to the last outcome in the
data, June 2024 for the energy markets, so with a current `--csv` file they should be refreshed with
`rangecast evaluate`.

The full tables, including results by market and every tail backtest, are in `results/`.

## News model

### Text

Reuters titles are filtered with keyword lists into three topics: oil (crude, Brent, WTI, OPEC, gasoline, diesel,
refineries), natural gas (natural gas, LNG, storage) and gold (gold, bullion, precious metals). Press releases,
mining-company announcements, sports results ("wins gold") and other false matches (crude steel, palm oil) are
removed, and exact repeats within a day are dropped. The pickled daily files of the archive are read with an
unpickler that refuses every Python object except lists, dicts and strings.

Each trading day gets one document per topic. Two windows are compared:

| window | headlines used for the forecast made for day `t+1` | known at |
|---|---|---|
| `close` | after the settlement of day `t-1` up to the settlement of day `t` (14:30 New York for energy, 13:30 for gold) | the close of day `t`, together with the prices |
| `preopen` | after the settlement of day `t` up to 08:00 New York on day `t+1` | before the next pit session; overnight electronic trading has already started |

The `close` window answers the question of the project: does the news add anything to a forecast made at the close?
The `preopen` window is a check that the model can read news at all, since overnight headlines describe moves the
daily bars at the close do not contain yet. MarketWatch headlines have only a date, so they are used from the next
trading day on. FOMC documents are matched to the first trading day on or after their release.

Oil headlines are shared by WTI, Brent, heating oil and gasoline, gas headlines go to natural gas and gold headlines
to gold. This gives 9,829 market-days with news in the Reuters test years 2010-2016, 1,265 MarketWatch gold days in
2010-2019 and 1,448 FOMC market-days in 2010-2026.

### Model

The news model does not forecast the range from scratch. It adjusts the HAR quantile regression + events forecast
for that day:

```
q_tau = median + shift + exp(log_scale) * (q_tau_base - median)
```

separately for the high and the low, plus a logit for the sign of the next close-to-close return. `shift`,
`log_scale` and the logit come from a small PyTorch network (32 hidden units, dropout, AdamW with weight decay 0.1)
that sees the market, five price features (today's range, regime, return, high and low) and a text representation.
The output layer starts at zero, so an untrained model returns the base forecast exactly and keeps the quantiles
ordered. Each model is an average of three seeds and stops early on the last 20% of its training window. The loss is
the pinball loss plus 0.2 times the cross-entropy of the direction.

| model | text representation |
|---|---|
| `base` | none: HAR quantile regression + events; direction = share of up moves in the training window |
| `adjust_no_text` | none: the network with market and price features only, the control for what the network adds without text |
| `text_novelty` | how much the document changed against the previous one of the same kind (1 - bigram Jaccard), its length |
| `text_tone` | net tone of the headlines (share of rises minus falls from a list of price-movement words), the share of headlines with each, length |
| `text_tfidf` | TF-IDF of words and bigrams fitted on the training documents, reduced to 16 dimensions with SVD |
| `text_attention` | headline or sentence vectors (mean GloVe) pooled by a learned attention over up to 128 headlines or 400 sentences |
| `text_llm` | 14 daily features from the LLM-distilled headline tagger (below); headline sources only |
| `text_llm_news` | the tagger features without the two that describe reports of price moves (`move_tone`, `move_share`) |
| `text_llm_moves` | only `relevance`, `move_tone` and `move_share`: what the headlines say about price moves |

The walk-forward is the same as for the price model: refit every two years from 2010, the base model on all days
before the test block, the news models on all earlier days with text. Direction tests are Diebold-Mariano statistics
on the daily sum of log-loss differences across markets (Newey-West with `horizon + 1` lags).

### LLM headline tagger

Averaged word vectors cannot tell "oil falls despite OPEC cut" from "OPEC cut lifts oil", and the price data are too
small for a network to learn reading on its own. The tagger moves the reading to a language model and keeps the
numbers in the forecasting models:

1. **Teacher.** A large language model, acting as annotator, tagged 1,400 Reuters headlines,
   a random sample stratified by topic and year, shown in random order and without dates. Each headline gets four
   labels: the commodity it is about (oil, gas, gold or none), the event type (supply, OPEC policy, inventories,
   demand, macro, geopolitics, forecast or fund view, report of a price move, company and other), the direction for
   the price (+, 0, -) and the magnitude (0-3). The prompt is `llm.PROMPT`; the labels are in
   `rangecast/llmdata/teacher_labels.csv`, keyed by a hash of the title so the Reuters text is not redistributed.
2. **Student.** A two-layer transformer encoder in PyTorch (width 64, 4 heads, frozen GloVe input, about 78,000
   trainable parameters, three seeds) learns the four labels and tags all 142,606 headlines; training and tagging take a few minutes on a CPU.
3. **Daily features.** For day `d`, topic `g` and headline probabilities `p`:

```
w_i        = P_i(commodity = g)
news_tone  = mean_i  w_i * P_i(news event) * (P_i(+) - P_i(-))
move_tone  = mean_i  w_i * P_i(price report) * (P_i(+) - P_i(-))
intensity  = mean_i  w_i * E_i[magnitude]
event_e    = mean_i  w_i * P_i(event = e)          for supply, OPEC, inventories, demand, macro, geopolitics, forecasts
surprise   = news_tone - EWMA_20(news_tone of earlier days)
```

plus relevance, the shares of news and of price reports and the number of headlines: 14 numbers per day, which go
into the same adjuster as `text_llm`.

Five-fold cross-validation of the student against the teacher labels:

| model | commodity | event | direction | magnitude |
|---|---|---|---|---|
| student (transformer) | **91.3%** (macro F1 0.86) | **80.3%** (0.55) | **75.1%** (0.66) | **77.6%** (0.52) |
| keyword rules (topic lists, up and down words) | 88.7% (0.69) | | 69.9% (0.62) | |
| most frequent class | 47.8% | 49.5% | 59.3% | 57.3% |

`rangecast llm-label` repeats the teacher step with any local model behind an OpenAI-compatible endpoint (llama.cpp,
Ollama, vLLM), so the labels can be checked or replaced with an open model.

### Results

Reuters headlines, 2010-2016, 9,829 market-days (pinball loss in % of price; t is the Diebold-Mariano statistic of
the pinball loss against `base`; direction t is against `adjust_no_text`):

| window | model | pinball, high | pinball, low | skill vs base | t | direction accuracy | AUC | direction t vs no text |
|---|---|---|---|---|---|---|---|---|
| close | base | 0.2804 | 0.2961 | | | 49.5% | 0.518 | |
| close | adjust_no_text | 0.2797 | 0.2955 | 0.21% | 2.4 | 50.5% | 0.505 | |
| close | text_tone | 0.2797 | 0.2957 | 0.18% | 1.9 | 50.7% | 0.503 | -0.2 |
| close | text_tfidf | 0.2801 | 0.2957 | 0.12% | 2.0 | 49.5% | 0.496 | -0.1 |
| close | text_attention | 0.2798 | 0.2955 | 0.21% | 2.6 | 50.7% | 0.505 | 0.1 |
| close | text_llm | 0.2804 | 0.2961 | 0.00% | 0.0 | 50.6% | 0.503 | 0.0 |
| preopen | base | 0.2795 | 0.2960 | | | 49.4% | 0.522 | |
| preopen | adjust_no_text | 0.2788 | 0.2953 | 0.24% | 2.7 | 50.4% | 0.509 | |
| preopen | text_tone | 0.2787 | 0.2936 | 0.55% | 1.7 | 54.6% | 0.564 | 4.4 |
| preopen | text_tfidf | 0.2795 | 0.2957 | 0.06% | 0.4 | 52.3% | 0.535 | 2.6 |
| preopen | text_attention | 0.2806 | 0.2960 | -0.19% | -1.0 | 50.8% | 0.502 | -2.3 |
| preopen | **text_llm** | **0.2776** | **0.2921** | **1.01%** | **3.3** | **55.1%** | **0.576** | **5.0** |
| preopen | text_llm, tags shuffled across days | | | 0.11% | 1.2 | 50.0% | 0.503 | 0.1 |
| preopen | text_llm_news (news tags only) | 0.2795 | 0.2958 | 0.03% | 0.3 | 50.5% | 0.505 | -1.0 |
| preopen | text_llm_moves (price-move tags only) | 0.2776 | 0.2918 | 1.06% | 3.8 | 55.3% | 0.580 | 5.4 |
| preopen | text_llm, tagger retrained per block on earlier labels | | | 0.16% | 0.7 | 52.6% | 0.536 | 1.5 |
| preopen | text_llm, tagger per block on as many labels from all years | | | 0.17% | 0.6 | 53.4% | 0.555 | 2.6 |

With the gap to the next open (in volatility units) added to the price features of every adjuster
(`--control-open`), the control without text already reaches 18.4% skill against the base and 60.1% direction
accuracy. On top of it the text models do not improve the range (`text_llm` 18.1%, `text_llm_moves` 18.7%) and add
little to the direction: 61.2% for `text_llm` (t = 2.5), 61.3% for `text_llm_moves` (t = 4.1) and 60.2% for
`text_llm_news` (t = -1.4). The open of a daily bar is the start of the session, so for electronically traded futures
it captures only part of the move that the headlines up to 08:00 report.

Other text:

| text | model | skill vs base | t | direction log loss | direction t vs no text |
|---|---|---|---|---|---|
| MarketWatch gold, 2010-2019 | adjust_no_text | -0.03% | -0.2 | 0.6923 | |
| | text_attention | -0.18% | -0.9 | 0.6918 | 0.3 |
| | text_llm | -0.53% | -2.4 | 0.6918 | 0.4 |
| FOMC, next session | adjust_no_text | -2.5% | -1.5 | 0.6938 | |
| | best text model (TF-IDF) | -0.2% | -1.4 | 0.6936 | 0.1 |
| FOMC, five sessions | text_attention | | | 0.6920 | 2.2 |

- **News known at the close is already in the price.** With 142,000 Reuters headlines no text representation
  improves tomorrow's range or direction beyond the same network without text (direction t between -0.2 and 0.2).
  The small gain of all adjusters over the base (0.2%) comes from the network and the price features, not from the
  text. The same holds for MarketWatch gold headlines and for FOMC statements and minutes, where the small sample
  (about 2,000 event rows) even makes the network worse than the linear base.
- **Overnight headlines help because they report the overnight move.** Headlines published between the settlement
  and 08:00 the next morning predict the direction of the next close: the tone model is right 54.6% of the time, with
  t = 4.4 against the control and positive in all six markets (t from 1.7 for gasoline to 3.9 for Brent). The target
  starts at the previous close, so the overnight move is part of it, and the split of the tagger features shows where
  the signal comes from: the tags for reports of price moves carry all of it, the tags for news none. The pipeline
  reads the text correctly, but what it reads is mostly prices already moving, not news the market has not priced.
- **Reading should be learned from text, not from prices.** The attention network over GloVe headline vectors has to
  learn reading from about 4,000 to 13,000 market-days and overfits (direction t = -2.3 in the overnight window). The
  tagger learns reading from labeled headlines instead and passes 14 numbers per day to the price model. With all
  1,400 labels it is the best text model overnight: 1.0% better range forecasts than the base (twice the gain of the tone model, t = 1.7 for
  the difference), the best direction forecast (t = 1.4 against the tone model) and gains in every market, from 0.4%
  for gasoline to 1.4% for Brent, with direction accuracy between 52.9% (natural gas) and 56.7% (gold). The 90%
  interval for the high becomes slightly too narrow (87.2% coverage).
- **No sign of a leak through the labels, but the gain needs all 1,400 of them.** The teacher knows market history and
  could in principle tag a headline with hindsight. Shuffling the daily tags across days removes the gain (direction
  50.0%, t = 0.1), but that test cannot separate a leak from real information, since both are tied to the day. The
  direct test retrains the tagger for each test block on the labels of earlier headlines only (284 to 1,338 labels):
  the gain falls to 0.16% and 52.6%. A tagger trained per block on the same number of labels drawn from all years,
  test years included, does no better (0.17%, 53.4%), so the drop comes from the smaller label sets, not from
  hindsight in the labels of the test years. At the close the tags add nothing, as every other text model.
- **The tagger does not transfer to other sources.** On MarketWatch gold headlines, written in a different style and
  delayed by a day, it makes the range forecast worse (-0.5%, t = -2.4).
- **FOMC text gives at most a weak five-day signal.** Over the five sessions after a release the attention model has
  a lower direction log loss than the control (t = 2.2), but its accuracy is 50% and it is one of many comparisons,
  so it is a lead, not a usable signal. Over five sessions after Reuters headlines no text model beats the base.

Results by market and by text type, the five-day runs and all direction tests are in `results/text_*`.

## Usage

```bash
pip install -e .                                  # or pip install -r requirements-lock.txt
rangecast download
rangecast predict CL NG GC                        # quantiles of tomorrow's high and low after the last available day, with scheduled events
rangecast predict --model torch_gru CL
rangecast predict --calibrated CL NG GC          # with the per-market offsets from the last evaluate
rangecast --csv my_wheat.csv --csv-market ZW predict ZW
rangecast evaluate                                # walk-forward 2010-2026, about 10 minutes on 2 CPU cores
rangecast calibrate                               # recalibration, tail backtests and scores from stored predictions, seconds
git clone https://github.com/mike0sv/Reuters-full-data-set reuters   # 2.3 GB, then: git -C reuters checkout f364f74
rangecast news-build --reuters-dir reuters        # filters 142,606 commodity headlines into data/, about 3 minutes
rangecast text-evaluate --text reuters            # news known at the close, about 10 minutes
rangecast text-evaluate --text reuters --window preopen
rangecast llm-train                               # cross-validates the headline tagger, prints sample tags
rangecast llm-label --model qwen2.5:7b --n 1400   # optional: new teacher labels from a local LLM endpoint
rangecast text-evaluate --text reuters --window preopen --placebo
rangecast text-evaluate --text reuters --window preopen --control-open          # gap to the next open as a price feature
rangecast text-evaluate --text reuters --window preopen --tagger-walk-forward   # tagger per block on earlier labels only
rangecast text-evaluate --text reuters --window preopen --tagger-size-control   # same label counts, drawn from all years
rangecast text-evaluate --text marketwatch        # downloads the gold headlines
rangecast text-evaluate --text fomc               # Fed statements and minutes
rangecast text-evaluate --text fomc --horizon 5   # direction over the next five sessions
pytest
```

`predict` trains the chosen model on all available history and prints, for each market, the last date, the next
session and the events scheduled for it, the close, current volatility and the seven quantiles of tomorrow's high and
low in price units. The public energy data end in June 2024,
so for live use pass a current file with `--csv`.

Tested with Python 3.13, numpy 2.5, pandas 3.0, statsmodels 0.15, torch 2.15 (CPU), scikit-learn 1.9, matplotlib 3.11. The news models download about 130 MB (GloVe vectors, FOMC and MarketWatch texts) on their first run; the Reuters
archive is cloned once with git, which verifies it against the pinned commit.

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
- The Reuters archive ends in August 2016 and covers only titles, not article bodies. Open archives of later
  commodity news with timestamps were not found; for live use the same code needs a current headline feed.
- Headline topics come from keyword lists, so some irrelevant titles remain and some relevant ones (a refinery fire
  described without the word "oil") are missed.
- The overnight window uses news after the settlement, while the base forecast uses only daily bars. A forecast made
  at 08:00 would also know the overnight price move, which the bars here do not contain. The `text_llm_news` and
  `text_llm_moves` split and the `--control-open` run show that the overnight gain is the price move reported in the
  headlines; an honest test of overnight news needs prices at 08:00, which daily bars do not have.
- The teacher labels come from one annotator model, without a second opinion, and cover 1,400 headlines from all
  years, including the test years. They describe only the text of each headline, so no price outcome enters them;
  `--tagger-walk-forward` and `--tagger-size-control` are the checks against hindsight. A second labeling run with an
  open model (`llm-label`) would measure how much the labels depend on the teacher.
- MarketWatch headlines have no time stamp and are delayed to the next day, which removes most of their value.
- The text samples are small for deep models: one document per day and market, and 472 Fed documents. Fine-tuning a
  large language model on them would overfit more than the small adjuster, so text is represented by frozen GloVe
  vectors, TF-IDF and word counts.
- OPEC statements and EIA commentary would be close to oil prices, but no archive of them with timestamps is openly
  available in a form that can be downloaded and verified.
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
- Sinha A., Khandait T. (2021), Impact of news on the commodity market: dataset and results, Advances in Information
  and Communication (FICC 2021), arXiv:2009.04202.
- Tetlock P. (2007), Giving content to investor sentiment: the role of media in the stock market, Journal of Finance
  62(3).
- Brandt M., Gao L. (2019), Macro fundamentals or geopolitical events? A textual analysis of news events for crude
  oil, Journal of Empirical Finance 51.
- Calomiris C., Çakır Melek N., Mamaysky H. (2021), Predicting the oil market, Federal Reserve Bank of Kansas City
  Research Working Paper 20-20.
- Hinton G., Vinyals O., Dean J. (2015), Distilling the knowledge in a neural network, arXiv:1503.02531.
- Vaswani A. et al. (2017), Attention is all you need, NeurIPS.
- Glasserman P., Lin C. (2023), Assessing look-ahead bias in stock return predictions generated by GPT sentiment
  analysis, arXiv:2309.17322.
- Lucca D., Trebbi F. (2009), Measuring central bank communication: an automated approach with application to FOMC
  statements, NBER Working Paper 15367.
- Hansen S., McMahon M. (2016), Shocking language: understanding the macroeconomic effects of central bank
  communication, Journal of International Economics 99.
- Gentzkow M., Kelly B., Taddy M. (2019), Text as data, Journal of Economic Literature 57(3).
- Pennington J., Socher R., Manning C. (2014), GloVe: global vectors for word representation, EMNLP.
- Bahdanau D., Cho K., Bengio Y. (2015), Neural machine translation by jointly learning to align and translate, ICLR.
- Kupiec P. (1995), Techniques for verifying the accuracy of risk measurement models, Journal of Derivatives 3(2).
- Christoffersen P. (1998), Evaluating interval forecasts, International Economic Review 39(4).
- Engle R., Manganelli S. (2004), CAViaR: conditional autoregressive value at risk by regression quantiles, Journal
  of Business and Economic Statistics 22(4).
- Gibbs I., Candès E. (2021), Adaptive conformal inference under distribution shift, NeurIPS.
- Angelopoulos A., Candès E., Tibshirani R. (2023), Conformal PID control for time series prediction, NeurIPS.
- Bjursell J., Gentle J., Wang G. (2015), Inventory announcements, jump dynamics, volatility and trading volume in
  U.S. energy futures markets, Energy Economics 48.
