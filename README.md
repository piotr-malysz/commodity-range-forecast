# commodity-range-forecast

Can a model give the distribution of tomorrow's high and low for a commodity future, instead of a single number, and
do news headlines or Fed text make that forecast better?

**Answer: yes for the range, no for the news.** An ensemble of a quantile regression, an MLP and boosted trees,
recalibrated per market, beats a volatility-scaled benchmark and is well calibrated in every market. It is a tool for
stops, position sizes and order planning, not a trading signal. Headlines known at the close add nothing; overnight
headlines help only because many of them report the overnight price move.

## Key results

22,162 forecast days in six markets (WTI, Brent, heating oil, RBOB, natural gas, gold), walk-forward 2010-2026.

| Measure | Result |
|---|---|
| Pinball loss, recalibrated ensemble against the volatility-scaled benchmark | 2.3-2.9 % lower |
| The same against the HAR quantile regression | 0.7 % lower (DM t = 7.8), better in every market |
| Median error of the forecast high: ensemble / "high = today's close" | 0.65 % / 1.09 % of price |
| Coverage of the 90 % interval, counted for the high and for the low separately, by market | 89.5-91.4 % |
| Days a position sized on the 95 % quantile breaches its intraday risk budget: model / fixed percentage stop | 4.1-5.6 % / 0.2 % (gold) to 12 % (natural gas) |
| Chance of a move above 3 sigma the session after one | 11.3 %, against 3.1 % on average |
| Pretrained time-series networks (Chronos-Bolt, Chronos-2, Kronos) against HAR | worse, zero-shot or fine-tuned |
| Overnight headline tags from a distilled transformer: range gain / direction of the next close | 1.0 % (DM t = 3.3) / 55.1 % right, all from reports of price moves |

The high and the low have an interval each, so the coverage is not the share of days on which the whole session
stayed in one band. Most of the skill comes from current volatility; scheduled events (OPEC, FOMC) help on the days
they happen. Resting limit orders at the forecast band fill as often as forecast but lose money. Commodities do not
fatigue: the chance of a large move is highest right after one and then decays, like aftershocks.

![WTI: forecast intervals for tomorrow's high](results/example_cl.png)

*WTI in the first half of 2024: the 50 % and 90 % intervals for tomorrow's high (HAR quantile regression) against the actual high.*

![Coverage of the 90 % interval by market](results/coverage_by_market.png)

*Share of outcomes inside the 90 % interval in each market, pooled and recalibrated per market.*

## How it was done

- **Price layer:** from volatility scaling and a HAR quantile regression with a scheduled-event calendar up to a
  PyTorch MLP and GRU, boosted trees on gap features and their equal-weight ensemble, recalibrated online per market.
- **Evaluation:** refits every two years on all earlier data; pinball loss, interval coverage, Diebold-Mariano, and
  Kupiec, Christoffersen and dynamic-quantile backtests of the tails.
- **News layer:** Reuters commodity headlines, MarketWatch gold headlines and FOMC texts; a small transformer
  distilled from LLM labels tags each headline, with placebo, open-gap and walk-forward controls.

## More

- [DETAILS.md](DETAILS.md): the problem, evaluation, data, every result (calibration, what else was tried, pretrained
  networks, the value of the forecast, the Wöhler curve), the news model, all commands, limitations and references
- `results/`: tables and figures from the stored predictions

## Data and licence

Energy futures are Yahoo Finance front-month bars from a public Kaggle set (2000 to June 2024), gold a back-adjusted
Bloomberg generic contract from Artur Sepp's [TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems)
(to July 2026); all downloaded from pinned commits, checked with SHA-256 and not redistributed. The public energy data
end in June 2024, so live use needs a current file via `--csv`. Text: Reuters headlines 2007-2016, MarketWatch gold
headlines, FOMC statements and minutes, GloVe vectors. Code: MIT.
