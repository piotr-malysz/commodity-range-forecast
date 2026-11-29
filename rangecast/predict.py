from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import make
from .features import TAUS, usable


def forecast(feat: pd.DataFrame, model: str = "har_quantile", markets: list[str] | None = None) -> pd.DataFrame:
    train = feat[usable(feat)]
    latest = feat[usable(feat, need_target=False)].groupby("market").tail(1)
    if markets:
        latest = latest[latest.market.isin(markets)]
    m = make(model)
    pred = m.fit(train, feat).predict(latest, feat) if model.startswith("torch") else m.fit(train).predict(latest)
    rows = []
    for k, (_, r) in enumerate(latest.iterrows()):
        row = {"market": r.market, "last_date": r.date.date(), "close": r.close, "sigma_pct": 100 * r.sigma}
        for tau in TAUS:
            row[f"high_q{int(tau * 100):02d}"] = r.close * np.exp(r.sigma * pred["up"][k, TAUS.index(tau)])
        for tau in TAUS:
            row[f"low_q{int(tau * 100):02d}"] = r.close * np.exp(-r.sigma * pred["down"][k, TAUS.index(tau)])
        rows.append(row)
    return pd.DataFrame(rows)


