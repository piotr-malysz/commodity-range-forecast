from __future__ import annotations

import numpy as np
import pandas as pd

from .calendars import EVENTS
from .calibrate import apply_offsets
from .evaluate import make
from .features import TAUS, usable
from .models import Ensemble, TorchModel


def forecast(feat: pd.DataFrame, model: str = "har_quantile", markets: list[str] | None = None, offsets: pd.DataFrame | None = None) -> pd.DataFrame:
    """Quantiles of tomorrow's high and low after the last day of every market. With `offsets` (from
    `calibration_offsets.csv`), each market's quantiles are shifted by its recalibration offsets; markets without
    offsets are left as they are. The offsets describe the walk-forward models up to their last outcome, so they
    are most relevant when the data end close to that date."""
    train = feat[usable(feat)]
    latest = feat[usable(feat, need_target=False)].groupby("market").tail(1)
    if markets:
        latest = latest[latest.market.isin(markets)]
    m = make(model)
    pred = m.fit(train, feat).predict(latest, feat) if isinstance(m, (TorchModel, Ensemble)) else m.fit(train).predict(latest)
    calibrated = set()
    if offsets is not None:
        pred = apply_offsets(pred, latest["market"].tolist(), offsets, model)
        calibrated = set(offsets.loc[offsets.model == model, "market"])
    rows = []
    for k, (_, r) in enumerate(latest.iterrows()):
        row = {"market": r.market, "last_date": r.date.date(), "next_session": r.next_date.date(), "close": r.close, "sigma_pct": 100 * r.sigma}
        if offsets is not None:
            row["calibrated"] = r.market in calibrated
        row["events_next_session"] = ",".join(e.replace("event_", "") for e in EVENTS if r[e] > 0) or "none"
        for tau in TAUS:
            row[f"high_q{int(tau * 100):02d}"] = r.close * np.exp(r.sigma * pred["up"][k, TAUS.index(tau)])
        for tau in TAUS:
            row[f"low_q{int(tau * 100):02d}"] = r.close * np.exp(-r.sigma * pred["down"][k, TAUS.index(tau)])
        rows.append(row)
    return pd.DataFrame(rows)


