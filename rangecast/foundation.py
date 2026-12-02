"""Pretrained time-series networks ("foundation models") on the range task.

Two questions, both on the forecast rows of `evaluate` (results/predictions.csv.gz):

1. As forecasters: do pretrained networks beat the HAR quantile regression on the targets themselves? Chronos-Bolt
   and Chronos-2 forecast the two target series (up and down, in volatility units) zero-shot, Chronos-2 also with
   the day's price features and the event calendar as covariates and after LoRA fine-tuning on earlier blocks, and
   Kronos, pretrained on OHLCV candles, samples the next candle, whose high and low give both targets.
2. As a feature: does the Tiny Time Mixers forecast of the next session's log Parkinson variance add information to
   the HAR features, beyond plain long-memory features, and does the gain survive in the ensemble?

The networks are optional dependencies (`pip install -e .[foundation]`); Kronos is not on PyPI and is loaded from a
clone of its repository (`--kronos-dir`). All forecasts use only data known at the close of the forecast day.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .calendars import EVENTS
from .evaluate import ENSEMBLE, newey_west_t, walk_forward
from .features import EXTRA, PARKINSON, TABULAR, TARGETS, TAUS
from .models import BoostedQuantile, HarQuantile, pinball

DAY = ["ret", "gap", "close_location", "har_1"]
COVARIATES = {"chronos-2-joint": [], "chronos-2-events": ["calendar_gap", *EVENTS], "chronos-2-day": DAY,
              "chronos-2-cov": [*DAY, "calendar_gap", *EVENTS]}
MEMORY = ["har_66", "har_250", "ewm_3"]
LAGS = ["har_1", "har_5", "har_22"]
CHRONOS = {"chronos-bolt-small": "amazon/chronos-bolt-small", "chronos-bolt-base": "amazon/chronos-bolt-base",
           "chronos-2": "amazon/chronos-2", "chronos-2-lora": "amazon/chronos-2", **{k: "amazon/chronos-2" for k in COVARIATES}}
LORA_BLOCKS = ((2010, 2014), (2014, 2018), (2018, 2022), (2022, 2027))


# ---------------------------------------------------------------------------------------------------- forecast rows

def series(feat: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {m: g.sort_values("date").reset_index(drop=True) for m, g in feat.groupby("market")}


def forecast_rows(ser: dict, pred: pd.DataFrame, stride: int = 1) -> list[tuple[str, pd.Timestamp, int]]:
    """(market, date, position in that market's series) for every `stride`-th forecast row of `pred`."""
    rows = []
    for m, g in ser.items():
        pos = pd.Series(np.arange(len(g)), index=g["date"])
        rows += [(m, d, int(pos[d])) for d in pred.loc[pred["market"] == m, "date"] if d in pos.index]
    return rows[::stride]


def to_frame(rows, name: str, out: dict) -> pd.DataFrame:
    res = pd.DataFrame({"market": [r[0] for r in rows], "date": [r[1] for r in rows]})
    for t in TARGETS:
        q = np.sort(out[t], axis=1)
        for k, tau in enumerate(TAUS):
            res[f"{name}:{t}:{tau}"] = q[:, k]
    return res


def target_context(g: pd.DataFrame, target: str, i: int, context: int) -> np.ndarray:
    """Target values known at the close of row i: row k's target is set by the session after k, so rows < i."""
    return g[target].to_numpy(float)[max(0, i - context):i]


# ---------------------------------------------------------------------------------------- Chronos-Bolt, Chronos-2

def chronos(ser: dict, rows, name: str, context: int = 512, batch: int = 64, log=print) -> pd.DataFrame:
    """Zero-shot quantiles. The `COVARIATES` variants forecast up and down jointly, `chronos-2-cov` with the day's
    return, gap, close location and range and the next session's calendar gap and events as covariates, the others
    with parts of that set (the ablation). Row k's covariates are known at the close of row k, so for the forecast row
    they enter as known future values."""
    import torch
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(CHRONOS[name], device_map="cpu", torch_dtype=torch.float32)
    return _chronos_predict(pipe, ser, rows, list(range(len(rows))), name, context, batch, {t: np.full((len(rows), len(TAUS)), np.nan) for t in TARGETS}, log)


def _chronos_predict(pipe, ser, rows, idx, name, context, batch, out, log):
    import torch
    t0 = time.time()
    for b in range(0, len(idx), batch):
        chunk = idx[b:b + batch]
        if name in COVARIATES:
            inputs = []
            for k in chunk:
                m, _, i = rows[k]
                g = ser[m]
                s = slice(max(0, i - context), i)
                item = {"target": np.vstack([g[t].to_numpy(float)[s] for t in TARGETS])}
                if COVARIATES[name]:
                    item["past_covariates"] = {c: g[c].to_numpy(float)[s] for c in COVARIATES[name]}
                    item["future_covariates"] = {c: g[c].to_numpy(float)[i:i + 1] for c in COVARIATES[name]}
                inputs.append(item)
            q, _ = pipe.predict_quantiles(inputs, prediction_length=1, quantile_levels=list(TAUS))
            for j, k in enumerate(chunk):
                for v, t in enumerate(TARGETS):
                    out[t][k] = q[j][v, 0].numpy()
            continue
        for t in TARGETS:
            ctx = [torch.tensor(target_context(ser[rows[k][0]], t, rows[k][2], context), dtype=torch.float32) for k in chunk]
            q, _ = pipe.predict_quantiles(ctx, prediction_length=1, quantile_levels=list(TAUS))
            if isinstance(q, list):                         # Chronos-2: one (variates, horizon, quantiles) per series
                out[t][chunk] = np.stack([x[0, 0].numpy() for x in q])
            else:                                           # Chronos-Bolt: (series, horizon, quantiles)
                out[t][chunk] = q[:, 0, :].numpy()
        if b % (batch * 10) == 0:
            log(f"{name}: {b + len(chunk)}/{len(idx)} rows, {time.time() - t0:.0f}s")
    return to_frame(rows, name, out)


def chronos_lora(ser: dict, rows, context: int = 512, steps: int = 300, lr: float = 1e-4, log=print) -> pd.DataFrame:
    """Chronos-2 fine-tuned with LoRA on all target values known before each four-year block (both targets, all
    markets, univariate), then forecasting that block: the walk-forward of the main models with longer blocks."""
    import torch
    from chronos import BaseChronosPipeline
    base = BaseChronosPipeline.from_pretrained(CHRONOS["chronos-2"], device_map="cpu", torch_dtype=torch.float32)
    out = {t: np.full((len(rows), len(TAUS)), np.nan) for t in TARGETS}
    for a, b in LORA_BLOCKS:
        t0 = time.time()
        start = pd.Timestamp(f"{a}-01-01")
        train = [g.loc[g["next_date"] < start, t].dropna().to_numpy(float) for g in ser.values() for t in TARGETS]
        train = [y for y in train if len(y) > 50]
        pipe = base.fit(train, prediction_length=1, finetune_mode="lora", context_length=context, learning_rate=lr,
                        num_steps=steps, batch_size=32, output_dir=f"/tmp/rangecast_lora_{a}", remove_printer_callback=True)
        idx = [k for k, (m, d, i) in enumerate(rows) if a <= ser[m]["next_date"].iloc[i].year < b]
        _chronos_predict(pipe, ser, rows, idx, "chronos-2", context, 128, out, lambda s: None)
        log(f"chronos-2-lora {a}-{b - 1}: {len(train)} training series, {len(idx)} rows, {time.time() - t0:.0f}s")
    return to_frame(rows, "chronos-2-lora", out)


# ------------------------------------------------------------------------------------------------------------ Kronos

def kronos(ser: dict, rows, kronos_dir: Path, model: str = "Kronos-small", samples: int = 20, top_p: float = 0.9,
           batch: int = 16, log=print) -> pd.DataFrame:
    """Kronos samples the next candle from the last `context` candles (open, high, low, close; the data have no
    volume). The context is encoded once and only the next token is sampled `samples` times; the quantiles of
    up = log(high / close) / sigma and down = log(close / low) / sigma come from the sampled candles."""
    import torch
    sys.path.insert(0, str(kronos_dir))
    from model import Kronos, KronosTokenizer
    from model.kronos import calc_time_stamps, sample_from_logits
    mini = model.endswith("mini")
    torch.manual_seed(0)                                    # before loading: building the modules draws random weights
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-2k" if mini else "NeoQuasar/Kronos-Tokenizer-base").eval()
    net = Kronos.from_pretrained(f"NeoQuasar/{model}").eval()
    context = 2048 if mini else 512

    def prepare(g, i):
        w = g.iloc[max(0, i - context + 1):i + 1]
        x = np.concatenate([w[["open", "high", "low", "close"]].to_numpy(np.float32), np.zeros((len(w), 2), np.float32)], axis=1)
        mu, sd = x.mean(0), x.std(0)
        stamps = calc_time_stamps(w["date"].reset_index(drop=True)).to_numpy(np.float32)
        return np.clip((x - mu) / (sd + 1e-5), -5, 5), stamps, mu, sd

    @torch.no_grad()
    def sample(xs, stamps):
        x = torch.from_numpy(np.stack(xs))
        s1, s2 = tok.encode(x, half=True)
        logits, hidden = net.decode_s1(s1, s2, torch.from_numpy(np.stack(stamps)))
        pre = sample_from_logits(logits[:, -1, :].repeat_interleave(samples, 0), temperature=1.0, top_k=0, top_p=top_p, sample_logits=True)
        post_logits = net.decode_s2(hidden.repeat_interleave(samples, 0), pre)[:, -1, :]
        post = sample_from_logits(post_logits, temperature=1.0, top_k=0, top_p=top_p, sample_logits=True)
        ids = [torch.cat([s.repeat_interleave(samples, 0), new], dim=1)[:, -context:] for s, new in ((s1, pre), (s2, post))]
        return tok.decode(ids, half=True)[:, -1, :].reshape(len(xs), samples, -1).numpy()

    out = {t: np.full((len(rows), len(TAUS)), np.nan) for t in TARGETS}
    t0 = time.time()
    for b in range(0, len(rows), batch):
        chunk = rows[b:b + batch]
        prep = [prepare(ser[m], i) for m, _, i in chunk]
        if len({p[0].shape[0] for p in prep}) == 1:
            z = sample([p[0] for p in prep], [p[1] for p in prep])
        else:                                               # short histories at the start of a series
            z = np.concatenate([sample([p[0]], [p[1]]) for p in prep])
        for j, ((m, _, i), p) in enumerate(zip(chunk, prep)):
            candle = z[j] * (p[3] + 1e-5) + p[2]
            g = ser[m]
            close, sig = g["close"].iloc[i], g["sigma"].iloc[i]
            high = np.max(candle[:, [0, 1, 3]], axis=1)     # a sampled candle need not be coherent
            low = np.min(candle[:, [0, 2, 3]], axis=1)
            out["up"][b + j] = np.quantile(np.log(np.maximum(high, 1e-9) / close) / sig, TAUS)
            out["down"][b + j] = np.quantile(np.log(close / np.maximum(low, 1e-9)) / sig, TAUS)
        if b % (batch * 10) == 0:
            log(f"{model}: {b + len(chunk)}/{len(rows)} rows, {time.time() - t0:.0f}s")
    return to_frame(rows, model.lower(), out)


# --------------------------------------------------------------------------------------------------- TTM as feature

def ttm_feature(feat: pd.DataFrame, context: int = 512, log=print) -> pd.DataFrame:
    """Tiny Time Mixers (granite-timeseries-ttm-r2, daily revision) forecast of the next session's log Parkinson
    variance from the last `context` sessions, for every row. Returned as ttm = 0.5 * (forecast - log var_t), on the
    scale of har_1, har_5 and har_22."""
    import torch
    from tsfm_public.toolkit.get_model import get_model
    from tsfm_public.toolkit.time_series_preprocessor import DEFAULT_FREQUENCY_MAPPING
    model = get_model("ibm-granite/granite-timeseries-ttm-r2", context_length=context, prediction_length=1, freq="D").eval()
    token = DEFAULT_FREQUENCY_MAPPING.get("D", DEFAULT_FREQUENCY_MAPPING.get("d"))
    frames = []
    for m, g in series(feat).items():
        lp = np.log(np.maximum(PARKINSON * np.log(g["high"] / g["low"]).to_numpy(float) ** 2, 1e-12))
        lp = np.maximum(lp, np.nanquantile(lp, 0.001))      # sessions with no range
        fc = np.full(len(g), np.nan)
        idx = np.arange(context - 1, len(g))
        with torch.no_grad():
            for b in range(0, len(idx), 512):
                ii = idx[b:b + 512]
                x = torch.tensor(np.stack([lp[i - context + 1:i + 1] for i in ii]), dtype=torch.float32)[:, :, None]
                fc[ii] = model(past_values=x, freq_token=torch.full((len(ii),), token, dtype=torch.long)).prediction_outputs[:, 0, 0].numpy()
        frames.append(pd.DataFrame({"market": m, "date": g["date"], "ttm": 0.5 * (fc - 2 * np.log(g["sigma"].to_numpy(float)))}))
        log(f"ttm: {m}, {len(g)} sessions")
    return pd.concat(frames, ignore_index=True)


def memory_features(feat: pd.DataFrame) -> pd.DataFrame:
    """Plain long- and short-memory range features, to check whether the TTM gain is just more memory."""
    parts = []
    for _, g in feat.groupby("market", sort=False):
        park = pd.Series(PARKINSON * np.log(g["high"] / g["low"]).to_numpy(float) ** 2, index=g.index)
        var = g["sigma"] ** 2
        parts.append(pd.DataFrame({"har_66": 0.5 * np.log(park.rolling(66).mean() / var),
                                   "har_250": 0.5 * np.log(park.rolling(250).mean() / var),
                                   "ewm_3": 0.5 * np.log(park.ewm(com=3, min_periods=10).mean() / var)}, index=g.index))
    return feat.join(pd.concat(parts))


FEATURE_MODELS = {
    "har_quantile": lambda: HarQuantile(TABULAR),
    "har+ttm": lambda: HarQuantile(TABULAR + ["ttm"]),
    "har+memory": lambda: HarQuantile(TABULAR + MEMORY),
    "har+memory+ttm": lambda: HarQuantile(TABULAR + MEMORY + ["ttm"]),
    "lags": lambda: HarQuantile(LAGS),
    "ttm_alone": lambda: HarQuantile(["ttm"]),
    "lags+ttm": lambda: HarQuantile(LAGS + ["ttm"]),
}


TREE_MODELS = {
    "gbm": lambda: BoostedQuantile(TABULAR + EXTRA),
    "gbm+ttm": lambda: BoostedQuantile(TABULAR + EXTRA + ["ttm"]),
}


def feature_test(feat: pd.DataFrame, ttm: pd.DataFrame, stored: pd.DataFrame, first_test_year: int = 2010, step: int = 2, trees: bool = False, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The main walk-forward, restricted to rows where the TTM forecast and the memory features exist, so every model
    sees the same rows. The ensemble with HAR + TTM in place of HAR reuses the stored MLP and tree forecasts. With
    `trees`, the boosted trees are refitted on the same rows with and without TTM (about an hour on 2 CPU cores)."""
    f = memory_features(feat.sort_values(["market", "date"]).reset_index(drop=True)).merge(ttm, on=["market", "date"], how="left")
    f = f[f[["ttm", *MEMORY]].notna().all(axis=1)].reset_index(drop=True)
    models = {**FEATURE_MODELS, **(TREE_MODELS if trees else {})}
    pred = walk_forward(f, first_test_year, step, models=tuple(models), factories=models, log=log)
    others = [m for m in ENSEMBLE if m != "har_quantile"]
    cols = ["market", "date"] + [c for c in stored.columns if c.split(":")[0] in (*others, "ensemble") and ":" in c]
    pred = pred.merge(stored[cols], on=["market", "date"], how="inner")
    avg = {}
    for t in TARGETS:
        q = np.sort(np.mean([pred[[f"{m}:{t}:{tau}" for tau in TAUS]].to_numpy(float) for m in ["har+ttm", *others]], axis=0), axis=1)
        avg.update({f"ensemble+ttm:{t}:{tau}": q[:, k] for k, tau in enumerate(TAUS)})
        if trees:                                           # both ensembles rebuilt from the refitted trees
            for name, members in (("ensemble_refit", ["har_quantile", "torch_mlp", "gbm"]), ("ensemble_refit+ttm", ["har+ttm", "torch_mlp", "gbm+ttm"])):
                q = np.sort(np.mean([pred[[f"{m}:{t}:{tau}" for tau in TAUS]].to_numpy(float) for m in members], axis=0), axis=1)
                avg.update({f"{name}:{t}:{tau}": q[:, k] for k, tau in enumerate(TAUS)})
    pred = pd.concat([pred, pd.DataFrame(avg, index=pred.index)], axis=1)
    pred = pred[~pred["roll_or_error"].astype(bool)].reset_index(drop=True)
    pred["period"] = np.where(pred["next_date"].dt.year < 2018, "2010-2017", "2018-2026")
    comparisons = [("har_quantile", ["har+ttm", "har+memory", "har+memory+ttm"]), ("lags", ["ttm_alone", "lags+ttm"]), ("ensemble", ["ensemble+ttm"])]
    if trees:
        comparisons += [("gbm", ["gbm+ttm"]), ("ensemble_refit", ["ensemble_refit+ttm"])]
    rows = []
    for gname, g in [("all", pred), *pred.groupby("period"), *pred.groupby("market")]:
        for t in TARGETS:
            y = g[t].to_numpy(float)
            scale = 100.0 * g["sigma"].to_numpy(float)
            for ref, models in comparisons:
                if gname != "all" and ref in ("lags", "gbm", "ensemble_refit"):
                    continue
                loss = {m: pinball(y, g[[f"{m}:{t}:{tau}" for tau in TAUS]].to_numpy(float)).mean(axis=1) * scale for m in [ref, *models]}
                for m in models:
                    d = pd.Series(loss[ref] - loss[m]).groupby(g["next_date"].to_numpy()).sum().to_numpy()
                    rows.append({"group": gname, "target": t, "model": m, "reference": ref, "obs": len(g),
                                 "pinball_pct": loss[m].mean(), "gain_pct": 100 * (1 - loss[m].mean() / loss[ref].mean()), "dm_t": newey_west_t(d)})
    return pred, pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------- scoring

def score(stored: pd.DataFrame, forecasts: list[pd.DataFrame], reference: str = "har_quantile") -> pd.DataFrame:
    """Pinball loss (% of price) on the rows every forecast covers, skill against the HAR quantile regression with
    its Newey-West DM statistic, skill on the 10-90% quantiles only (Chronos-Bolt clips its outer quantiles) and
    coverage. Each network is also averaged with the ensemble."""
    p = stored[~stored["roll_or_error"].astype(bool)]
    names = []
    for f in forecasts:
        p = p.merge(f, on=["market", "date"], how="inner")
        names += sorted({c.split(":")[0] for c in f.columns if ":" in c})
    p = p.dropna(subset=[c for c in p.columns if c.split(":")[0] in names]).reset_index(drop=True)
    avg = {}
    for n in names:
        for t in TARGETS:
            q = np.sort((p[[f"ensemble:{t}:{tau}" for tau in TAUS]].to_numpy(float) + p[[f"{n}:{t}:{tau}" for tau in TAUS]].to_numpy(float)) / 2, axis=1)
            avg.update({f"ensemble+{n}:{t}:{tau}": q[:, k] for k, tau in enumerate(TAUS)})
    p = pd.concat([p, pd.DataFrame(avg, index=p.index)], axis=1)
    models = [reference, "ensemble", *names, *[f"ensemble+{n}" for n in names]]
    rows = []
    for t in TARGETS:
        y = p[t].to_numpy(float)
        scale = 100.0 * p["sigma"].to_numpy(float)
        qs = {m: p[[f"{m}:{t}:{tau}" for tau in TAUS]].to_numpy(float) for m in models}
        loss = {m: pinball(y, qs[m]).mean(axis=1) * scale for m in models}
        inner = {m: pinball(y, qs[m][:, 1:6], TAUS[1:6]).mean(axis=1) * scale for m in models}
        for m in models:
            d = pd.Series(loss[reference] - loss[m]).groupby(p["next_date"].to_numpy()).sum().to_numpy()
            rows.append({"target": t, "model": m, "obs": len(p), "pinball_pct": loss[m].mean(),
                         "skill_vs_har_pct": 100 * (1 - loss[m].mean() / loss[reference].mean()),
                         "dm_t_vs_har": newey_west_t(d) if m != reference else np.nan,
                         "skill_10_90_pct": 100 * (1 - inner[m].mean() / inner[reference].mean()),
                         "coverage_90": np.mean((y >= qs[m][:, 0]) & (y <= qs[m][:, -1])),
                         "coverage_80": np.mean((y >= qs[m][:, 1]) & (y <= qs[m][:, -2]))})
    return pd.DataFrame(rows)
