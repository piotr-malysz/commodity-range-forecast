"""Do commodity futures fatigue? Tests of the materials-fatigue analogy (Wöhler curve, Miner's rule).

In fatigue testing a part fails after N load cycles of amplitude S, N ~ S^-m (Wöhler/Basquin), and damage from
cycles of different amplitudes adds up (Palmgren-Miner) until the part breaks. Read on prices:

1. S-N curve: sessions until the price first reaches a level k sigma away (sigma known at the start), against
   two benchmarks with the same daily bars: the bars drawn independently (fat tails and gaps kept, all time
   dependence removed) and a Brownian motion with the same daily variance, monitored continuously.
2. Hazard: does the chance of a "failure" (a session whose high or low lies more than 3 sigma from the previous
   close) rise with the damage accumulated since the last failure, as fatigue predicts, or is it highest right
   after one and then decays, as aftershocks (Omori) predict?
3. Miner damage as a predictor: rainflow cycles of the last 60 closes, sum of (range / sigma)^m with an endurance
   limit of 1 sigma, added to the HAR range model.
4. Tested levels: does a recent high or low that the market has tested several times break more often
   (the level is "tired") or less often?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .evaluate import newey_west_t
from .features import TABULAR, TARGETS, usable
from .models import HarQuantile, pinball

FAILURE = 3.0
K = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
HORIZON = 500
WINDOW = 60
ENDURANCE = 1.0
EXPONENTS = (1, 2, 3)
LEVEL_DAYS, TOUCH = 20, 0.25


# ----------------------------------------------------------------------------------------------- rainflow counting
def turning_points(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[np.r_[True, np.diff(x) != 0]]
    if len(x) < 3:
        return x
    d = np.diff(x)
    keep = np.r_[True, d[1:] * d[:-1] < 0, True]
    return x[keep]


def rainflow(x: np.ndarray) -> list[tuple[float, float]]:
    """(range, count) of the cycles in a series, by the three-point rainflow method of ASTM E1049: full cycles
    count 1, the residue counts as half cycles."""
    stack: list[float] = []
    out: list[tuple[float, float]] = []
    for p in turning_points(x):
        stack.append(p)
        while len(stack) >= 3:
            x_rng = abs(stack[-1] - stack[-2])
            y_rng = abs(stack[-2] - stack[-3])
            if x_rng < y_rng:
                break
            if len(stack) == 3:
                out.append((y_rng, 0.5))
                stack.pop(0)
            else:
                out.append((y_rng, 1.0))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    out.extend((abs(b - a), 0.5) for a, b in zip(stack[:-1], stack[1:]))
    return out


# ------------------------------------------------------------------------------------------------------ S-N curve
def _first_touch(paths_extreme: np.ndarray, level: float, up: bool) -> np.ndarray:
    hit = paths_extreme >= level if up else paths_extreme <= -level
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1.0, np.inf)


def sn_curve(feat: pd.DataFrame, step: int = 5, n_sim: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Median sessions to the first touch of a level k sigma above (high) or below (low) the starting close."""
    rng = np.random.default_rng(seed)
    rows = []
    for market, g in feat.groupby("market", sort=True):
        g = g.reset_index(drop=True)
        c, h, lo, s = (np.log(g[x].to_numpy(float)) if x != "sigma" else g[x].to_numpy(float) for x in ("close", "high", "low", "sigma"))
        prev, s_prev = np.r_[np.nan, c[:-1]], np.r_[np.nan, s[:-1]]
        bars = np.column_stack([(h - prev) / s_prev, (lo - prev) / s_prev, (c - prev) / s_prev])
        bars = bars[np.isfinite(bars).all(axis=1)]
        starts = np.arange(130, len(g) - 1, step)
        starts = starts[np.isfinite(s[starts])]
        n = len(g)
        for k in K:
            for up, ext in ((True, h), (False, lo)):
                tau = np.full(len(starts), np.inf)
                for i, t in enumerate(starts):
                    seg = ext[t + 1 : min(n, t + 1 + HORIZON)]
                    level = c[t] + (1 if up else -1) * k * s[t]
                    hit = np.nonzero(seg >= level if up else seg <= level)[0]
                    if hit.size:
                        tau[i] = hit[0] + 1
                rows.append(pd.DataFrame({"market": market, "kind": "data", "k": k, "side": "up" if up else "down", "sessions": tau, "year": g["date"].dt.year.to_numpy()[starts]}))
        # independent bars: the same daily bars in random order, sigma held at 1
        draws = bars[rng.integers(0, len(bars), size=(n_sim, HORIZON))]
        prev_close = np.column_stack([np.zeros(n_sim), np.cumsum(draws[:, :-1, 2], axis=1)])
        hi_path, lo_path = prev_close + draws[:, :, 0], prev_close + draws[:, :, 1]
        # Brownian motion with the daily variance of the close-to-close moves, 50 steps per session
        sd = bars[:, 2].std()
        sub = 50
        bm = np.cumsum(rng.normal(0, sd / np.sqrt(sub), size=(n_sim // 3, HORIZON * sub)), axis=1).reshape(n_sim // 3, HORIZON, sub)
        bm_hi, bm_lo = bm.max(axis=2), bm.min(axis=2)
        for k in K:
            for side, iid_ext, bm_ext, up in (("up", hi_path, bm_hi, True), ("down", lo_path, bm_lo, False)):
                rows.append(pd.DataFrame({"market": market, "kind": "independent bars", "k": k, "side": side, "sessions": _first_touch(iid_ext, k, up), "year": 0}))
                rows.append(pd.DataFrame({"market": market, "kind": "Brownian motion", "k": k, "side": side, "sessions": _first_touch(bm_ext, k, up), "year": 0}))
    return pd.concat(rows, ignore_index=True)


def sn_slope(episodes: pd.DataFrame) -> float:
    """Exponent m of N ~ S^m from the median lives (uncensored medians only)."""
    med = episodes.groupby("k")["sessions"].median()
    med = med[np.isfinite(med)]
    return float(np.polyfit(np.log(med.index.to_numpy(float)), np.log(med.to_numpy(float)), 1)[0]) if len(med) >= 3 else np.nan


def sn_summary(ep: pd.DataFrame, n_boot: int = 200, seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    medians = ep.groupby(["side", "k", "kind"])["sessions"].median().unstack("kind").reset_index()
    rows = []
    for side in ("up", "down"):
        for kind in ("data", "independent bars", "Brownian motion"):
            e = ep[(ep["side"] == side) & (ep["kind"] == kind)]
            row = {"side": side, "kind": kind, "m": sn_slope(e)}
            if kind == "data":
                years = e["year"].to_numpy()
                uniq = np.unique(years)
                groups = {y: np.nonzero(years == y)[0] for y in uniq}
                boots = [sn_slope(e.iloc[np.concatenate([groups[y] for y in rng.choice(uniq, len(uniq))])]) for _ in range(n_boot)]
                row["m_low"], row["m_high"] = np.nanpercentile(boots, [2.5, 97.5])
            rows.append(row)
    return medians, pd.DataFrame(rows)


# -------------------------------------------------------------------------------------------------------- hazard
def failures(feat: pd.DataFrame) -> pd.DataFrame:
    """Failure flags, sessions since the last failure and the Miner damage accumulated since then."""
    parts = []
    for _, g in feat.groupby("market", sort=False):
        g = g.copy().reset_index(drop=True)
        prev_c, prev_s = g["close"].shift(1), g["sigma"].shift(1)
        stress = np.maximum(np.log(g["high"] / prev_c), np.log(prev_c / g["low"])) / prev_s
        fail = (stress > FAILURE).to_numpy()
        amp = (np.log(g["high"] / g["low"]) / prev_s).to_numpy()
        n = len(g)
        age, d2, d3 = (np.full(n, np.nan) for _ in range(3))
        last, acc2, acc3 = None, 0.0, 0.0
        for t in range(n):
            if np.isfinite(amp[t]) and amp[t] > ENDURANCE:
                acc2 += amp[t] ** 2
                acc3 += amp[t] ** 3
            if fail[t]:
                last, acc2, acc3 = t, 0.0, 0.0
            if last is not None:
                age[t], d2[t], d3[t] = t - last, acc2, acc3
        g["sessions_since_failure"] = age
        g["log_age"] = np.log1p(age)
        g["damage_m2"] = np.log1p(d2)
        g["damage_m3"] = np.log1p(d3)
        g["failure_next"] = (np.maximum(g["up"], g["down"]) > FAILURE).astype(float)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


AGE_BINS = [-1, 0, 1, 2, 5, 10, 20, 60, 250, 1e9]
AGE_LABELS = ["0", "1", "2", "3-5", "6-10", "11-20", "21-60", "61-250", ">250"]


def hazard_table(f: pd.DataFrame) -> pd.DataFrame:
    """Share of sessions followed by a failure, by sessions since the last failure, overall and within terciles of
    the 22-day range volatility (per market)."""
    f = f[np.isfinite(f["sessions_since_failure"]) & np.isfinite(f["failure_next"]) & ~f["roll_or_error"].astype(bool)].copy()
    f["since"] = pd.cut(f["sessions_since_failure"], AGE_BINS, labels=AGE_LABELS)
    f["vol_tercile"] = f.groupby("market")["har_22"].transform(lambda s: pd.qcut(s, 3, labels=["low", "mid", "high"]))
    out = f.groupby("since", observed=True)["failure_next"].agg(hazard="mean", sessions="size")
    terc = f.pivot_table(index="since", columns="vol_tercile", values="failure_next", aggfunc="mean", observed=True)
    terc.columns = [f"hazard_{c}_vol" for c in terc.columns]
    return out.join(terc).reset_index()


def _blocks(f: pd.DataFrame, first: int = 2010, step: int = 2):
    for y0 in range(first, int(f["date"].dt.year.max()) + 1, step):
        start, end = pd.Timestamp(f"{y0}-01-01"), pd.Timestamp(f"{y0 + step}-01-01")
        test = f[(f["date"] >= start) & (f["date"] < end)]
        if len(test):
            yield f[f["date"] < start], test


def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _logit_gains(f: pd.DataFrame, target: str, base: list[str], extras: dict[str, list[str]]) -> pd.DataFrame:
    """Walk-forward logits: log-loss gain of each extra set over the base features, Newey-West t by date, and the
    mean standardized coefficient of each extra feature."""
    specs = {"base": base, **{k: base + v for k, v in extras.items()}}
    pred = {k: np.full(len(f), np.nan) for k in specs}
    coefs = {k: [] for k in specs}
    for train, test in _blocks(f):
        for k, cols in specs.items():
            mu, sd = train[cols].mean(), train[cols].std().replace(0, 1)
            m = LogisticRegression(C=10.0, max_iter=3000).fit((train[cols] - mu) / sd, train[target])
            pred[k][test.index] = m.predict_proba((test[cols] - mu) / sd)[:, 1]
            coefs[k].append(dict(zip(cols, m.coef_[0])))
    ok = np.isfinite(pred["base"])
    y, days = f[target].to_numpy()[ok], f["date"].to_numpy()[ok]
    l0 = _logloss(y, pred["base"][ok])
    rows = []
    for k, extra in extras.items():
        l1 = _logloss(y, pred[k][ok])
        c = pd.DataFrame(coefs[k])[extra].mean()
        rows.append({"features_added": k, "logloss_gain_pct": float(100 * (l0 - l1).mean() / l0.mean()), "t": newey_west_t(pd.Series(l0 - l1).groupby(days).sum().to_numpy()), **{f"coef_{x}": float(c[x]) for x in extra}, "events": int(y.sum()), "obs": int(ok.sum())})
    return pd.DataFrame(rows)


HAZARD_BASE = ["har_1", "har_5", "har_22", "regime", "up_today", "down_today", "gap"]


def hazard_test(f: pd.DataFrame) -> pd.DataFrame:
    cols = HAZARD_BASE + ["log_age", "damage_m2", "damage_m3", "failure_next"]
    f = f[np.isfinite(f[cols]).all(axis=1) & ~f["roll_or_error"].astype(bool)].reset_index(drop=True)
    return _logit_gains(f, "failure_next", HAZARD_BASE, {"sessions since failure": ["log_age"], "Miner damage m=2": ["damage_m2"], "Miner damage m=3": ["damage_m3"]})


# -------------------------------------------------------------------------------------------- damage in the range model
def damage_features(feat: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, g in feat.groupby("market", sort=False):
        g = g.copy()
        lc, s = np.log(g["close"].to_numpy(float)), g["sigma"].to_numpy(float)
        cols = {m: np.full(len(g), np.nan) for m in EXPONENTS}
        for t in range(WINDOW, len(g)):
            if not np.isfinite(s[t]):
                continue
            cyc = np.array(rainflow(lc[t - WINDOW + 1 : t + 1]))
            if cyc.size == 0:
                continue
            amp, cnt = cyc[:, 0] / s[t], cyc[:, 1]
            keep = amp > ENDURANCE
            for m in EXPONENTS:
                cols[m][t] = np.log1p(np.sum(cnt[keep] * amp[keep] ** m) / WINDOW)
        for m in EXPONENTS:
            g[f"miner_m{m}"] = cols[m]
        parts.append(g)
    return pd.concat(parts)


def damage_in_range_model(feat: pd.DataFrame) -> pd.DataFrame:
    f = damage_features(feat)
    extra = [f"miner_m{m}" for m in EXPONENTS]
    f = f[usable(f) & np.isfinite(f[extra]).all(axis=1)].reset_index(drop=True)
    specs = {"HAR": TABULAR, **{f"HAR + Miner damage m={m}": TABULAR + [f"miner_m{m}"] for m in EXPONENTS}}
    loss = {k: np.full(len(f), np.nan) for k in specs}
    for train, test in _blocks(f):
        for k, cols in specs.items():
            pred = HarQuantile(cols).fit(train).predict(test)
            loss[k][test.index] = sum(pinball(test[t].to_numpy(float), pred[t]).mean(axis=1) for t in TARGETS) / 2 * 100 * test["sigma"].to_numpy(float)
    ok = np.isfinite(loss["HAR"])
    days = f["date"].to_numpy()[ok]
    rows = []
    for k in specs:
        if k == "HAR":
            continue
        d = loss["HAR"][ok] - loss[k][ok]
        rows.append({"model": k, "gain_vs_HAR_pct": float(100 * d.mean() / loss["HAR"][ok].mean()), "t": newey_west_t(pd.Series(d).groupby(days).sum().to_numpy()), "corr_with_har_22": float(f[k.split()[-1].replace("m=", "miner_m")].corr(f["har_22"]))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- tested levels
def level_features(feat: pd.DataFrame) -> pd.DataFrame:
    """For the highest high (resistance) and lowest low (support) of the last 20 sessions: distance from the close
    in sigma, sessions since it was set, and tests = later sessions that came within 0.25 sigma of it without
    going through. Target: whether the next session goes through the level."""
    rows = []
    for _, g in feat.groupby("market", sort=False):
        c, h, lo, s = (g[x].to_numpy(float) for x in ("close", "high", "low", "sigma"))
        nh, nl = g["next_high"].to_numpy(float), g["next_low"].to_numpy(float)
        h1, h5, h22, reg, ret = (g[x].to_numpy(float) for x in ("har_1", "har_5", "har_22", "regime", "ret"))
        mk, dates, flag = g["market"].to_numpy(), g["date"].to_numpy(), g["roll_or_error"].astype(bool).to_numpy()
        for side, ext, nxt, sign in (("resistance", h, nh, 1), ("support", lo, nl, -1)):
            for t in range(LEVEL_DAYS, len(g)):
                w = ext[t - LEVEL_DAYS + 1 : t + 1]
                j = int(np.argmax(w)) if sign > 0 else int(np.argmin(w))
                level = w[j]
                band = level * np.exp(-sign * TOUCH * s[t])
                after = w[j + 1 :]
                tests = int(np.sum(after >= band)) if sign > 0 else int(np.sum(after <= band))
                broken = float(nxt[t] > level) if sign > 0 else float(nxt[t] < level)
                rows.append((mk[t], dates[t], side, sign * np.log(level / c[t]) / s[t], tests, len(w) - 1 - j, broken if np.isfinite(nxt[t]) else np.nan, h1[t], h5[t], h22[t], reg[t], sign * ret[t], flag[t]))
    out = pd.DataFrame(rows, columns=["market", "date", "side", "distance", "tests", "age", "broken", "har_1", "har_5", "har_22", "regime", "ret_toward", "roll_or_error"])
    out = out[np.isfinite(out.drop(columns=["market", "date", "side"])).all(axis=1) & (out["distance"] > 0) & ~out["roll_or_error"]]
    out["log_distance"] = np.log(out["distance"] + 0.05)
    out["log_tests"] = np.log1p(out["tests"])
    return out.sort_values("date").reset_index(drop=True)


def level_tests(feat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = level_features(feat)
    near = f[(f["distance"] > 0.3) & (f["distance"] < 1.5)]
    raw = near.groupby(near["tests"].clip(upper=4))["broken"].agg(break_rate="mean", levels="size").reset_index()
    raw["tests"] = raw["tests"].map(lambda x: "4+" if x >= 4 else str(int(x)))
    base = ["distance", "log_distance", "age", "har_1", "har_5", "har_22", "regime", "ret_toward"]
    gains = _logit_gains(f, "broken", base, {"tests": ["tests", "log_tests"]})
    return raw, gains


def plot_hazard(table: pd.DataFrame, base_rate: float, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .report import INK, MUTED, _style

    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(table))
    for col, color, label in (("hazard_low_vol", "#9fbfe0", "low volatility"), ("hazard_mid_vol", "#2f6fae", "middle"), ("hazard_high_vol", "#1f2933", "high volatility")):
        ax.plot(x, 100 * table[col], marker="o", ms=5, lw=2, color=color, label=label)
    ax.axhline(100 * base_rate, color=MUTED, lw=1, ls="--")
    ax.text(len(table) - 1, 100 * base_rate + 0.3, "all sessions", color=MUTED, fontsize=8, ha="right")
    ax.set_xticks(x, table["since"].astype(str))
    ax.set_xlabel("sessions since the last failure (a move of more than 3 sigma)", fontsize=9, color=INK)
    ax.set_ylabel("chance of a failure next session (%)", fontsize=9, color=INK)
    ax.legend(title="22-day volatility", fontsize=8, title_fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
