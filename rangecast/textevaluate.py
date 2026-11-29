from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from .evaluate import newey_west_t
from .features import TARGETS, TAUS, usable
from .models import HarQuantile, pinball

__all__ = ["HarQuantile", "MODELS", "SIDE", "event_panel", "walk_forward", "scores", "top_sentences", "direction_tests"]
from .text import event_rows
from .textmodel import TextAdjuster, attention_weights

MODELS = ("base", "adjust_no_text", "text_novelty", "text_tone", "text_tfidf", "text_attention", "text_llm", "text_llm_news", "text_llm_moves")
# Columns of llm.doc_features: the tags that describe news (facts, policy, forecasts) and the tags that only
# report a price move. Reports of an overnight move ("oil rises in Asian trade") carry the move itself, not news.
LLM_MOVE_COLUMNS = (2, 5)
SIDE = ["har_1", "regime", "ret", "up_today", "down_today"]


def event_panel(feat: pd.DataFrame, docs: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    feat = feat.copy()
    feat["next_return"] = np.log(feat.groupby("market")["close"].shift(-horizon) / feat["close"])
    feat["next_gap"] = (np.log(feat["next_open"] / feat["close"]) / feat["sigma"]).clip(-15.0, 15.0)
    ev = event_rows(feat, docs)
    panel = feat.loc[ev["row"]].reset_index().rename(columns={"index": "row"})
    panel["doc_id"] = ev["doc_id"].to_numpy()
    panel["kind"] = ev["kind"].to_numpy()
    ok = usable(feat).loc[panel["row"]].to_numpy() & np.isfinite(panel["next_return"]).to_numpy()
    return panel[ok].reset_index(drop=True)


def _llm_matrix(enc, kind: str, year: int | None) -> np.ndarray:
    blocks = getattr(enc, "llm_blocks", None)
    vec = (blocks[year] if blocks and year in blocks else enc.llm).astype(float)
    if kind == "llm_news":
        return np.delete(vec, LLM_MOVE_COLUMNS, axis=1)
    if kind == "llm_moves":
        return vec[:, [0, *LLM_MOVE_COLUMNS]]
    return vec


def _doc_vectors(docs: pd.DataFrame, enc, train_ids: np.ndarray, kind: str, year: int | None = None) -> np.ndarray:
    if kind.startswith("llm"):
        vec = _llm_matrix(enc, kind, year)
        vec = (vec - vec[train_ids].mean(0)) / (vec[train_ids].std(0) + 1e-9)
        return vec.astype(np.float32)
    if kind == "tone":
        return np.column_stack([enc.tone, enc.length - enc.length.mean()]).astype(np.float32)
    if kind == "novelty":
        return np.column_stack([enc.novelty, enc.length - enc.length.mean(), (docs["kind"] == "statement").to_numpy(float)]).astype(np.float32)
    tfidf = TfidfVectorizer(min_df=3, ngram_range=(1, 2), max_features=5000, sublinear_tf=True, stop_words="english")
    tfidf.fit(docs["text"].iloc[train_ids])
    svd = TruncatedSVD(16, random_state=0).fit(tfidf.transform(docs["text"].iloc[train_ids]))
    vec = svd.transform(tfidf.transform(docs["text"]))
    vec = (vec - vec[train_ids].mean(0)) / (vec[train_ids].std(0) + 1e-9)
    return np.column_stack([vec, (docs["kind"] == "statement").to_numpy(float)]).astype(np.float32)


def walk_forward(
    feat: pd.DataFrame,
    docs: pd.DataFrame,
    enc,
    first_test_year: int = 2010,
    step: int = 2,
    models=MODELS,
    seeds=(0, 1, 2),
    horizon: int = 1,
    control_open: bool = False,
    log=print,
) -> pd.DataFrame:
    """Walk-forward evaluation of the news adjusters.

    control_open adds the gap to the next open, in volatility units, to the price features of every adjuster (the
    control without text included). For the overnight window it is the price move the headlines can report, known
    at the next open, so a text gain on top of it is news the market had not yet priced at the open."""
    panel = event_panel(feat, docs, horizon)
    days = feat[usable(feat)]
    side = list(SIDE) + (["next_gap"] if control_open else [])
    frames = []
    last = int(panel["next_date"].dt.year.max())
    for year in range(first_test_year, last + 1, step):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + step}-01-01")
        test_mask = (panel["next_date"] >= start) & (panel["next_date"] < end)
        if not test_mask.any():
            continue
        t0 = time.time()
        har = HarQuantile().fit(days[days["next_date"] < start])
        base = har.predict(panel)
        work = panel.copy()
        for t in TARGETS:
            for k, tau in enumerate(TAUS):
                work[f"base:{t}:{tau}"] = base[t][:, k]
        train = work[work["next_date"] < start]
        test = work[test_mask].copy()
        p_up = float((train["next_return"] > 0).mean())
        test["base:p_up"] = p_up
        train_docs = np.unique(train["doc_id"].to_numpy())
        for name in models:
            if name == "base" or (name.startswith("text_llm") and getattr(enc, "llm", None) is None):
                continue
            if name == "adjust_no_text":
                model, vec = TextAdjuster(text="none", seeds=seeds), None
            elif name == "text_attention":
                model, vec = TextAdjuster(text="attention", seeds=seeds), None
            else:
                vec = _doc_vectors(docs, enc, train_docs, name.split("_", 1)[1], year)
                model = TextAdjuster(text="vector", seeds=seeds)
            model.fit(train, side, enc=enc, docs_vec=vec)
            q, p = model.predict(test, enc=enc, docs_vec=vec)
            for t in TARGETS:
                for k, tau in enumerate(TAUS):
                    test[f"{name}:{t}:{tau}"] = q[t][:, k]
            test[f"{name}:p_up"] = p
        frames.append(test)
        log(f"{year}-{year + step - 1}: {len(train)} training event rows, {int(test_mask.sum())} test rows, {time.time() - t0:.0f}s")
    return pd.concat(frames, ignore_index=True)


def scores(pred: pd.DataFrame, models=MODELS, reference: str = "base", by: str | None = None) -> pd.DataFrame:
    models = [m for m in models if m == "base" or f"{m}:p_up" in pred]
    groups = [("all", pred)] if by is None else list(pred.groupby(by))
    rows = []
    for gname, g in groups:
        up = (g["next_return"] > 0).to_numpy(float)
        losses = {}
        for m in models:
            row = {"group": gname, "model": m, "obs": len(g), "documents": g["doc_id"].nunique()}
            total = 0.0
            for t in TARGETS:
                y = g[t].to_numpy(float)
                q = g[[f"{m}:{t}:{tau}" for tau in TAUS]].to_numpy(float)
                loss = pinball(y, q).mean(axis=1) * 100.0 * g["sigma"].to_numpy(float)
                losses[(m, t)] = loss
                row[f"pinball_{t}_pct"] = float(loss.mean())
                row[f"coverage_90_{t}"] = float(np.mean((y >= q[:, 0]) & (y <= q[:, -1])))
                total = total + loss
            losses[(m, "both")] = total / len(TARGETS)
            p = np.clip(g[f"{m}:p_up"].to_numpy(float), 1e-6, 1 - 1e-6)
            row["direction_log_loss"] = float(-np.mean(up * np.log(p) + (1 - up) * np.log(1 - p)))
            row["direction_accuracy"] = float(np.mean((p > 0.5) == (up > 0.5)))
            row["direction_auc"] = float(roc_auc_score(up, p)) if np.std(p) > 0 and 0 < up.mean() < 1 else 0.5
            rows.append(row)
        for row in rows[-len(models) :]:
            m = row["model"]
            if m == reference:
                continue
            for t in (*TARGETS, "both"):
                d = pd.Series(losses[(reference, t)] - losses[(m, t)]).groupby(g["doc_id"].to_numpy()).sum()
                row[f"dm_t_{t}"] = newey_west_t(d.to_numpy(), lags=2)
            row["skill_vs_base_pct"] = float(100.0 * (1.0 - losses[(m, "both")].mean() / losses[(reference, "both")].mean()))
    return pd.DataFrame(rows)


def top_sentences(model, enc, docs: pd.DataFrame, doc_ids, k: int = 3) -> pd.DataFrame:
    weights = attention_weights(model, enc, np.asarray(doc_ids))
    rows = []
    for w, i in zip(weights, doc_ids):
        sents = enc.texts[i]
        for rank, j in enumerate(np.argsort(-w[: len(sents)])[:k]):
            rows.append({"release": docs["release"].iloc[i].date(), "kind": docs["kind"].iloc[i], "rank": rank + 1, "weight": float(w[j]), "sentence": sents[j][:300]})
    return pd.DataFrame(rows)


def direction_tests(pred: pd.DataFrame, models=MODELS[2:], references=("base", "adjust_no_text"), by=None, lags: int = 2) -> pd.DataFrame:
    models = [m for m in models if f"{m}:p_up" in pred]
    y = (pred["next_return"] > 0).astype(float)
    groups = [("all", pred.index)] if by is None else list(pred.groupby(by).groups.items())

    def loss(m):
        q = pred[f"{m}:p_up"].clip(1e-6, 1 - 1e-6)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q))

    rows = []
    for name, idx in groups:
        for ref in references:
            for m in models:
                d = (loss(ref) - loss(m)).loc[idx].groupby(pred.loc[idx, "date"]).sum()
                rows.append({"group": name, "model": m, "reference": ref, "days": len(d), "log_loss_gain_per_day": d.mean(), "dm_t": newey_west_t(d.to_numpy(), lags)})
    return pd.DataFrame(rows)
