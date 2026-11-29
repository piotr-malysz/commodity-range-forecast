from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from dataclasses import dataclass, field
from importlib import resources

import numpy as np
import pandas as pd
import torch
from torch import nn

from .text import tokens

COMMODITY = ("o", "g", "a", "n")
EVENT = ("S", "P", "I", "D", "M", "G", "F", "R", "C")
DIRECTION = ("-", "0", "+")
MAGNITUDE = ("0", "1", "2", "3")
HEADS = {"commodity": COMMODITY, "event": EVENT, "direction": DIRECTION, "magnitude": MAGNITUDE}
GROUP_CODE = {"oil": "o", "gas": "g", "gold": "a"}
NEWS_EVENTS = ("S", "P", "I", "D", "M", "G", "F")

PROMPT = """You tag commodity news headlines. For each headline return one JSON object per line:
{"id": <id>, "commodity": c, "event": e, "direction": d, "magnitude": m}
commodity: "o" oil and refined products, "g" natural gas and LNG, "a" gold and precious metals, "n" not about these markets.
event: "S" supply, production, outages, "P" OPEC or producer policy, "I" inventory data, "D" demand and consumption,
"M" macro, dollar, rates, central banks, "G" geopolitics, sanctions, conflict, "F" forecasts and analyst or fund views,
"R" report of a price move, "C" company news and everything else.
direction: "+" good for the price of that commodity, "-" bad, "0" neutral or unclear. For "R" use the direction of the reported move.
magnitude: "0" none, "1" small, "2" moderate, "3" large.
Judge only the text of the headline. Do not use knowledge of what happened later."""


def key(title: str) -> str:
    return hashlib.sha1(title.encode()).hexdigest()[:12]


def teacher_labels() -> pd.DataFrame:
    with resources.files("rangecast.llmdata").joinpath("teacher_labels.csv").open() as f:
        return pd.read_csv(f, dtype=str)


def labeled_headlines(headlines: pd.DataFrame) -> pd.DataFrame:
    if "time_utc" in headlines:
        titles = headlines.groupby("title", sort=False)["time_utc"].min().reset_index()
    else:
        titles = pd.DataFrame({"title": headlines["title"].drop_duplicates()})
    titles["key"] = titles["title"].map(key)
    return teacher_labels().merge(titles.drop_duplicates("key"), on="key", how="inner")


def label_with_endpoint(titles: list[str], url: str, model: str, batch: int = 40, timeout: int = 300) -> pd.DataFrame:
    rows = []
    for start in range(0, len(titles), batch):
        chunk = titles[start : start + batch]
        lines = "\n".join(f"{start + i}\t{t}" for i, t in enumerate(chunk))
        body = json.dumps({"model": model, "temperature": 0, "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": lines}]}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = json.loads(resp.read())["choices"][0]["message"]["content"]
        for line in text.splitlines():
            try:
                obj = json.loads(line.strip().strip(","))
            except json.JSONDecodeError:
                continue
            i = int(obj.get("id", -1))
            if start <= i < start + len(chunk):
                rows.append({"key": key(titles[i]), **{h: str(obj.get(h, "")) for h in HEADS}})
    out = pd.DataFrame(rows)
    ok = np.logical_and.reduce([out[h].isin(v) for h, v in HEADS.items()]) if len(out) else []
    return out[ok].drop_duplicates("key").reset_index(drop=True)


class Vocab:
    def __init__(self, titles, vectors: dict, min_count: int = 1):
        counts: dict[str, int] = {}
        for t in titles:
            for w in tokens(t):
                counts[w] = counts.get(w, 0) + 1
        words = sorted(w for w, c in counts.items() if c >= min_count)
        self.index = {w: i + 2 for i, w in enumerate(words)}
        dim = len(next(iter(vectors.values())))
        self.matrix = np.zeros((len(words) + 2, dim), np.float32)
        rng = np.random.default_rng(0)
        for w, i in self.index.items():
            self.matrix[i] = vectors[w] if w in vectors else rng.normal(0, 0.1, dim)

    def encode(self, titles, length: int = 24) -> tuple[np.ndarray, np.ndarray]:
        ids = np.zeros((len(titles), length), np.int64)
        for r, t in enumerate(titles):
            seq = [self.index.get(w, 1) for w in tokens(t)][:length]
            ids[r, : len(seq)] = seq
        return ids, ids > 0


class Tagger(nn.Module):
    def __init__(self, matrix: np.ndarray, width: int = 64, layers: int = 2, heads: int = 4, length: int = 24):
        super().__init__()
        dim = matrix.shape[1]
        self.embed = nn.Embedding.from_pretrained(torch.from_numpy(matrix), freeze=True, padding_idx=0)
        self.inp = nn.Linear(dim, width)
        self.pos = nn.Parameter(torch.zeros(1, length, width))
        block = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.2, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.heads = nn.ModuleDict({h: nn.Linear(2 * width, len(v)) for h, v in HEADS.items()})

    def forward(self, ids, mask):
        x = self.inp(self.embed(ids)) + self.pos[:, : ids.shape[1]]
        x = self.encoder(x, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        top = x.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        z = torch.cat([mean, top], 1)
        return {h: layer(z) for h, layer in self.heads.items()}


@dataclass
class Student:
    epochs: int = 60
    lr: float = 2e-3
    weight_decay: float = 1e-2
    batch: int = 64
    seeds: tuple = (0, 1, 2)
    nets: list = field(default_factory=list)

    def fit(self, titles, labels: pd.DataFrame, vectors: dict, vocab_titles=None):
        torch.set_num_threads(2)
        self.vocab = Vocab(list(vocab_titles if vocab_titles is not None else titles), vectors)
        ids, mask = (torch.from_numpy(a) for a in self.vocab.encode(list(titles)))
        y = {h: torch.tensor(labels[h].map({c: i for i, c in enumerate(v)}).to_numpy(), dtype=torch.long) for h, v in HEADS.items()}
        self.nets = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            net = Tagger(self.vocab.matrix)
            opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=self.lr, weight_decay=self.weight_decay)
            steps = self.epochs * math.ceil(len(ids) / self.batch)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
            for _ in range(self.epochs):
                net.train()
                order = torch.randperm(len(ids))
                for b in range(0, len(ids), self.batch):
                    idx = order[b : b + self.batch]
                    out = net(ids[idx], mask[idx])
                    loss = sum(nn.functional.cross_entropy(out[h], y[h][idx], label_smoothing=0.05) for h in HEADS)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()
            net.eval()
            self.nets.append(net)
        return self

    def predict(self, titles, batch: int = 4096) -> dict[str, np.ndarray]:
        titles = list(titles)
        out = {h: [] for h in HEADS}
        with torch.no_grad():
            for b in range(0, len(titles), batch):
                ids, mask = (torch.from_numpy(a) for a in self.vocab.encode(titles[b : b + batch]))
                probs = [{h: torch.softmax(v, 1) for h, v in net(ids, mask).items()} for net in self.nets]
                for h in HEADS:
                    out[h].append(torch.stack([p[h] for p in probs]).mean(0).numpy())
        return {h: np.concatenate(v) if v else np.zeros((0, len(HEADS[h]))) for h, v in out.items()}


def keyword_baseline(titles) -> dict[str, np.ndarray]:
    from .news import TOPICS
    from .text import DOWN, UP

    out = {}
    com = np.zeros((len(titles), len(COMMODITY)))
    dire = np.zeros((len(titles), len(DIRECTION)))
    for i, t in enumerate(titles):
        hit = [g for g, r in TOPICS.items() if r.search(t)]
        com[i, COMMODITY.index(GROUP_CODE[hit[0]]) if hit else 3] = 1
        s = np.sign(len(UP.findall(t.lower())) - len(DOWN.findall(t.lower())))
        dire[i, int(s) + 1] = 1
    out["commodity"], out["direction"] = com, dire
    return out


def scores(probs: dict, labels: pd.DataFrame, heads=tuple(HEADS)) -> dict:
    res = {}
    for h in heads:
        y = labels[h].map({c: i for i, c in enumerate(HEADS[h])}).to_numpy()
        pred = probs[h].argmax(1)
        f1 = []
        for c in range(len(HEADS[h])):
            tp, fp, fn = np.sum((pred == c) & (y == c)), np.sum((pred == c) & (y != c)), np.sum((pred != c) & (y == c))
            if tp + fn:
                f1.append(2 * tp / max(2 * tp + fp + fn, 1))
        res[f"{h}_accuracy"] = float(np.mean(pred == y))
        res[f"{h}_macro_f1"] = float(np.mean(f1))
    return res


def cross_validate(labeled: pd.DataFrame, vectors: dict, vocab_titles, folds: int = 5, **kw) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(labeled)) % folds
    rows = []
    for k in range(folds):
        tr, te = labeled[fold != k], labeled[fold == k]
        student = Student(**kw).fit(tr["title"], tr, vectors, vocab_titles)
        rows.append({"model": "student", **scores(student.predict(te["title"]), te)})
        rows.append({"model": "keywords", **scores(keyword_baseline(list(te["title"])), te, ("commodity", "direction"))})
        rows.append({"model": "majority", **scores({h: np.tile(np.eye(len(v))[tr[h].map({c: i for i, c in enumerate(v)}).mode()[0]], (len(te), 1)) for h, v in HEADS.items()}, te)})
    return pd.DataFrame(rows).groupby("model", sort=False).mean().reset_index()


def headline_scores(probs: dict, group: str) -> np.ndarray:
    com = probs["commodity"][:, COMMODITY.index(GROUP_CODE[group])]
    ev = probs["event"]
    direction = probs["direction"][:, 2] - probs["direction"][:, 0]
    magnitude = probs["magnitude"] @ np.arange(len(MAGNITUDE))
    news = ev[:, [EVENT.index(e) for e in NEWS_EVENTS]].sum(1)
    move = ev[:, EVENT.index("R")]
    return np.column_stack([com, com * news * direction, com * move * direction, com * magnitude, com * news, com * move, com[:, None] * ev[:, [EVENT.index(e) for e in NEWS_EVENTS]]])


FEATURES = ["relevance", "news_tone", "move_tone", "intensity", "news_share", "move_share", *[f"event_{e}" for e in NEWS_EVENTS]]


def doc_features(docs: pd.DataFrame, student: Student, span: int = 20) -> np.ndarray:
    from .text import sentences

    lines, owner = [], []
    for i, t in enumerate(docs["text"]):
        s = sentences(t)
        lines += s
        owner += [i] * len(s)
    probs = student.predict(lines)
    owner = np.asarray(owner)
    group = docs["kind"].str.split("_").str[-1].map(lambda g: g if g in GROUP_CODE else "oil").to_numpy()
    out = np.zeros((len(docs), len(FEATURES) + 2))
    for g in np.unique(group):
        rows = np.flatnonzero(group[owner] == g)
        per = headline_scores({h: p[rows] for h, p in probs.items()}, g)
        df = pd.DataFrame(per).groupby(owner[rows]).mean()
        out[df.index.to_numpy(), : len(FEATURES)] = df.to_numpy()
    out[:, len(FEATURES)] = np.log1p(np.bincount(owner, minlength=len(docs)))
    tone = pd.Series(out[:, 1])
    prior = tone.groupby(docs["kind"].to_numpy()).transform(lambda x: x.shift(1).ewm(span=span, min_periods=1).mean()).fillna(0.0)
    out[:, len(FEATURES) + 1] = tone - prior
    return out.astype(np.float32)
