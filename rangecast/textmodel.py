from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from .features import TARGETS, TAUS

MEDIAN = TAUS.index(0.5)


class SentenceAttention(nn.Module):
    def __init__(self, dim: int, out: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, 32), nn.Tanh(), nn.Linear(32, 1))
        self.proj = nn.Linear(dim, out)

    def forward(self, sent, mask):
        s = self.score(sent).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(s, dim=1) * mask.any(dim=1, keepdim=True)
        return self.proj((w.unsqueeze(-1) * sent).sum(1)), w


class Adjuster(nn.Module):
    def __init__(self, n_markets: int, n_side: int, doc_dim: int, text: str, width: int = 32):
        super().__init__()
        self.text = text
        self.embed = nn.Embedding(n_markets, 3)
        self.encoder = SentenceAttention(doc_dim, 8) if text == "attention" else None
        text_dim = {"attention": 8, "vector": doc_dim, "none": 0}[text]
        self.body = nn.Sequential(nn.Linear(3 + n_side + text_dim, width), nn.GELU(), nn.Dropout(0.2))
        self.out = nn.Linear(width, 2 * len(TARGETS) + 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, market, side, doc_vec=None, sent=None, mask=None, doc_index=None):
        parts = [self.embed(market), side]
        if self.text == "attention":
            parts.append(self.encoder(sent, mask)[0][doc_index])
        elif self.text == "vector":
            parts.append(doc_vec)
        return self.out(self.body(torch.cat(parts, dim=1)))


def apply(base: dict, raw: np.ndarray) -> dict:
    out = {}
    for k, t in enumerate(TARGETS):
        q = base[t]
        med = q[:, MEDIAN : MEDIAN + 1]
        shift, log_scale = raw[:, 2 * k : 2 * k + 1], np.clip(raw[:, 2 * k + 1 : 2 * k + 2], -1.5, 1.5)
        out[t] = med + shift + np.exp(log_scale) * (q - med)
    return out


def _pinball(q, y, taus):
    diff = y.unsqueeze(-1) - q
    return torch.maximum(taus * diff, (taus - 1.0) * diff).mean()


@dataclass
class TextAdjuster:
    text: str = "attention"
    epochs: int = 300
    lr: float = 1e-3
    weight_decay: float = 0.1
    patience: int = 30
    direction_weight: float = 0.2
    seeds: tuple = (0, 1, 2)
    nets: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"text_{self.text}"

    def _inputs(self, rows: pd.DataFrame, docs_vec: np.ndarray | None, enc) -> dict:
        side = torch.tensor((rows[self.side_cols].to_numpy(float) - self.mean) / self.std, dtype=torch.float32)
        market = torch.tensor(rows["market"].map(self.markets).fillna(0).to_numpy(int), dtype=torch.long)
        ids = rows["doc_id"].to_numpy(int)
        out = {"market": market, "side": side}
        if self.text == "attention":
            uniq, index = np.unique(ids, return_inverse=True)
            out["sent"] = torch.from_numpy(enc.sentences[uniq])
            out["mask"] = torch.from_numpy(enc.mask[uniq])
            out["doc_index"] = torch.from_numpy(index.astype(np.int64))
        elif self.text == "vector":
            out["doc_vec"] = torch.tensor(docs_vec[ids], dtype=torch.float32)
        return out

    def _base(self, rows: pd.DataFrame) -> dict:
        return {t: rows[[f"base:{t}:{tau}" for tau in TAUS]].to_numpy(float) for t in TARGETS}

    def fit(self, train: pd.DataFrame, side_cols: list[str], enc=None, docs_vec: np.ndarray | None = None):
        torch.set_num_threads(2)
        self.side_cols = list(side_cols)
        self.markets = {m: i for i, m in enumerate(sorted(train["market"].unique()))}
        self.mean = train[self.side_cols].mean().to_numpy(float)
        self.std = train[self.side_cols].std().replace(0, 1).to_numpy(float)
        order = train.sort_values("date")
        cut = int(len(order) * 0.8)
        parts = (order.iloc[:cut], order.iloc[cut:])
        tensors = []
        for p in parts:
            base = self._base(p)
            tensors.append(
                (
                    self._inputs(p, docs_vec, enc),
                    torch.tensor(np.stack([base[t] for t in TARGETS], 1), dtype=torch.float32),
                    torch.tensor(p[list(TARGETS)].to_numpy(float), dtype=torch.float32),
                    torch.tensor((p["next_return"] > 0).to_numpy(float), dtype=torch.float32),
                )
            )
        taus = torch.tensor(TAUS, dtype=torch.float32)
        self.nets = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            doc_dim = enc.sentences.shape[-1] if self.text == "attention" else (docs_vec.shape[1] if docs_vec is not None else 0)
            net = Adjuster(len(self.markets), len(self.side_cols), doc_dim, self.text)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            best, state, wait = np.inf, None, 0
            for _ in range(self.epochs):
                net.train()
                loss = self._loss(net, *tensors[0], taus)
                opt.zero_grad()
                loss.backward()
                opt.step()
                net.eval()
                with torch.no_grad():
                    v = float(self._loss(net, *tensors[1], taus))
                if v < best - 1e-6:
                    best, state, wait = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            net.load_state_dict(state)
            net.eval()
            self.nets.append(net)
        return self

    def _loss(self, net, inputs, base, y, up, taus):
        raw = net(**inputs)
        med = base[:, :, MEDIAN : MEDIAN + 1]
        shift = raw[:, 0 : 2 * len(TARGETS) : 2].unsqueeze(-1)
        scale = torch.exp(torch.clamp(raw[:, 1 : 2 * len(TARGETS) : 2], -1.5, 1.5)).unsqueeze(-1)
        q = med + shift + scale * (base - med)
        bce = nn.functional.binary_cross_entropy_with_logits(raw[:, -1], up)
        return _pinball(q, y, taus) + self.direction_weight * bce

    def predict(self, rows: pd.DataFrame, enc=None, docs_vec: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
        inputs = self._inputs(rows, docs_vec, enc)
        with torch.no_grad():
            raw = torch.stack([net(**inputs) for net in self.nets]).mean(0).numpy()
        return apply(self._base(rows), raw), 1.0 / (1.0 + np.exp(-raw[:, -1]))


def attention_weights(model: TextAdjuster, enc, doc_ids: np.ndarray) -> np.ndarray:
    sent = torch.tensor(enc.sentences[doc_ids])
    mask = torch.tensor(enc.mask[doc_ids])
    with torch.no_grad():
        return torch.stack([net.encoder(sent, mask)[1] for net in model.nets]).mean(0).numpy()
