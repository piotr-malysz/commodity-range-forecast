"""Pretrained sentence encoders (Hugging Face) in place of the frozen-GloVe student of the headline tagger.

Same teacher labels and the same five folds as `llm.cross_validate`:

  frozen:<model>    mean-pooled token embeddings of the pretrained encoder, one regularised logistic head per label
  finetune:<model>  the encoder fine-tuned end to end with four classification heads (summed cross-entropy)

Needs `transformers` (installed with the `foundation` extra).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import llm

HEADS = llm.HEADS
MAX_TOKENS = 48


def folds(n: int, k: int = 5) -> np.ndarray:
    return np.random.default_rng(0).permutation(n) % k      # the folds of llm.cross_validate


def _labels(df: pd.DataFrame, head: str) -> np.ndarray:
    return df[head].map({c: i for i, c in enumerate(HEADS[head])}).to_numpy()


def _pool(hidden, mask):
    m = mask.unsqueeze(-1).float()
    return (hidden * m).sum(1) / m.sum(1)


def cv_frozen(df: pd.DataFrame, model_name: str, batch: int = 64) -> pd.Series:
    import torch
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).eval()
    titles = df["title"].tolist()
    with torch.no_grad():
        parts = []
        for i in range(0, len(titles), batch):
            b = tok(titles[i:i + batch], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
            parts.append(_pool(enc(**b).last_hidden_state, b["attention_mask"]).numpy())
    X = np.vstack(parts)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    f = folds(len(df))
    rows = []
    for k in range(5):
        tr, te = f != k, f == k
        probs = {}
        for h in HEADS:
            y = _labels(df, h)
            clf = LogisticRegression(C=0.05, max_iter=3000).fit(X[tr], y[tr])
            p = np.zeros((te.sum(), len(HEADS[h])))
            p[:, clf.classes_] = clf.predict_proba(X[te])
            probs[h] = p
        rows.append(llm.scores(probs, df[te]))
    return pd.DataFrame(rows).mean()


def cv_finetune(df: pd.DataFrame, model_name: str, epochs: int = 4, lr: float = 4e-5, batch: int = 16, log=print) -> pd.Series:
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    class Tagger(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(model_name)
            self.drop = nn.Dropout(0.1)
            self.heads = nn.ModuleDict({h: nn.Linear(self.enc.config.hidden_size, len(v)) for h, v in HEADS.items()})

        def forward(self, **b):
            z = self.drop(_pool(self.enc(**b).last_hidden_state, b["attention_mask"]))
            return {h: head(z) for h, head in self.heads.items()}

    tok = AutoTokenizer.from_pretrained(model_name)
    f = folds(len(df))
    Y = {h: torch.tensor(_labels(df, h)) for h in HEADS}
    titles = df["title"].tolist()
    rows = []
    for k in range(5):
        torch.manual_seed(k)
        rng = np.random.default_rng(k)
        tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
        model = Tagger()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(tr) / batch)), pct_start=0.1)
        for _ in range(epochs):
            model.train()
            order = tr[rng.permutation(len(tr))]
            for i in range(0, len(order), batch):
                idx = order[i:i + batch]
                out = model(**tok([titles[j] for j in idx], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"))
                loss = sum(nn.functional.cross_entropy(out[h], Y[h][idx]) for h in HEADS)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        model.eval()
        probs = {h: [] for h in HEADS}
        with torch.no_grad():
            for i in range(0, len(te), 64):
                idx = te[i:i + 64]
                out = model(**tok([titles[j] for j in idx], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"))
                for h in HEADS:
                    probs[h].append(torch.softmax(out[h], -1).numpy())
        rows.append(llm.scores({h: np.vstack(v) for h, v in probs.items()}, df.iloc[te]))
        log(f"{model_name} fold {k}: direction {rows[-1]['direction_accuracy']:.3f}, event {rows[-1]['event_accuracy']:.3f}")
    return pd.DataFrame(rows).mean()


def run(df: pd.DataFrame, specs: list[str], log=print) -> pd.DataFrame:
    res = {}
    for spec in specs:
        kind, name = spec.split(":", 1)
        res[spec] = cv_frozen(df, name) if kind == "frozen" else cv_finetune(df, name, log=log)
    return pd.DataFrame(res).T.rename_axis("model").reset_index()
