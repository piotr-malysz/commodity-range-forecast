from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from torch import nn

from .features import EXTRA, SEQUENCE, TABULAR, TARGETS, TAUS, sequences

N_TAU = len(TAUS)


def pinball(y: np.ndarray, q: np.ndarray, taus=TAUS) -> np.ndarray:
    diff = y[:, None] - q
    t = np.asarray(taus)[None, :]
    return np.maximum(t * diff, (t - 1.0) * diff)


class Empirical:
    name = "empirical"

    def fit(self, train: pd.DataFrame):
        self.q = {t: np.quantile(train[t], TAUS) for t in TARGETS}
        return self

    def predict(self, df: pd.DataFrame) -> dict:
        return {t: np.tile(self.q[t], (len(df), 1)) for t in TARGETS}


class Unscaled:
    name = "unscaled"

    def fit(self, train: pd.DataFrame):
        self.q = {t: np.quantile(train[t] * train["sigma"], TAUS) for t in TARGETS}
        return self

    def predict(self, df: pd.DataFrame) -> dict:
        s = df["sigma"].to_numpy(float)[:, None]
        return {t: np.tile(self.q[t], (len(df), 1)) / s for t in TARGETS}


class HarQuantile:
    name = "har_quantile"

    def __init__(self, columns: list[str] | None = None, market_effects: bool = False):
        self.columns = list(columns or TABULAR)
        self.market_effects = market_effects

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.columns].to_numpy(float)
        if self.market_effects:
            # one intercept per market (the first market is the base); unknown markets get the base intercept
            dummies = [(df["market"].to_numpy() == m).astype(float) for m in self.markets[1:]]
            X = np.column_stack([X, *dummies]) if dummies else X
        return sm.add_constant(X, has_constant="add")

    def fit(self, train: pd.DataFrame):
        self.markets = sorted(train["market"].unique())
        X = self._X(train)
        self.coef = {}
        for t in TARGETS:
            y = train[t].to_numpy(float)
            cols = []
            for tau in TAUS:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cols.append(sm.QuantReg(y, X).fit(q=tau, max_iter=2000).params)
            self.coef[t] = np.column_stack(cols)
        return self

    def predict(self, df: pd.DataFrame) -> dict:
        X = self._X(df)
        return {t: np.sort(X @ self.coef[t], axis=1) for t in TARGETS}


class BoostedQuantile:
    """Gradient-boosted trees with the pinball loss, one model per target and quantile (scikit-learn), with the
    market as a categorical feature. Quantiles are sorted after prediction."""

    name = "gbm_quantile"

    def __init__(self, columns: list[str] | None = None, max_iter: int = 300, learning_rate: float = 0.05, max_leaf_nodes: int = 15, min_samples_leaf: int = 200):
        self.columns = list(columns or TABULAR)
        self.params = dict(max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf, l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=0)

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        code = df["market"].map(self.markets).fillna(-1).to_numpy(float)
        return np.column_stack([df[self.columns].to_numpy(float), code])

    def fit(self, train: pd.DataFrame):
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.markets = {m: i for i, m in enumerate(sorted(train["market"].unique()))}
        X = self._X(train)
        cat = [False] * len(self.columns) + [True]
        self.models = {t: [HistGradientBoostingRegressor(loss="quantile", quantile=tau, categorical_features=cat, **self.params).fit(X, train[t].to_numpy(float)) for tau in TAUS] for t in TARGETS}
        return self

    def predict(self, df: pd.DataFrame) -> dict:
        X = self._X(df)
        return {t: np.sort(np.column_stack([m.predict(X) for m in self.models[t]]), axis=1) for t in TARGETS}


class QuantileHead(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.out = nn.Linear(width, len(TARGETS) * N_TAU)

    def forward(self, z):
        raw = self.out(z).view(-1, len(TARGETS), N_TAU)
        base = raw[..., :1]
        steps = nn.functional.softplus(raw[..., 1:])
        return torch.cat([base, base + torch.cumsum(steps, dim=-1)], dim=-1)


class Net(nn.Module):
    def __init__(self, n_markets: int, n_tab: int, kind: str, width: int = 64, seq_features: int = len(SEQUENCE)):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(n_markets, 4)
        rec = 0
        if kind == "gru":
            self.gru = nn.GRU(seq_features, 32, batch_first=True)
            rec = 32
        self.trunk = nn.Sequential(nn.Linear(n_tab + 4 + rec, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, width), nn.GELU())
        self.head = QuantileHead(width)

    def forward(self, tab, market, seq=None):
        parts = [tab, self.embed(market)]
        if self.kind == "gru":
            _, h = self.gru(seq)
            parts.append(h[-1])
        return self.head(self.trunk(torch.cat(parts, dim=1)))


@dataclass
class TorchModel:
    kind: str = "mlp"
    seq_len: int = 40
    epochs: int = 60
    batch: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6
    seeds: tuple = (0, 1)
    columns: list = field(default_factory=lambda: list(TABULAR))
    nets: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"torch_{self.kind}"

    def _tensors(self, df: pd.DataFrame, feat: pd.DataFrame):
        tab = torch.tensor((df[self.columns].to_numpy(float) - self.mean) / self.std, dtype=torch.float32)
        market = torch.tensor(df["market"].map(self.markets).fillna(0).to_numpy(int), dtype=torch.long)
        seq = torch.tensor(sequences(feat, df.index.to_numpy(), self.seq_len)) if self.kind == "gru" else None
        return tab, market, seq

    def fit(self, train: pd.DataFrame, feat: pd.DataFrame):
        torch.set_num_threads(2)
        self.markets = {m: i for i, m in enumerate(sorted(feat["market"].unique()))}
        self.mean = train[self.columns].mean().to_numpy(float)
        self.std = train[self.columns].std().replace(0, 1).to_numpy(float)
        order = train.sort_values("date")
        cut = int(len(order) * 0.85)
        fit_df, val_df = order.iloc[:cut], order.iloc[cut:]
        tr, va = self._tensors(fit_df, feat), self._tensors(val_df, feat)
        ytr = torch.tensor(fit_df[list(TARGETS)].to_numpy(float), dtype=torch.float32)
        yva = torch.tensor(val_df[list(TARGETS)].to_numpy(float), dtype=torch.float32)
        taus = torch.tensor(TAUS, dtype=torch.float32)
        self.nets = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            net = Net(len(self.markets), len(self.columns), self.kind)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            best, best_state, wait = np.inf, None, 0
            n = len(ytr)
            gen = torch.Generator().manual_seed(seed)
            for _ in range(self.epochs):
                net.train()
                perm = torch.randperm(n, generator=gen)
                for s in range(0, n, self.batch):
                    idx = perm[s : s + self.batch]
                    pred = net(tr[0][idx], tr[1][idx], None if tr[2] is None else tr[2][idx])
                    loss = _loss(pred, ytr[idx], taus)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = float(_loss(net(*va), yva, taus))
                if v < best - 1e-5:
                    best, best_state, wait = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            net.load_state_dict(best_state)
            net.eval()
            self.nets.append(net)
        return self

    def predict(self, df: pd.DataFrame, feat: pd.DataFrame) -> dict:
        tab, market, seq = self._tensors(df, feat)
        with torch.no_grad():
            out = torch.stack([net(tab, market, seq) for net in self.nets]).mean(0).numpy()
        return {t: out[:, k, :] for k, t in enumerate(TARGETS)}


def _loss(pred, y, taus):
    diff = y[:, :, None] - pred
    return torch.maximum(taus * diff, (taus - 1.0) * diff).mean()


class Ensemble:
    """Equal-weight average of the quantiles of the HAR regression, the MLP and the boosted trees (on all features),
    all with event flags. Averaging quantiles of calibrated forecasts keeps them calibrated and lowers the loss when
    the members make different errors."""

    name = "ensemble"

    def __init__(self):
        self.members = [HarQuantile(), TorchModel(kind="mlp"), BoostedQuantile(TABULAR + EXTRA)]

    def fit(self, train: pd.DataFrame, feat: pd.DataFrame):
        for m in self.members:
            m.fit(train, feat) if isinstance(m, TorchModel) else m.fit(train)
        return self

    def predict(self, df: pd.DataFrame, feat: pd.DataFrame) -> dict:
        preds = [m.predict(df, feat) if isinstance(m, TorchModel) else m.predict(df) for m in self.members]
        return {t: np.sort(np.mean([p[t] for p in preds], axis=0), axis=1) for t in TARGETS}
