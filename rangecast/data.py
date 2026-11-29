from __future__ import annotations

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data")


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str
    kind: str


SOURCES = (
    Source(
        "all_fuels_data.csv",
        "https://raw.githubusercontent.com/Ilnaroka2605/energy-analytics-dashboard/d445625348ebe3a5d462411c63e71b9ab8272279/data/raw/all_fuels_data.csv",
        "349e0df428ddfc22b67ff34f7896a81dbe3bb5849a9b8f50aef61d8bf11031e9",
        "long",
    ),
    Source(
        "tf_system_data_ohlc_gc1.csv",
        "https://raw.githubusercontent.com/ArturSepp/TrendFollowingSystems/6d886c6aa755ab28354ff99d95e2ed6f3ba872b6/src/trendfollowing/resources/futures/tf_system_data_ohlc_gc1.csv",
        "ae0178bd4311d30cca94545ed9d17607c99fe6241ac1096436df9db4f2eb8e71",
        "bloomberg:GC",
    ),
)

NAMES = {
    "CL": "WTI crude oil",
    "BZ": "Brent crude oil",
    "HO": "Heating oil",
    "RB": "RBOB gasoline",
    "NG": "Natural gas",
    "GC": "Gold",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(source: Source, folder: Path = DATA_DIR) -> Path:
    path = Path(folder) / source.name
    if path.exists() and sha256(path) == source.sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(source.url, timeout=120) as response, open(tmp, "wb") as fh:
        shutil.copyfileobj(response, fh)
    actual = sha256(tmp)
    if actual != source.sha256:
        tmp.unlink()
        raise ValueError(f"checksum mismatch for {source.url}: expected {source.sha256}, got {actual}")
    tmp.replace(path)
    return path


def _read(source: Source, path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    if source.kind == "long":
        df = raw.rename(columns={"ticker": "market"})[["market", "date", "open", "high", "low", "close"]]
        df["market"] = df["market"].str.replace("=F", "", regex=False)
    else:
        df = raw.rename(columns={"PX_OPEN": "open", "PX_HIGH": "high", "PX_LOW": "low", "PX_LAST": "close"})
        df["market"] = source.kind.split(":")[1]
        df = df[["market", "date", "open", "high", "low", "close"]]
    df["date"] = pd.to_datetime(df["date"])
    return df


def read_csv(path: Path, market: str | None = None) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [c.lower() for c in raw.columns]
    if "market" not in raw.columns:
        if market is None:
            raise ValueError("the file has no market column; pass a market name")
        raw["market"] = market
    raw["date"] = pd.to_datetime(raw["date"])
    return raw[["market", "date", "open", "high", "low", "close"]]


def clean(df: pd.DataFrame, start: str = "2000-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df[df["date"] >= start].copy()
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df = df.sort_values(["market", "date"]).drop_duplicates(["market", "date"], keep="last")
    bad = (df.high < df[["open", "close"]].max(axis=1) * (1 - 1e-9)) | (df.low > df[["open", "close"]].min(axis=1) * (1 + 1e-9)) | (df.high < df.low)
    flat = df.high <= df.low
    report = df.assign(inconsistent=bad, zero_range=flat & ~bad).groupby("market").agg(rows=("close", "size"), inconsistent=("inconsistent", "sum"), zero_range=("zero_range", "sum")).reset_index()
    df = df[~bad & ~flat].reset_index(drop=True)
    return df, report


def load(folder: Path = DATA_DIR, extra: list[pd.DataFrame] | None = None, start: str = "2000-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = [_read(s, download(s, folder)) for s in SOURCES]
    frames += extra or []
    return clean(pd.concat(frames, ignore_index=True), start)


def log_ratio(a, b) -> np.ndarray:
    return np.log(np.asarray(a, float) / np.asarray(b, float))
