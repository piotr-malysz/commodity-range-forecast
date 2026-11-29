from __future__ import annotations

import pickle
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_DIR, Source, download

REUTERS_REPO = "https://github.com/mike0sv/Reuters-full-data-set"
REUTERS_COMMIT = "f364f74ff3ac1652f16ac9127405684d000230b7"
REUTERS_FILE = "reuters_commodity_headlines.csv.gz"
MARKETWATCH_GOLD = Source(
    "marketwatch_gold_headlines.csv",
    "https://raw.githubusercontent.com/sm-aparna/Gold-Price-Prediction-using-Natural-Language-Processing/3a1651f3a6ddb4eaf1894870137a2048de939bc5/news_data%20(1).csv",
    "601aadb7688035bd471d840883db5581a078fc7e2cb32e0a0efbd2878a6470df",
    "text",
)

GROUPS = {"oil": ("CL", "BZ", "HO", "RB"), "gas": ("NG",), "gold": ("GC",)}
CUTOFF = {"oil": "14:30", "gas": "14:30", "gold": "13:30"}
PREOPEN = "08:00"
TOPICS = {
    "oil": re.compile(r"\b(oil|crude|brent|wti|opec|gasoline|diesel|heating oil|distillates?|refiner(y|ies)|barrels?|bpd)\b", re.I),
    "gas": re.compile(r"\b(natural gas|nat ?gas|lng|gas (prices|futures|storage|inventor\w+))\b", re.I),
    "gold": re.compile(r"\b(gold|bullion|precious metals?)\b", re.I),
}
NOISE = re.compile(
    r"(\bREG\b|^TEXT-|^BRIEF-|research and markets|press release|announces|intersects|drill|g/t|gpt|\bmetres\b|\bgrams\b|placement|"
    r"form 8\.3|stock options|quarter(ly)? results|olymp|medal|(win|wins|won|grab|grabs|takes|took) gold|\bgold (medal|cup|coast|card|rush)\b|"
    r"goldman|golden|world cup|crude steel|(fish|olive|palm|vegetable|essential|cbd|hemp|coconut|cooking|soy) ?oil|\bsoyoil\b|"
    r"(gold|mining|mines|resources|minerals|exploration) (corp|inc|ltd|limited|plc)\b)",
    re.I,
)
STAMP = re.compile(r"^(\d{8})\D*(\d{1,2}:\d{2}) ?([AP]M) ?(UTC|EST|EDT|GMT)")
OFFSET = {"UTC": 0, "GMT": 0, "EST": -5, "EDT": -4}


class _DataOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def read_day(path: Path) -> list[dict]:
    with open(path, "rb") as f:
        day = _DataOnly(f, encoding="latin1").load()
    if not isinstance(day, list):
        raise ValueError(f"{path} is not a list of headlines")
    return [n for n in day if isinstance(n, dict)]


def timestamp(raw: str) -> pd.Timestamp | None:
    m = STAMP.match(str(raw).replace("\xc2", " ").replace("\xa0", " "))
    if not m:
        return None
    local = pd.to_datetime(f"{m.group(1)} {m.group(2)} {m.group(3)}", format="%Y%m%d %I:%M %p")
    return local - pd.Timedelta(hours=OFFSET[m.group(4)])


def topics(title: str) -> list[str]:
    if NOISE.search(title):
        return []
    return [k for k, r in TOPICS.items() if r.search(title)]


def build_reuters(clone: Path, folder: Path = DATA_DIR, check_commit: bool = True) -> Path:
    clone = Path(clone)
    if check_commit:
        head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        if head != REUTERS_COMMIT:
            raise ValueError(f"{clone} is at {head}, expected {REUTERS_COMMIT}")
    rows = []
    for path in sorted((clone / "data").glob("*.pkl")):
        for n in read_day(path):
            title = " ".join(str(n.get("title", "")).split())
            if not title or "pressRelease" in str(n.get("href", "")):
                continue
            found = topics(title)
            ts = timestamp(n.get("ts", "")) if found else None
            if ts is not None:
                rows.append((ts, "|".join(found), title))
    out = pd.DataFrame(rows, columns=["time_utc", "topics", "title"])
    out = out[~out.assign(day=out["time_utc"].dt.floor("D")).duplicated(["day", "topics", "title"])]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / REUTERS_FILE
    out.sort_values("time_utc").to_csv(path, index=False, compression="gzip")
    return path


def load_reuters(folder: Path = DATA_DIR) -> pd.DataFrame:
    path = folder / REUTERS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: clone {REUTERS_REPO} at {REUTERS_COMMIT} and run `rangecast news-build --reuters-dir <clone>`")
    df = pd.read_csv(path)
    df["time_utc"] = pd.to_datetime(df["time_utc"])
    return df


def load_marketwatch_gold(folder: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(download(MARKETWATCH_GOLD, folder))
    date = pd.to_datetime(df["Date"], format="%m/%d/%Y", errors="coerce")
    title = df["News"].astype(str).str.split().str.join(" ")
    out = pd.DataFrame({"time_utc": date + pd.Timedelta(hours=23, minutes=59) + pd.Timedelta(hours=5), "topics": "gold", "title": title})
    return out[date.notna() & (title.str.len() > 0)].drop_duplicates(["time_utc", "title"]).sort_values("time_utc").reset_index(drop=True)


def _at(dates: np.ndarray, clock: str) -> np.ndarray:
    hh, mm = (int(x) for x in clock.split(":"))
    local = pd.DatetimeIndex(dates) + pd.Timedelta(hours=hh, minutes=mm)
    return local.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC").tz_localize(None).to_numpy()


def windows(dates: np.ndarray, group: str, window: str = "close") -> tuple[np.ndarray, np.ndarray]:
    cut = _at(dates, CUTOFF[group])
    if window == "close":
        start = np.concatenate([[cut[0] - np.timedelta64(4, "D")], cut[:-1]])
        return start, cut
    if window == "preopen":
        end = np.concatenate([_at(dates[1:], PREOPEN), np.array(["NaT"], dtype="datetime64[ns]")])
        return cut, end
    raise ValueError(window)


def assign(times: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    valid = ~np.isnat(end)
    k = np.searchsorted(end[valid], times, side="left")
    idx = np.flatnonzero(valid)
    out = np.full(len(times), -1)
    ok = k < valid.sum()
    pos = idx[k[ok]]
    hit = times[ok] > start[pos]
    out[np.flatnonzero(ok)[hit]] = pos[hit]
    return out


def daily_documents(feat: pd.DataFrame, headlines: pd.DataFrame, source: str, window: str = "close") -> pd.DataFrame:
    docs = []
    for group, markets in GROUPS.items():
        present = [m for m in markets if m in set(feat["market"])]
        sub = headlines[headlines["topics"].str.split("|").map(lambda t: group in t)]
        if not present or sub.empty:
            continue
        dates = np.sort(feat.loc[feat["market"] == present[0], "date"].unique())
        k = assign(sub["time_utc"].to_numpy(dtype="datetime64[ns]"), *windows(dates, group, window))
        sub = sub[k >= 0].assign(date=dates[k[k >= 0]])
        for date, g in sub.groupby("date", sort=True):
            docs.append({"release": pd.Timestamp(date), "kind": f"{source}_{group}", "markets": "|".join(present), "headlines": len(g), "text": "\n".join(g["title"])})
    out = pd.DataFrame(docs).sort_values(["release", "kind"]).reset_index(drop=True)
    out["doc_id"] = np.arange(len(out))
    return out
