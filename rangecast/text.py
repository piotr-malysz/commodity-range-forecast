from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_DIR, Source, download

FOMC_TEXT = Source(
    "fomc_communications.csv",
    "https://raw.githubusercontent.com/vtasca/fed-statement-scraping/6ee8af5dde6e87d5e17256b7cf89b016cc6c7e54/communications.csv",
    "86cd92d9cba06fd0625890a823325d8cefe35820b648291b8f4c2916d40014bf",
    "text",
)
GLOVE = Source(
    "glove-wiki-gigaword-100.gz",
    "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz",
    "4934d4708bf3d65f28fc984dbbfa18af9cbd2505d166a7258a1a957808559b43",
    "embeddings",
)

BOILERPLATE = re.compile(
    r"(for media inquiries.*|implementation note issued.*|for release at.*|for immediate release.*|share\s*$|last update.*|release date:.*|"
    r"voting for (the|this) (fomc|monetary policy) action were.*|voting against (the|this) action.*)",
    re.IGNORECASE,
)
TOKEN = re.compile(r"[a-z]+(?:-[a-z]+)*")
MOJIBAKE = re.compile("[\u00c2-\u00f4][\u0080-\u00bf]{1,3}")
UP = re.compile(r"\b(rises?|rising|rose|gains?|gained|jumps?|jumped|climbs?|climbed|up|higher|rall(y|ies|ied)|surges?|surged|soars?|soared|rebounds?|rebounded|firms?|firmer|firmed|advances?|advanced|highs?|strengthens?|spikes?|spiked)\b")
DOWN = re.compile(r"\b(falls?|falling|fell|drops?|dropped|slides?|slid|slips?|slipped|down|lower|plunges?|plunged|tumbles?|tumbled|sinks?|sank|slumps?|slumped|weak|weaker|weakens?|declines?|declined|lows?|retreats?|retreated|eases?|eased|dips?|dipped|losses|loses|lost|slumping)\b")
SENTENCE = re.compile(r"(?<![A-Z]\.[A-Z]\.)(?<=[.!?])\s+")


def _decode(match: re.Match) -> str:
    try:
        return match.group(0).encode("latin-1").decode("utf-8")
    except UnicodeDecodeError:
        return match.group(0)


def _fix_encoding(text: str) -> str:
    text = MOJIBAKE.sub(_decode, text)
    return text.translate({0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2014: " - ", 0x2019: "'", 0x201C: '"', 0x201D: '"'})


def clean(text: str) -> str:
    text = _fix_encoding(str(text)).replace("\xa0", " ")
    lines = [ln.strip() for ln in text.splitlines()]
    keep = [ln for ln in lines if ln and not BOILERPLATE.match(ln)]
    return " ".join(keep)


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def sentences(text: str) -> list[str]:
    if "\n" in text:
        return [s for s in text.split("\n") if len(tokens(s)) >= 2]
    return [s for s in SENTENCE.split(text) if len(tokens(s)) >= 3]


def load_documents(folder: Path = DATA_DIR) -> pd.DataFrame:
    raw = pd.read_csv(download(FOMC_TEXT, folder))
    raw = raw[raw["Text"].notna() & raw["Type"].isin(["Statement", "Minute"])].copy()
    docs = pd.DataFrame(
        {
            "meeting": pd.to_datetime(raw["Date"]),
            "release": pd.to_datetime(raw["Release Date"]),
            "kind": raw["Type"].str.lower().map({"statement": "statement", "minute": "minutes"}),
            "text": raw["Text"].map(clean),
        }
    )
    docs = docs.sort_values(["release", "kind"]).reset_index(drop=True)
    docs["doc_id"] = np.arange(len(docs))
    return docs


def load_glove(folder: Path = DATA_DIR, vocab: set[str] | None = None) -> dict[str, np.ndarray]:
    path = download(GLOVE, folder)
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            word, rest = line.split(" ", 1)
            if vocab is None or word in vocab:
                out[word] = np.array(rest.split(), dtype=np.float32)
    return out


@dataclass
class Encoded:
    sentences: np.ndarray
    mask: np.ndarray
    novelty: np.ndarray
    length: np.ndarray
    texts: list
    tone: np.ndarray | None = None
    llm: np.ndarray | None = None


def encode(docs: pd.DataFrame, vectors: dict[str, np.ndarray], max_sentences: int = 400) -> Encoded:
    dim = len(next(iter(vectors.values())))
    sent = np.zeros((len(docs), max_sentences, dim), np.float32)
    mask = np.zeros((len(docs), max_sentences), bool)
    kept_all = []
    for i, text in enumerate(docs["text"]):
        rows, kept = [], []
        for s in sentences(text):
            vecs = [vectors[t] for t in tokens(s) if t in vectors]
            if vecs:
                rows.append(np.mean(vecs, axis=0))
                kept.append(s)
        if len(rows) > max_sentences:
            idx = np.linspace(0, len(rows) - 1, max_sentences).astype(int)
            rows, kept = [rows[k] for k in idx], [kept[k] for k in idx]
        if rows:
            sent[i, : len(rows)] = np.stack(rows)
            mask[i, : len(rows)] = True
        kept_all.append(kept)
    return Encoded(sent, mask, novelty(docs), np.log1p(docs["text"].map(lambda t: len(tokens(t))).to_numpy(float)), kept_all, tone(docs))


def tone(docs: pd.DataFrame) -> np.ndarray:
    out = np.zeros((len(docs), 3))
    for i, t in enumerate(docs["text"]):
        lines = sentences(t)
        if not lines:
            continue
        up = np.array([len(UP.findall(x.lower())) for x in lines], float)
        down = np.array([len(DOWN.findall(x.lower())) for x in lines], float)
        out[i] = [np.mean(np.sign(up - down)), np.mean(up > 0), np.mean(down > 0)]
    return out


def novelty(docs: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(docs))
    last: dict[str, set] = {}
    for i, (kind, text) in enumerate(zip(docs["kind"], docs["text"])):
        words = set(_bigrams(tokens(text)))
        prev = last.get(kind)
        out[i] = 1.0 - len(words & prev) / max(len(words | prev), 1) if prev else np.nan
        last[kind] = words
    return np.nan_to_num(out, nan=float(np.nanmean(out)) if np.isfinite(out).any() else 0.0)


def _bigrams(toks: list[str]) -> list[tuple[str, str]]:
    return list(zip(toks[:-1], toks[1:]))


def event_rows(feat: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    release = docs["release"].to_numpy(dtype="datetime64[ns]")
    allowed = docs["markets"].fillna("").str.split("|") if "markets" in docs else pd.Series([[]] * len(docs))
    for market, g in feat.groupby("market", sort=True):
        dates = g["date"].to_numpy(dtype="datetime64[ns]")
        use = np.array([not a or a == [""] or market in a for a in allowed])
        k = np.searchsorted(dates, release, side="left")
        ok = use & (k < len(dates))
        ok[ok] &= (dates[k[ok]] - release[ok]) <= np.timedelta64(3, "D")
        rows.append(pd.DataFrame({"row": g.index[k[ok]], "doc_id": docs["doc_id"].to_numpy()[ok], "kind": docs["kind"].to_numpy()[ok]}))
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["row", "doc_id"]).drop_duplicates("row", keep="last").reset_index(drop=True)
