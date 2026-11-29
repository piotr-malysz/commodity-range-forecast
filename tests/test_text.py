import numpy as np
import pandas as pd
import torch

from rangecast import features, text, textmodel


def _docs():
    return pd.DataFrame(
        {
            "release": pd.to_datetime(["2010-01-27", "2010-02-17", "2010-03-16"]),
            "kind": ["statement", "minutes", "statement"],
            "text": [
                "The Committee decided to keep the target range. Inflation remains low and stable.",
                "Participants discussed the outlook for growth. Several members saw downside risks to employment.",
                "The Committee decided to raise the target range. Inflation has moved up and remains elevated.",
            ],
        }
    ).assign(doc_id=[0, 1, 2])


def test_clean_removes_boilerplate_and_fixes_encoding():
    raw = "For release at 2:00 p.m. EDT\nRates were held at 3â\x80\x934 percent.\nFor media inquiries, please email us."
    out = text.clean(raw)
    assert "release at" not in out and "media" not in out
    assert "3-4 percent" in out
    assert text.clean("Rate at 4\u00e2\x80\x911/4 percent, \u00e2\x80\x9cfirm\u00e2\x80\x9d, \u00e9t\u00e9") == 'Rate at 4-1/4 percent, "firm", \u00e9t\u00e9'


def test_encode_aligns_sentences_and_mask():
    docs = _docs()
    vocab = {w: np.ones(4, np.float32) * (i + 1) for i, w in enumerate(["committee", "inflation", "growth", "risks", "range"])}
    enc = text.encode(docs, vocab, max_sentences=5)
    assert enc.sentences.shape == (3, 5, 4)
    assert enc.mask.sum(axis=1).tolist() == [len(t) for t in enc.texts]
    assert enc.novelty[2] < 1.0


def test_event_rows_map_release_to_trading_day():
    feat = pd.DataFrame({"market": "X", "date": pd.bdate_range("2010-01-25", periods=60)})
    rows = text.event_rows(feat, _docs())
    assert feat.loc[rows["row"], "date"].dt.strftime("%Y-%m-%d").tolist() == ["2010-01-27", "2010-02-17", "2010-03-16"]


def test_adjuster_starts_at_base_and_keeps_quantiles_ordered():
    base = {t: np.sort(np.random.default_rng(0).normal(size=(5, len(features.TAUS))), axis=1) for t in features.TARGETS}
    out = textmodel.apply(base, np.zeros((5, 5)))
    for t in features.TARGETS:
        assert np.allclose(out[t], base[t])
    moved = textmodel.apply(base, np.tile([0.3, 0.5, -0.2, -0.4, 0.0], (5, 1)))
    assert all(np.all(np.diff(moved[t], axis=1) >= 0) for t in features.TARGETS)


def test_attention_ignores_padding():
    att = textmodel.SentenceAttention(4, 2)
    sent = torch.randn(2, 6, 4)
    mask = torch.tensor([[True, True, False, False, False, False], [True] * 6])
    _, w = att(sent, mask)
    assert torch.allclose(w.sum(1), torch.ones(2))
    assert torch.all(w[0, 2:] == 0)


def test_sentences_keep_abbreviations():
    out = text.sentences("The implications for the U.S. economy are uncertain. Inflation remains low and stable.")
    assert len(out) == 2 and out[0].startswith("The implications")
