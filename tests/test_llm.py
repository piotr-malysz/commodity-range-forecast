import numpy as np
import pandas as pd

from rangecast import llm


def _vectors():
    rng = np.random.default_rng(0)
    words = ["oil", "rises", "falls", "gold", "jumps", "slides", "opec", "cuts", "output", "gas", "storage", "build", "company", "names", "chief"]
    return {w: rng.normal(size=8).astype(np.float32) for w in words}


def _labels():
    rows = [
        ("Oil rises on supply fears", "o", "R", "+", "1"),
        ("Oil falls on demand worry", "o", "R", "-", "1"),
        ("Gold jumps as dollar slides", "a", "R", "+", "2"),
        ("Gold slides as dollar firms", "a", "R", "-", "1"),
        ("OPEC cuts output", "o", "P", "+", "2"),
        ("Gas storage build", "g", "I", "-", "1"),
        ("Company names new chief", "n", "C", "0", "0"),
    ] * 6
    return pd.DataFrame(rows, columns=["title", "commodity", "event", "direction", "magnitude"])


def test_teacher_labels_are_valid_codes():
    lab = llm.teacher_labels()
    assert len(lab) >= 1000 and lab["key"].is_unique
    for head, codes in llm.HEADS.items():
        assert lab[head].isin(codes).all()


def test_student_learns_and_returns_probabilities():
    lab = _labels()
    student = llm.Student(epochs=25, seeds=(0,)).fit(lab["title"], lab, _vectors())
    probs = student.predict(["Oil rises on supply fears", "Company names new chief"])
    for head, codes in llm.HEADS.items():
        assert probs[head].shape == (2, len(codes))
        assert np.allclose(probs[head].sum(1), 1, atol=1e-5)
    assert llm.scores(student.predict(lab["title"]), lab)["commodity_accuracy"] > 0.8


def test_doc_features_weight_by_commodity_and_direction():
    lab = _labels()
    student = llm.Student(epochs=25, seeds=(0,)).fit(lab["title"], lab, _vectors())
    docs = pd.DataFrame({"kind": ["x_oil", "x_oil", "x_gold"], "text": ["Oil rises on supply fears\nOPEC cuts output", "Oil falls on demand worry\nOil falls on demand worry", "Gold jumps as dollar slides"]})
    f = llm.doc_features(docs, student)
    assert f.shape == (3, len(llm.FEATURES) + 2)
    move = llm.FEATURES.index("move_tone")
    assert f[0, move] > 0 > f[1, move] and f[2, move] > 0
    assert np.isclose(f[1, -2], np.log1p(2))


def test_keys_are_stable():
    assert llm.key("Oil rises") == llm.key("Oil rises") and len(llm.key("x")) == 12


def test_labeled_headlines_keep_first_publication_time():
    lab = llm.teacher_labels().head(3)
    # headlines whose keys match two stored teacher labels
    heads = pd.DataFrame({"title": ["a", "a", "b"], "time_utc": pd.to_datetime(["2012-05-01", "2010-01-04", "2011-03-01"])})
    original = llm.key
    try:
        llm.key = lambda t: {"a": lab["key"].iloc[0], "b": lab["key"].iloc[1]}[t]
        out = llm.labeled_headlines(heads)
    finally:
        llm.key = original
    first = out.set_index("title")["time_utc"]
    assert first["a"] == pd.Timestamp("2010-01-04") and first["b"] == pd.Timestamp("2011-03-01")
