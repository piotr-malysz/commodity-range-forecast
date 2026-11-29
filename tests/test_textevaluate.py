import numpy as np

from rangecast import textevaluate


class _Enc:
    pass


def test_llm_feature_split_and_walk_forward_blocks():
    enc = _Enc()
    enc.llm = np.arange(30, dtype=np.float32).reshape(2, 15)
    enc.llm_blocks = {2012: enc.llm + 100}
    news = textevaluate._llm_matrix(enc, "llm_news", None)
    moves = textevaluate._llm_matrix(enc, "llm_moves", None)
    assert news.shape == (2, 13) and 2 not in news[0] and 5 not in news[0]
    np.testing.assert_array_equal(moves[0], [0, 2, 5])
    np.testing.assert_array_equal(textevaluate._llm_matrix(enc, "llm", 2012), enc.llm + 100)
    np.testing.assert_array_equal(textevaluate._llm_matrix(enc, "llm", 2010), enc.llm)
