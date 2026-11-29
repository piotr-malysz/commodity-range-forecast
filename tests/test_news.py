import pickle

import numpy as np
import pandas as pd
import pytest

from rangecast import news, text


def test_timestamps_are_converted_to_utc():
    assert news.timestamp("20070228\xc2\xa011:46 AM EST") == pd.Timestamp("2007-02-28 16:46")
    assert news.timestamp("20120615\xc2\xa011:58PM UTC") == pd.Timestamp("2012-06-15 23:58")
    assert news.timestamp("no time") is None


def test_topics_keep_market_news_and_drop_noise():
    assert news.topics("UPDATE 2-Oil rises as OPEC cuts output") == ["oil"]
    assert news.topics("US natgas futures sink to 10-yr low") == ["gas"]
    assert news.topics("PRECIOUS-Gold edges up on China demand") == ["gold"]
    assert news.topics("Sweden grab gold from British duo") == []
    assert news.topics("Japan's crude steel output down 2.7 pct") == []
    assert news.topics("Kinross Gold Corp announces drill results") == []


def test_reader_refuses_pickled_objects(tmp_path):
    ok = tmp_path / "ok.pkl"
    ok.write_bytes(pickle.dumps([{"ts": "x", "title": "Oil up", "href": ""}], protocol=2))
    assert news.read_day(ok)[0]["title"] == "Oil up"
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(pickle.dumps([pd.Timestamp("2020-01-01")]))
    with pytest.raises(pickle.UnpicklingError):
        news.read_day(bad)


def test_windows_assign_headlines_to_the_right_session():
    dates = pd.to_datetime(["2012-06-14", "2012-06-15", "2012-06-18"]).to_numpy()
    t = pd.to_datetime(["2012-06-14 18:00", "2012-06-15 18:29", "2012-06-15 18:31", "2012-06-16 10:00", "2012-06-18 12:01"]).to_numpy()
    assert news.assign(t, *news.windows(dates, "oil", "close")).tolist() == [0, 1, 2, 2, 2]
    assert news.assign(t, *news.windows(dates, "oil", "preopen")).tolist() == [-1, -1, 1, 1, -1]


def test_daily_documents_map_only_to_their_markets():
    feat = pd.DataFrame({"market": np.repeat(["CL", "GC"], 5), "date": np.tile(pd.bdate_range("2012-06-11", periods=5), 2)})
    heads = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(["2012-06-12 15:00", "2012-06-12 16:00", "2012-06-13 15:00"]),
            "topics": ["oil", "oil", "gold"],
            "title": ["Oil rises on supply worries", "Brent climbs above 100", "Gold slips as dollar firms"],
        }
    )
    docs = news.daily_documents(feat, heads, "test")
    assert docs[["kind", "headlines"]].values.tolist() == [["test_oil", 2], ["test_gold", 1]]
    rows = text.event_rows(feat, docs)
    assert feat.loc[rows["row"], "market"].tolist() == ["CL", "GC"]
    assert text.sentences(docs["text"].iloc[0]) == ["Oil rises on supply worries", "Brent climbs above 100"]
