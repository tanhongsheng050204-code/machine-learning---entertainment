import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.make_splits import assign_films, clean_rows
from src.predict import load_model, predict, validate
from src.text import clean, clean_keep_warnings


def test_clean_removes_warning_words_and_markup():
    out = clean("SPOILER ALERT!<br/>He dies.Then http://x.com/a it's spoiled")
    assert "spoil" not in out and "http" not in out and "<br" not in out
    assert "dies. then" in out
    assert "spoiler" in clean_keep_warnings("Spoiler alert")


def test_whole_warning_phrase_is_removed():
    assert clean("WARNING: this review contains spoilers!").strip(" !") == ""
    assert "alert" not in clean("*** SPOILER ALERT *** Great film")
    assert "alert" in clean("The guards were on high alert all night")


def test_films_never_shared_between_splits():
    films = [f"tt{i}" for i in range(200)]
    split = assign_films(films)
    assert set(split) == set(films)
    assert assign_films(films[::-1]) == split  # does not depend on input order


def test_saved_sample_has_no_leakage():
    path = C.DATA_DIR / "model_sample.parquet"
    if not path.exists():
        pytest.skip("run src.make_splits first")
    d = pd.read_parquet(path)
    assert (d.groupby("movie_id").split.nunique() == 1).all()
    assert not d.review_text.str.strip().str.lower().duplicated().any()
    assert d.review_date.dt.year.min() >= C.MIN_YEAR


def test_clean_rows():
    s = pd.DataFrame({"review_date": pd.to_datetime(["2001-01-01"] + ["2010-01-01"] * 6),
                      "n_words": [50, 3, 50, 50, 50, 50, 50],
                      "text_hash": ["a", "b", "c", "c", "d", "d", "e"],
                      "is_spoiler": [0, 0, 0, 1, 1, 1, 0]})
    kept, _ = clean_rows(s)
    assert kept.text_hash.tolist() == ["d", "e"]


@pytest.mark.parametrize("bad", ["", "   ", None, float("nan"), "too short", "word " * 5000])
def test_validate_rejects(bad):
    assert validate(bad)


def test_trained_model_runs_on_new_text():
    b = load_model()
    good = "The ending was a surprise because the brother killed him and burned down the house"
    assert validate(good) is None
    flag, score, known = predict(b, [good, "你好 世界"])
    assert known.tolist() == [True, False]
    assert flag[0] == (score[0] >= b["threshold"]) and np.isfinite(score).all()


def test_chunked_tfidf_matches_scikit_learn(monkeypatch):
    from src import features

    monkeypatch.setattr(features, "JOBS", 1)
    monkeypatch.setattr(features, "CHUNK", 7)
    rng = np.random.default_rng(0)
    texts = [" ".join(rng.choice(["plot", "ending", "dies", "actor", "music", "twist"], 6)) for _ in range(60)]
    vec, X = features.fit_transform(texts)
    ref = features.make_vectorizer()
    assert abs(X - ref.fit_transform(texts)).max() < 1e-6
    assert vec.get_feature_names_out().tolist() == ref.get_feature_names_out().tolist()
    assert abs(vec.transform(texts[:5]) - X[:5]).max() < 1e-6


def test_long_reviews_keep_start_and_end():
    from src.bert_model import MAX_TOKENS, shorten

    ids = list(range(1000, 3000))
    out = shorten(ids)
    assert len(out) == MAX_TOKENS and out[0] == 101 and out[-1] == 102
    assert out[1] == ids[0] and out[-2] == ids[-1]
    assert shorten([7, 8]) == [101, 7, 8, 102]


def test_distilbert_app_model():
    from src.predict import load_best

    b, note = load_best()
    if "bert" not in b:
        pytest.skip(f"DistilBERT not available: {note}")
    good = "The ending was a surprise because the brother killed him and burned down the house."
    texts = [good, "The acting is good and the music fits well, so go and see it soon.", "你好 世界"]
    flag, s, known = predict(b, texts)
    assert known.tolist() == [True, True, False]
    assert ((s >= 0) & (s <= 1)).all() and s[0] > s[1]
    assert np.allclose(s[1], predict(b, [texts[1]])[1][0], atol=.02)  # grouping hardly changes a score
