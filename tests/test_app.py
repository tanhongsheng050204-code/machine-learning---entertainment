from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_with(text):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_area(key="review").set_value(text)
    return next(b for b in at.button if b.label == "Check review").click().run()


def result(at):
    return [m.value for m in at.markdown if 'class="result' in m.value]


def test_example_buttons_and_prediction():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    for b in [b.label for b in at.button if b.label.startswith("Example")]:
        next(x for x in at.button if x.label == b).click().run()
        next(x for x in at.button if x.label == "Check review").click().run()
        assert not at.exception and len(result(at)) == 1
        print(b, result(at))


def test_bad_input_gives_a_warning_not_a_prediction():
    for text in ("", "too short", "你好 " * 12):
        at = run_with(text)
        assert at.warning and not result(at) and not at.exception


def test_html_in_review_is_harmless():
    at = run_with("<script>alert(1)</script> the ending where he dies was really very sad for us all")
    assert not at.exception and "<script>" not in "".join(m.value for m in at.markdown)


def test_upload_limits_and_safe_export():
    import io

    import pandas as pd
    import pytest

    import app

    def upload(name, text):
        f = io.BytesIO(text.encode("utf-8"))
        f.name = name
        return f

    assert app.read_upload(upload("a.txt", "one\n\ntwo\n")).review_text.tolist() == ["one", "two"]
    assert len(app.read_upload(upload("a.csv", "review_text\nhello\n"))) == 1
    for name, head in (("a.txt", ""), ("a.csv", "review_text\n")):
        with pytest.raises(ValueError, match="too many"):
            app.read_upload(upload(name, head + "x\n" * (app.MAX_ROWS + 1)))
    with pytest.raises(ValueError, match="no reviews"):
        app.read_upload(upload("a.txt", "\n"))

    out = app.safe_csv(pd.DataFrame({"=A1": ["=1+1", "@x", "fine"], "score": [-0.5, 1.0, None]})).decode("utf-8-sig")
    back = pd.read_csv(io.StringIO(out))
    assert list(back.columns) == ["'=A1", "score"] and back.iloc[:, 0].tolist() == ["'=1+1", "'@x", "fine"]
    assert back.score.iloc[0] == -0.5


def test_cleaning_is_fast_on_hostile_text():
    import time

    from src.text import clean

    start = time.perf_counter()
    for bad in ("<" * 20_000, "<a" * 10_000, "this " * 4_000, "spoiler " * 2_500, "www." * 5_000):
        clean(bad)
    assert time.perf_counter() - start < 2


def test_export_is_safe_with_any_separator():
    import csv
    import io

    import pandas as pd

    import app

    bad = ["a;=1+1", "a\r=1+1", "a\n;  =1+1", 'x;"=1+1', "a\t@x", "a|+1", " =1+1", "\t=1+1", "a,-1"]
    out = app.safe_csv(pd.DataFrame({"review_text": bad})).decode("utf-8-sig")
    for sep in ",;\t|":
        for quoting in (csv.QUOTE_MINIMAL, csv.QUOTE_NONE):
            for row in csv.reader(io.StringIO(out), delimiter=sep, quoting=quoting):
                assert not any(c.strip(' "').startswith(("=", "+", "-", "@")) for c in row), row
    assert "It was good - really" in app.safe_csv(pd.DataFrame({"t": ["It was good - really"]})).decode("utf-8-sig")
