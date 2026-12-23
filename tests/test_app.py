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
