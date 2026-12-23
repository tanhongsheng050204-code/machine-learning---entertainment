"""Inference used by the app: loads the trained model and scores new reviews."""
import joblib
import numpy as np

from src import config as C
from src.train import scores

MIN_WORDS, MAX_CHARS = C.MIN_WORDS, 20_000


def load_model(path=C.MODEL_DIR / "spoiler_model.joblib"):
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run: python -m src.train")
    return joblib.load(path)


def validate(text):
    """Return an error message, or None if the review can be scored."""
    if not isinstance(text, str) or not text.strip():
        return "The review is empty."
    if len(text.split()) < MIN_WORDS:
        return f"The review is too short. Enter at least {MIN_WORDS} words."
    if len(text) > MAX_CHARS:
        return f"The review is too long. The limit is {MAX_CHARS:,} characters."
    return None


def predict(bundle, texts):
    """Return (is_spoiler, score) arrays. Same vectorizer and threshold as in training."""
    X = bundle["vectorizer"].transform(texts)
    s = scores(bundle["model"], X)
    known = np.asarray(X.getnnz(axis=1)) > 0  # no known vocabulary, e.g. another language
    return s >= bundle["threshold"], s, known


def explain(bundle, text, n=8):
    """Terms in this review that pushed the score up and down (linear models only)."""
    if not hasattr(bundle["model"], "coef_"):
        return [], []
    x = bundle["vectorizer"].transform([text]).tocoo()
    c = x.data * bundle["model"].coef_[0][x.col]
    names, order = bundle["vectorizer"].get_feature_names_out(), np.argsort(c)
    pick = lambda idx: [(names[x.col[i]], float(c[i])) for i in idx]
    return (pick([i for i in order[::-1][:n] if c[i] > 0]), pick([i for i in order[:n] if c[i] < 0]))
