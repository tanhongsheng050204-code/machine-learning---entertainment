"""Inference used by the app: loads the trained model and scores new reviews."""
import re

import joblib
import numpy as np

from src import config as C
from src.bert_model import DIR, BertModel
from src.train import scores

MIN_WORDS, MAX_CHARS = C.MIN_WORDS, 20_000


def load_model(path=C.MODEL_DIR / "spoiler_model.joblib"):
    """The best word-count model (logistic regression)."""
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run: python -m src.train")
    return joblib.load(path)


def load_best():
    """Return (model, note). DistilBERT if it can run here, otherwise the word-count model."""
    try:
        m = BertModel()
        return {**m.settings, "bert": m}, None
    except Exception as e:  # files missing, or the runtime library does not work on this computer
        return load_model(), f"DistilBERT could not be started, so a simpler model is used. ({type(e).__name__})"


def validate(text):
    """Return an error message, or None if the review can be scored."""
    if not isinstance(text, str) or not text.strip():
        return "The review is empty."
    if len(text.split()) < MIN_WORDS:
        return f"The review is too short. Enter at least {MIN_WORDS} words."
    if len(text) > MAX_CHARS:
        return f"The review is too long. The limit is {MAX_CHARS:,} characters."
    return None


def mostly_latin(text):
    """False for text in another alphabet, which the English model cannot read."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and len(re.findall("[A-Za-z]", text)) >= .5 * len(letters)


def predict(bundle, texts, progress=None):
    """Return (is_spoiler, score, known) arrays, with the same cleaning and threshold as in training."""
    if "bert" in bundle:
        s, known = bundle["bert"].score(texts, progress=progress), np.array([mostly_latin(t) for t in texts])
    else:
        X = bundle["vectorizer"].transform(texts)
        s, known = scores(bundle["model"], X), np.asarray(X.getnnz(axis=1)) > 0
    return s >= bundle["threshold"], s, known


def explain(bundle, text, n=8):
    """Terms in this review that pushed the score up and down (linear models only)."""
    if not hasattr(bundle.get("model"), "coef_"):
        return [], []
    x = bundle["vectorizer"].transform([text]).tocoo()
    c = x.data * bundle["model"].coef_[0][x.col]
    names, order = bundle["vectorizer"].get_feature_names_out(), np.argsort(c)
    pick = lambda idx: [(names[x.col[i]], float(c[i])) for i in idx]
    return (pick([i for i in order[::-1][:n] if c[i] > 0]), pick([i for i in order[:n] if c[i] < 0]))
