"""TF-IDF features for a training set that is too large for one TfidfVectorizer.fit call.

The vocabulary is chosen on a random part of the training reviews. The IDF weights use all
of them. Validation and test reviews are never used for either.
"""
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src import config as C
from src.text import clean

CHUNK, JOBS = 5_000, 4


def make_vectorizer(preprocessor=clean, vocabulary=None):
    return TfidfVectorizer(preprocessor=preprocessor, ngram_range=(1, 2), min_df=10, max_df=0.5,
                           max_features=100_000, sublinear_tf=True, dtype=np.float32,
                           vocabulary=vocabulary)


def _transform(vec, texts):
    parts = [texts[i:i + CHUNK] for i in range(0, len(texts), CHUNK)]
    return sp.vstack(Parallel(n_jobs=JOBS)(delayed(vec.transform)(p) for p in parts), "csr")


def fit_transform(texts):
    """Return (fitted vectorizer, TF-IDF matrix of all texts)."""
    pick = np.random.default_rng(C.SEED).permutation(len(texts))[:C.VOCAB_REVIEWS]
    vocab = make_vectorizer().fit([texts[i] for i in pick]).vocabulary_
    vec = make_vectorizer(vocabulary={k: int(v) for k, v in vocab.items()})
    vec.idf_ = np.ones(len(vocab), np.float32)  # neutral weights while counting
    X = _transform(vec, texts)
    n, df = X.shape[0], np.bincount(X.indices, minlength=X.shape[1])
    idf = (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)  # same formula as scikit-learn
    vec.idf_ = idf
    X.data *= idf[X.indices]
    return vec, normalize(X, copy=False)


def transform(vec, texts):
    return _transform(vec, texts)


def save_matrix(name, X):
    C.FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    for part in ("data", "indices", "indptr"):
        np.save(C.FEATURE_DIR / f"{name}_{part}.npy", getattr(X, part))
    np.save(C.FEATURE_DIR / f"{name}_shape.npy", X.shape)


def load_matrix(name):
    """Read from disk as needed, so several processes can share one copy."""
    get = lambda part: np.load(C.FEATURE_DIR / f"{name}_{part}.npy", mmap_mode="r")
    return sp.csr_matrix((get("data"), get("indices"), get("indptr")), copy=False,
                         shape=tuple(np.load(C.FEATURE_DIR / f"{name}_shape.npy")))
