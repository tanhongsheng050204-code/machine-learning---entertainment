"""Step 6: extra experiments, scored on validation data with logistic regression.

Run:  python -m src.experiments

1. Learning curve: does more training data help?
2. Do extra inputs help (review length, sentence count, star rating, review title)?
3. How much does the word "spoiler" itself give away?

Experiments 2 and 3 use 100,000 training reviews, so that they need less time and memory.
"""
import json
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config as C
from src.features import load_matrix, make_vectorizer
from src.text import clean, clean_keep_warnings
from src.train import best_threshold, scores

SUBSET = 100_000
SENTENCE_END = re.compile(r"[.!?]+(?:\s|$)")


def fit_score(X, y, Xv, yv, c):
    m = LogisticRegression(C=c, class_weight="balanced", max_iter=1000).fit(X, y)
    s = scores(m, Xv)
    return {"val_avg_precision": average_precision_score(yv, s),
            "val_roc_auc": roc_auc_score(yv, s), "val_f1": best_threshold(yv, s)[1]}


def curve_point(idx, c):
    y, yv = (np.load(C.FEATURE_DIR / f"y_{k}.npy") for k in ("train", "val"))
    X = load_matrix("train")
    X = X if len(idx) == X.shape[0] else X[np.sort(idx)]
    out = {"train_reviews": len(idx), **fit_score(X, y[np.sort(idx)], load_matrix("val"), yv, c)}
    print(out, flush=True)
    return out


def scaled(train, val, f):
    """Numeric column(s), standardised with the training mean and spread."""
    a, b = f(train), f(val)
    mean, sd = a.mean(0), a.std(0)
    return [sp.csr_matrix(((v - mean) / sd).astype(np.float32)) for v in (a, b)]


def length(d):
    w = np.log(d.n_words.to_numpy(float))
    return np.stack([w, w ** 2], 1)


def sentences(d):
    return np.log1p([[len(SENTENCE_END.findall(t))] for t in d.review_text])


def rating(d):
    return np.stack([d.rating.to_numpy() == k for k in range(1, 11)], 1).astype(float)


def main():
    tuned = pd.read_csv(C.TABLE_DIR / "tuning_results.csv").query("model == 'Logistic Regression'")
    c = json.loads(tuned.sort_values("val_avg_precision").params.iloc[-1])["C"]
    df = pd.read_parquet(C.DATA_DIR / "model_sample.parquet", filters=[("split", "in", ["train", "val"])],
                         columns=["split", "review_text", "review_summary", "n_words", "rating", "is_spoiler"])
    tr, va = df[df.split == "train"], df[df.split == "val"]
    del df

    order = np.random.default_rng(C.SEED).permutation(len(tr))
    sizes = (12_500, 25_000, 50_000, 100_000, 200_000, len(tr))
    curve = Parallel(n_jobs=3)(delayed(curve_point)(order[:n], c) for n in sizes)
    pd.DataFrame(curve).round(4).to_csv(C.TABLE_DIR / "learning_curve.csv", index=False)

    tr = tr.iloc[order[:SUBSET]]
    y, yv = tr.is_spoiler.to_numpy(), va.is_spoiler.to_numpy()

    def tfidf(pre, col="review_text"):
        vec = make_vectorizer(pre)
        return vec.fit_transform(tr[col].fillna("")), vec.transform(va[col].fillna(""))

    text = tfidf(clean)
    extra = {"length": scaled(tr, va, length), "sentence count": scaled(tr, va, sentences),
             "star rating": scaled(tr, va, rating), "review title": tfidf(clean, "review_summary")}
    sets = {"Review text only (used)": [], "+ review length": ["length"],
            "+ review length, sentence count": ["length", "sentence count"],
            "+ star rating": ["star rating"], "+ review title": ["review title"], "+ all of these": list(extra)}
    jobs = [[sp.hstack([text[i]] + [extra[k][i] for k in v], "csr") for i in (0, 1)] for v in sets.values()]
    jobs.append(tfidf(clean_keep_warnings))
    res = Parallel(n_jobs=4)(delayed(fit_score)(a, y, b, yv, c) for a, b in jobs)
    pd.DataFrame([{"inputs": k, **r} for k, r in zip(sets, res)]).round(4).to_csv(
        C.TABLE_DIR / "feature_ablation.csv", index=False)
    pd.DataFrame([{"setting": "Spoiler warnings removed (used)", **res[0]},
                  {"setting": "Spoiler warnings kept", **res[-1]}]).round(4).to_csv(
        C.TABLE_DIR / "ablation_spoiler_word.csv", index=False)
    print(pd.read_csv(C.TABLE_DIR / "feature_ablation.csv").to_string())


if __name__ == "__main__":
    main()
