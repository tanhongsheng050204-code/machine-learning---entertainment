"""Step 5: tune and train the candidate models. The test set is NOT used here.

Run:  python -m src.train

For every configuration: fit on train, score on validation. For each algorithm the
configuration with the best validation average precision is kept, and its decision
threshold is the one that gives the best validation F1 for the spoiler class.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src import config as C
from src.text import clean, clean_keep_warnings


def candidates():
    """(algorithm, parameters shown in the report, estimator)"""
    for a in (0.01, 0.03, 0.1, 0.5, 1.0):
        yield "Naive Bayes", {"alpha": a}, ComplementNB(alpha=a)
    for c in (0.03, 0.1, 0.3, 1.0):
        yield "Logistic Regression", {"C": c}, LogisticRegression(
            C=c, class_weight="balanced", max_iter=1000)
    for c in (0.01, 0.03, 0.1, 0.3):
        yield "Linear SVM", {"C": c}, LinearSVC(C=c, class_weight="balanced",
                                                random_state=C.SEED)
    for leaf in (2, 5, 15):  # trees are slow on very wide data, so keep the 5,000 best terms
        yield "Random Forest", {"min_samples_leaf": leaf}, make_pipeline(
            SelectKBest(chi2, k=5000),
            RandomForestClassifier(150, min_samples_leaf=leaf, max_samples=0.5,
                                   class_weight="balanced_subsample", n_jobs=12,
                                   random_state=C.SEED))


def make_vectorizer(preprocessor=clean):
    return TfidfVectorizer(preprocessor=preprocessor, ngram_range=(1, 2), min_df=10, max_df=0.5,
                           max_features=100_000, sublinear_tf=True, dtype=np.float32)


def scores(model, X):
    """Higher = more likely spoiler (probability, or margin for the SVM)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.argmax(f1[:-1]))
    return float(t[i]), float(f1[i])


def main():
    df = pd.read_parquet(C.DATA_DIR / "model_sample.parquet",
                         columns=["split", "review_text", "is_spoiler"])
    tr, va = df[df.split == "train"], df[df.split == "val"]
    y, yv = tr.is_spoiler.to_numpy(), va.is_spoiler.to_numpy()

    vec = make_vectorizer()
    X, Xv = vec.fit_transform(tr.review_text), vec.transform(va.review_text)
    print("TF-IDF:", X.shape, flush=True)

    rows, best = [], {}
    for name, params, est in candidates():
        t0 = time.time()
        est.fit(X, y)
        secs = time.time() - t0
        s = scores(est, Xv)
        thr, f1 = best_threshold(yv, s)
        row = {"model": name, "params": json.dumps(params), "val_avg_precision": average_precision_score(yv, s),
               "val_roc_auc": roc_auc_score(yv, s), "val_f1": f1, "threshold": thr, "fit_seconds": secs}
        rows.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        if name not in best or row["val_avg_precision"] > best[name]["row"]["val_avg_precision"]:
            best[name] = {"row": row, "model": est}
    tuning = pd.DataFrame(rows)
    tuning.round(4).to_csv(C.TABLE_DIR / "tuning_results.csv", index=False)

    joblib.dump({"vectorizer": vec, "models": {
        k: {"model": v["model"], "threshold": v["row"]["threshold"], "params": v["row"]["params"]}
        for k, v in best.items()}}, C.DATA_DIR / "candidates.joblib", compress=3)

    # The final model is picked on validation data, before the test set is opened.
    final = max(best, key=lambda k: best[k]["row"]["val_avg_precision"])
    row = best[final]["row"]
    joblib.dump({"name": final, "params": row["params"], "threshold": row["threshold"],
                 "vectorizer": vec, "model": best[final]["model"]},
                C.MODEL_DIR / "spoiler_model.joblib", compress=3)
    print("Selected on validation:", final, row["params"])


if __name__ == "__main__":
    main()
