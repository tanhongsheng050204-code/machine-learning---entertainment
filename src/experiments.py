"""Step 6: two extra experiments, scored on validation data with logistic regression.

Run:  python -m src.experiments

1. Learning curve: would more training reviews help?
2. How much does the word "spoiler" itself give away?
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config as C
from src.text import clean, clean_keep_warnings
from src.train import best_threshold, make_vectorizer, scores


def main():
    df = pd.read_parquet(C.DATA_DIR / "model_sample.parquet",
                         columns=["split", "review_text", "is_spoiler"])
    tr, va = df[df.split == "train"], df[df.split == "val"]
    y, yv = tr.is_spoiler.to_numpy(), va.is_spoiler.to_numpy()
    tuned = pd.read_csv(C.TABLE_DIR / "tuning_results.csv").query("model == 'Logistic Regression'")
    c = json.loads(tuned.sort_values("val_avg_precision").params.iloc[-1])["C"]

    def run(idx, preprocessor):
        vec = make_vectorizer(preprocessor)
        X = vec.fit_transform(tr.review_text.iloc[idx])
        m = LogisticRegression(C=c, class_weight="balanced", max_iter=1000).fit(X, y[idx])
        s = scores(m, vec.transform(va.review_text))
        out = {"val_avg_precision": average_precision_score(yv, s),
               "val_roc_auc": roc_auc_score(yv, s), "val_f1": best_threshold(yv, s)[1]}
        print(len(idx), preprocessor.__name__, out, flush=True)
        return out

    order = np.random.default_rng(C.SEED).permutation(len(tr))
    curve = [{"train_reviews": n, **run(order[:n], clean)}
             for n in (6_250, 12_500, 25_000, 50_000, len(tr))]
    pd.DataFrame(curve).round(4).to_csv(C.TABLE_DIR / "learning_curve.csv", index=False)

    removed = {k: v for k, v in curve[-1].items() if k != "train_reviews"}
    pd.DataFrame([{"setting": "Spoiler warnings removed (used)", **removed},
                  {"setting": "Spoiler warnings kept", **run(order, clean_keep_warnings)}]).round(4).to_csv(
        C.TABLE_DIR / "ablation_spoiler_word.csv", index=False)


if __name__ == "__main__":
    main()
