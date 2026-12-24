"""Step 7: final comparison on the held-out test films, plus error analysis.

Run:  python -m src.evaluate

Models and thresholds were fixed on validation data in src.train. Do not go back and
re-tune after looking at these numbers, or the test set stops being independent.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from src import config as C
from src.bert_model import DIR, TRAINED
from src.features import transform
from src.plotting import AQUA, BLUE, INK, MUTED, ORANGE, plt, save
from src.train import scores

COLORS = {"Logistic Regression": BLUE, "Linear SVM": ORANGE, "Naive Bayes": AQUA,
          "Random Forest": "#6a4ce2", "DistilBERT": INK}
STYLES = {"Logistic Regression": "-", "Linear SVM": "--", "Naive Bayes": "-.", "Random Forest": ":",
          "DistilBERT": "-"}


def metrics(y, pred, score=None):
    out = {"accuracy": accuracy_score(y, pred),
           "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred), "f1": f1_score(y, pred),
           "macro_f1": f1_score(y, pred, average="macro")}
    if score is not None:
        out |= {"roc_auc": roc_auc_score(y, score), "avg_precision": average_precision_score(y, score)}
    return out


def film_bootstrap(te, pred, ref=None, n=1000):
    """95% interval for F1 (or for the F1 difference pred - ref), resampling whole films."""
    y, rng = te.is_spoiler.to_numpy(), np.random.default_rng(C.SEED)
    codes = te.movie_id.astype("category").cat.codes.to_numpy()
    k = codes.max() + 1

    def per_film(p):
        return [np.bincount(codes, weights=w, minlength=k) for w in (p & y, p & ~y, ~p & y)]

    def f1(parts, idx):
        tp, fp, fn = (a[idx].sum() for a in parts)
        return 2 * tp / (2 * tp + fp + fn)

    a, b, vals = per_film(pred), per_film(ref) if ref is not None else None, []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        vals.append(f1(a, idx) - (f1(b, idx) if b else 0))
    return np.percentile(vals, [2.5, 97.5])


def main():
    te = pd.read_parquet(C.DATA_DIR / "model_sample.parquet", filters=[("split", "==", "test")])
    y = te.is_spoiler.to_numpy()
    bundle = joblib.load(C.DATA_DIR / "candidates.joblib")
    best_words = joblib.load(C.MODEL_DIR / "spoiler_model.joblib")["name"]  # best word-count model
    X = transform(bundle["vectorizer"], te.review_text.tolist())

    s, pred = {}, {}
    for name, m in bundle["models"].items():
        s[name] = scores(m["model"], X)
        pred[name] = s[name] >= m["threshold"]

    # DistilBERT is slow without a graphics card, so its scores come from: python -m src.bert_model test
    models, final = dict(bundle["models"]), best_words
    if (DIR / "settings.json").exists():
        b = json.loads((DIR / "settings.json").read_text())
        models["DistilBERT"], s["DistilBERT"] = b, np.load(TRAINED / "test_scores_app.npy")
        pred["DistilBERT"] = s["DistilBERT"] >= b["threshold"]
        ap = pd.read_csv(C.TABLE_DIR / "tuning_results.csv").val_avg_precision.max()
        if b["val_avg_precision"] > ap:  # chosen on validation data, as for the other models
            final = "DistilBERT"

    # ---- comparison table ----
    rows = [{"model": "Baseline: always 'no spoiler'", **metrics(y, np.zeros(len(y), bool))},
            {"model": "Baseline: always 'spoiler'", **metrics(y, np.ones(len(y), bool))},
            {"model": "Baseline: text contains 'spoiler'", **metrics(y, te.mentions_spoiler.to_numpy())}]
    for name in pred:
        lo, hi = film_bootstrap(te, pred[name])
        row = {"model": name, "params": models[name]["params"],
               **metrics(y, pred[name], s[name]), "f1_ci_low": lo, "f1_ci_high": hi}
        if name != final:
            row["f1_diff_final_minus_this_low"], row["f1_diff_final_minus_this_high"] = \
                film_bootstrap(te, pred[final], pred[name])
        rows.append(row)
    res = pd.DataFrame(rows).round(6)  # app and figures round to 3, so keep spare decimals
    res.to_csv(C.TABLE_DIR / "test_results.csv", index=False)
    print("Final model:", final, "\n", res.to_string(index=False))

    # ---- the same models with the threshold chosen for accuracy instead of F1 (on validation) ----
    rules = []
    for name, m in models.items():
        for rule, thr in (("Best F1 (used)", m["threshold"]), ("Best accuracy", m["accuracy_threshold"])):
            rules.append({"model": name, "threshold_chosen_for": rule, "threshold": thr,
                          **metrics(y, s[name] >= thr)})
    pd.DataFrame(rules).round(6).to_csv(C.TABLE_DIR / "threshold_tradeoff.csv", index=False)
    print(pd.DataFrame(rules).round(3).to_string(index=False))

    # ---- the first version of the model on the same reviews, if a copy was kept ----
    path = C.DATA_DIR / "previous_model.joblib"
    if path.exists():
        old = joblib.load(path)
        so = scores(old["model"], transform(old["vectorizer"], te.review_text.tolist()))
        po = so >= old["threshold"]
        out = [{"version": "First version (100,000 training reviews)", **metrics(y, po, so)}]
        for name, label in dict.fromkeys([(best_words, f"{best_words} (all training reviews)"),
                                          (final, f"{final} (all training reviews)")]):
            lo, hi = film_bootstrap(te, pred[name], po)
            out.append({"version": label, **metrics(y, pred[name], s[name]), "f1_gain_low": lo, "f1_gain_high": hi})
        pd.DataFrame(out).round(6).to_csv(
            C.TABLE_DIR / "model_improvement.csv", index=False)
        print(pd.read_csv(C.TABLE_DIR / "model_improvement.csv").round(3).to_string(index=False))

    # ---- figures ----
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 4))
    for name in s:
        kw = {"color": COLORS[name], "lw": 2, "ls": STYLES[name]}
        fpr, tpr, _ = roc_curve(y, s[name])
        p, r, _ = precision_recall_curve(y, s[name])
        a.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s[name]):.3f})", **kw)
        b.plot(r[p > 0][:-1], p[p > 0][:-1], label=f"{name} (AP {average_precision_score(y, s[name]):.3f})", **kw)
    a.plot([0, 1], [0, 1], color=MUTED, lw=1); b.axhline(y.mean(), color=MUTED, lw=1)
    a.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test)")
    b.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test)", ylim=(0, 1.02))
    a.legend(fontsize=8, loc="lower right"); b.legend(fontsize=8, loc="upper right")
    save(fig, "07_roc_pr_curves")

    fig, axes = plt.subplots(1, len(pred), figsize=(3 * len(pred), 3.2))
    for ax, name in zip(axes, pred):
        cm = confusion_matrix(y, pred[name]); share = cm / cm.sum(1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({share[i, j]:.0%})", ha="center", va="center",
                        color="white" if share[i, j] > .55 else "#191919")
        ax.set_xticks([0, 1], ["No spoiler", "Spoiler"]); ax.set_yticks([0, 1], ["No spoiler", "Spoiler"],
                                                                          rotation=90, va="center")
        ax.set(xlabel="Predicted", ylabel="Actual", title=name)
    save(fig, "08_confusion_matrices")

    names = list(pred)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for i, name in enumerate(names[::-1]):
        r = res[res.model == name].iloc[0]
        ax.plot([r.f1_ci_low, r.f1_ci_high], [i, i], color=BLUE, lw=2)
        ax.plot(r.f1, i, "o", color=BLUE, ms=8)
        ax.text(r.f1, i + .2, f"{r.f1:.3f}", ha="center", fontsize=9)
    rule = res[res.model == "Baseline: always 'spoiler'"].f1.iloc[0]
    ax.axvline(rule, color=MUTED, ls="--", lw=1)
    ax.text(rule, len(names) - .45, " always 'spoiler'", color=MUTED, fontsize=8, va="center")
    ax.set_yticks(range(len(names)), names[::-1]); ax.set_ylim(-.5, len(names) - .2)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="F1 for the spoiler class on test films (95% interval)", title="Model comparison")
    save(fig, "09_model_comparison")

    lc = pd.read_csv(C.TABLE_DIR / "learning_curve.csv")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(lc.train_reviews / 1000, lc.val_f1, color=BLUE, lw=2, marker="o", ms=6)
    for x, v in zip(lc.train_reviews / 1000, lc.val_f1):
        ax.annotate(f"{v:.3f}", (x, v), (0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.margins(y=.25)
    ax.set(xlabel="Training reviews (thousands)", ylabel="Validation F1",
           title="Learning curve (logistic regression)")
    save(fig, "10_learning_curve")

    model = bundle["models"][best_words]["model"]
    if hasattr(model, "coef_"):
        w = pd.Series(model.coef_[0], index=bundle["vectorizer"].get_feature_names_out()).sort_values()
        top = pd.concat([w.head(15), w.tail(15)])
        top.rename("weight").round(3).to_csv(C.TABLE_DIR / "top_terms.csv", index_label="term")
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        ax.barh(range(len(top)), top, color=[BLUE if v < 0 else ORANGE for v in top], height=.7)
        ax.set_yticks(range(len(top)), top.index, fontsize=8); ax.axvline(0, color=MUTED, lw=1)
        ax.grid(axis="y", visible=False)
        ax.set(xlabel="Weight (left: no spoiler, right: spoiler)", title=f"Strongest terms: {best_words}")
        save(fig, "11_top_terms")

    # ---- error analysis for the final model ----
    te["score"], te["pred"] = s[final], pred[final]
    te["length"] = pd.cut(te.n_words, [0, 100, 200, 400, 5000],
                          labels=["up to 100", "101-200", "201-400", "over 400"])
    te["says_spoiler"] = te.mentions_spoiler.map({True: "Yes", False: "No"})
    genres = pd.read_parquet(C.MOVIES_PARQUET, columns=["movie_id", "genre"]).explode("genre")
    groups = []
    for label, frame, col in (("Review length (words)", te, "length"),
                              ("Review mentions 'spoiler'", te, "says_spoiler"),
                              ("Genre", te.merge(genres, on="movie_id"), "genre")):
        for value, g in frame.groupby(col, observed=True):
            if len(g) >= 300:
                yy, pp = g.is_spoiler, g.pred
                groups.append({"group": label, "value": value, "reviews": len(g),
                               "spoiler_share": yy.mean(), "precision": precision_score(yy, pp, zero_division=0),
                               "recall": recall_score(yy, pp), "f1": f1_score(yy, pp),
                               "roc_auc": roc_auc_score(yy, g.score)})
    pd.DataFrame(groups).round(4).to_csv(C.TABLE_DIR / "error_by_group.csv", index=False)
    print(pd.DataFrame(groups).round(3).to_string(index=False))

    fp = te[te.pred & ~te.is_spoiler].nlargest(15, "score")
    fn = te[~te.pred & te.is_spoiler].nsmallest(15, "score")
    ex = pd.concat([fp.assign(error="False positive"), fn.assign(error="False negative")])
    ex["excerpt"] = ex.review_text.str.slice(0, 600)
    ex[["error", "movie_id", "n_words", "score", "mentions_spoiler", "excerpt"]].round(4).to_csv(
        C.TABLE_DIR / "error_examples.csv", index=False)


if __name__ == "__main__":
    main()
