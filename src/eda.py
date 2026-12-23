"""Step 3: exploratory analysis of the full dataset -> reports/figures, reports/tables.

Run:  python -m src.eda
"""
import numpy as np
import pandas as pd

from src import config as C
from src.plotting import BLUE, CLASS_COLOR, CLASS_NAME, MUTED, ORANGE, plt, save


def table(df, name, **kw):
    df.to_csv(C.TABLE_DIR / f"{name}.csv", **kw)
    print("table:", name)


def main():
    s = pd.read_parquet(C.DATA_DIR / "review_stats.parquet")
    m = pd.read_parquet(C.MOVIES_PARQUET)
    s["year"] = s.review_date.dt.year
    base = s.is_spoiler.mean()
    per_film = s.groupby("movie_id").is_spoiler.agg(["size", "mean"])
    per_user = s.groupby("user_id").size()

    # ---- tables ----
    table(pd.Series({
        "Reviews": len(s), "Films with reviews": s.movie_id.nunique(),
        "Films in details file": len(m), "Users": s.user_id.nunique(),
        "Spoiler reviews": int(s.is_spoiler.sum()), "Spoiler share (%)": round(100 * base, 2),
        "First review date": s.review_date.min().date(), "Last review date": s.review_date.max().date(),
        "Median words per review": s.n_words.median(), "Median reviews per film": per_film["size"].median(),
        "Users with one review (%)": round(100 * (per_user == 1).mean(), 1),
    }, name="value"), "dataset_overview", index_label="item")

    labels = s.groupby("text_hash").is_spoiler.nunique()
    table(pd.Series({
        "Missing values in review columns": int(s.isna().sum().sum()),
        "Reviews under 10 words": int((s.n_words < C.MIN_WORDS).sum()),
        "Repeated review texts": int(s.duplicated("text_hash").sum()),
        "Texts that appear with both labels": int((labels > 1).sum()),
        "Repeated user-film pairs": int(s.duplicated(["user_id", "movie_id"]).sum()),
        "Films with an empty plot synopsis": int((m.plot_synopsis.str.strip() == "").sum()),
        "Reviewed films missing from details file": len(set(s.movie_id) - set(m.movie_id)),
        "Reviews dated before 2005": int((s.year < 2005).sum()),
        "Spoiler share before 2005 (%)": round(100 * s[s.year < 2005].is_spoiler.mean(), 2),
        "Spoiler share from 2005 (%)": round(100 * s[s.year >= 2005].is_spoiler.mean(), 2),
    }, name="value"), "data_quality", index_label="check")
    table(s.groupby("is_spoiler")[["n_words", "n_chars", "rating"]].describe().T.round(2),
          "summary_by_class")
    table(pd.crosstab(s.mentions_spoiler, s.is_spoiler), "mentions_word_spoiler")

    # ---- figures ----
    counts = s.is_spoiler.value_counts()
    fig, ax = plt.subplots(figsize=(6, 1.9))
    for i, k in enumerate([True, False]):
        ax.barh(i, counts[k], color=CLASS_COLOR[k], height=.55)
        ax.text(counts[k] + 5000, i, f"{counts[k]:,} ({counts[k]/len(s):.1%})", va="center")
    ax.set_yticks([0, 1], [CLASS_NAME[True], CLASS_NAME[False]])
    ax.set_xlim(0, counts.max() * 1.25); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
    ax.set(xlabel="Reviews", title="Class distribution")
    save(fig, "01_class_distribution")

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bins = np.arange(0, 1001, 25)
    for k in (False, True):
        d = s.loc[s.is_spoiler == k, "n_words"]
        ax.hist(d, bins=bins, weights=np.full(len(d), 100 / len(d)), histtype="step", lw=2,
                color=CLASS_COLOR[k], label=f"{CLASS_NAME[k]} (median {d.median():.0f} words)")
    ax.legend(); ax.set(xlabel="Words in review (axis cut at 1,000)", ylabel="% of class",
                        title="Review length by class", xlim=(0, 1000))
    save(fig, "02_review_length")

    y = s[s.year < 2018].groupby("year").is_spoiler.agg(["size", "mean"])  # 2018 has 7 days only
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True)
    a.bar(y.index, y["size"] / 1000, color=BLUE, width=.75); a.grid(axis="x", visible=False)
    a.set(ylabel="Reviews (thousands)", title="Reviews per year")
    b.plot(y.index, 100 * y["mean"], color=ORANGE, lw=2, marker="o", ms=5)
    b.axvline(C.MIN_YEAR - .5, color=MUTED, ls="--", lw=1)
    b.text(C.MIN_YEAR - .7, 36, "Modelling uses\n2005 onwards", ha="right", va="top", color=MUTED)
    b.set(ylabel="% marked as spoiler", xlabel="Review year", ylim=(0, 40),
          title="Share of reviews marked as spoiler, by year")
    b.set_xticks(range(1998, 2018, 3))
    save(fig, "03_spoiler_share_by_year")

    r = s.groupby("rating").is_spoiler.agg(["size", "mean"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 3.2))
    a.bar(r.index, r["size"] / 1000, color=BLUE, width=.75)
    a.set(xlabel="User rating", ylabel="Reviews (thousands)", title="Reviews per rating")
    b.bar(r.index, 100 * r["mean"], color=ORANGE, width=.75)
    b.axhline(100 * base, color=MUTED, ls="--", lw=1)
    b.text(10.5, 100 * base + .5, f"overall {base:.1%}", ha="right", color=MUTED)
    b.set(xlabel="User rating", ylabel="% marked as spoiler", title="Spoiler share per rating")
    for ax in (a, b):
        ax.set_xticks(range(1, 11)); ax.grid(axis="x", visible=False)
    save(fig, "04_rating")

    g = (s.merge(m[["movie_id", "genre"]], on="movie_id").explode("genre")
         .groupby("genre").is_spoiler.agg(["size", "mean"]).sort_values("mean"))
    table(g.rename(columns={"size": "reviews", "mean": "spoiler_share"}).round(4), "genre")
    fig, ax = plt.subplots(figsize=(6.5, 5.4))
    ax.barh(g.index, 100 * g["mean"], color=ORANGE, height=.7)
    for i, v in enumerate(g["mean"]):
        ax.text(.4, i, f"{v:.1%}", va="center", fontsize=8, color="white", weight="bold")
    ax.axvline(100 * base, color=MUTED, ls="--", lw=1); ax.grid(axis="y", visible=False)
    ax.set(xlabel=f"% marked as spoiler (dashed: overall {base:.1%})",
           title="Spoiler share by genre (a film can have several)")
    save(fig, "05_genre")

    f = per_film[per_film["size"] >= 50]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.hist(100 * f["mean"], bins=np.arange(0, 70, 2.5), color=BLUE, rwidth=.92)
    ax.set(xlabel="% of a film's reviews marked as spoiler", ylabel="Films",
           title=f"Spoiler share varies between films ({len(f):,} films with 50+ reviews)")
    save(fig, "06_spoiler_share_per_film")


if __name__ == "__main__":
    main()
