"""Step 4: clean, split BY FILM, and pick the reviews for modelling.

Run:  python -m src.make_splits

All reviews of a film go to one split only. Otherwise plot details and character
names seen in training would reappear in the test set (data leakage).
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config as C


def clean_rows(s):
    """Return (kept rows, log of every removal)."""
    log = [("Raw reviews", len(s), 0)]

    def keep(mask, reason):
        nonlocal s
        removed = int((~mask).sum())
        s = s[mask]
        log.append((reason, len(s), removed))

    keep(s.review_date.dt.year >= C.MIN_YEAR, f"Keep reviews from {C.MIN_YEAR} onwards")
    keep(s.n_words >= C.MIN_WORDS, f"Remove reviews under {C.MIN_WORDS} words")
    keep(s.groupby("text_hash").is_spoiler.transform("nunique") == 1,
         "Remove texts that appear with both labels")
    keep(~s.duplicated("text_hash"), "Remove repeated texts (keep first)")
    return s, pd.DataFrame(log, columns=["step", "reviews_left", "removed"])


def assign_films(films, seed=C.SEED):
    films = np.random.default_rng(seed).permutation(np.sort(films))
    a = round(len(films) * C.SPLIT["train"])
    b = a + round(len(films) * C.SPLIT["val"])
    return {**dict.fromkeys(films[:a], "train"), **dict.fromkeys(films[a:b], "val"),
            **dict.fromkeys(films[b:], "test")}


def main():
    s = pd.read_parquet(C.DATA_DIR / "review_stats.parquet")
    s["row"] = np.arange(len(s))
    s, log = clean_rows(s)
    log.to_csv(C.TABLE_DIR / "cleaning_log.csv", index=False)
    s["split"] = s.movie_id.map(assign_films(s.movie_id.unique()))

    parts = {k: s[s.split == k] for k in C.SAMPLE}
    # Reviews that earlier model versions were scored on (same draw as before, because of the seed).
    used = parts["test"].sample(C.USED_TEST_REVIEWS, random_state=C.SEED)
    parts["test"] = parts["test"].drop(used.index)
    sample = pd.concat([d if C.SAMPLE[k] is None else d.sample(C.SAMPLE[k], random_state=C.SEED)
                        for k, d in parts.items()])
    summary = pd.DataFrame({
        "films": s.groupby("split").movie_id.nunique(),
        "reviews_available": s.groupby("split").size(),
        "reviews_used": sample.groupby("split").size(),
        "spoiler_share_used": sample.groupby("split").is_spoiler.mean().round(4),
    }).loc[list(C.SAMPLE)]
    summary.to_csv(C.TABLE_DIR / "splits.csv")
    print(log.to_string(index=False), summary.to_string(), sep="\n\n")

    # Fetch text for the sampled rows only, one row group at a time.
    f, start, texts, titles = pq.ParquetFile(C.REVIEWS_PARQUET), 0, {}, {}
    wanted = np.sort(sample.row.to_numpy())
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=["review_text", "review_summary"])
        rows = wanted[(wanted >= start) & (wanted < start + len(t))]
        part = t.take(rows - start)
        texts.update(zip(rows, part["review_text"].to_pylist()))
        titles.update(zip(rows, part["review_summary"].to_pylist()))
        start += len(t)
    sample["review_text"] = sample.row.map(texts)
    sample["review_summary"] = sample.row.map(titles)
    cols = ["row", "movie_id", "user_id", "rating", "review_date", "n_words",
            "mentions_spoiler", "is_spoiler", "split", "review_text", "review_summary"]
    sample[cols].to_parquet(C.DATA_DIR / "model_sample.parquet", index=False)


if __name__ == "__main__":
    main()
