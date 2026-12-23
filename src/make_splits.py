"""Step 4: clean, split BY FILM, and draw the modelling sample.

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

    parts = [s[s.split == k].sample(min(n, (s.split == k).sum()), random_state=C.SEED)
             for k, n in C.SAMPLE.items()]
    sample = pd.concat(parts)
    summary = pd.DataFrame({
        "films": s.groupby("split").movie_id.nunique(),
        "reviews_available": s.groupby("split").size(),
        "reviews_used": sample.groupby("split").size(),
        "spoiler_share_used": sample.groupby("split").is_spoiler.mean().round(4),
    }).loc[list(C.SAMPLE)]
    summary.to_csv(C.TABLE_DIR / "splits.csv")
    print(log.to_string(index=False), summary.to_string(), sep="\n\n")

    # Fetch text for the sampled rows only, one row group at a time.
    f, start, texts = pq.ParquetFile(C.REVIEWS_PARQUET), 0, {}
    wanted = np.sort(sample.row.to_numpy())
    for i in range(f.num_row_groups):
        col = f.read_row_group(i, columns=["review_text"]).column(0)
        rows = wanted[(wanted >= start) & (wanted < start + len(col))]
        texts.update(zip(rows, col.take(rows - start).to_pylist()))
        start += len(col)
    sample["review_text"] = sample.row.map(texts)
    cols = ["row", "movie_id", "user_id", "rating", "review_date", "n_words",
            "mentions_spoiler", "is_spoiler", "split", "review_text"]
    sample[cols].to_parquet(C.DATA_DIR / "model_sample.parquet", index=False)


if __name__ == "__main__":
    main()
