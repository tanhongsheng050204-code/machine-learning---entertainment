"""Step 2: compute one row of simple statistics per review (no text kept).

Run:  python -m src.review_stats

These small statistics are enough for the data quality checks and most of the
exploratory plots, so later steps need not load the full text.
"""
import hashlib
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow.parquet as pq

from src import config as C

OUT = C.DATA_DIR / "review_stats.parquet"


def stats_for_group(i):
    df = pq.ParquetFile(C.REVIEWS_PARQUET).read_row_group(i).to_pandas()
    text = df.pop("review_text").fillna("")
    df["review_summary_chars"] = df.pop("review_summary").fillna("").str.len()
    df["n_chars"] = text.str.len()
    df["n_words"] = text.str.split().str.len()
    df["mentions_spoiler"] = text.str.contains("spoiler", case=False, regex=False)
    df["text_hash"] = [hashlib.md5(t.strip().lower().encode()).hexdigest() for t in text]
    return df


def main():
    n = pq.ParquetFile(C.REVIEWS_PARQUET).num_row_groups
    with ProcessPoolExecutor(4) as pool:
        out = pd.concat(pool.map(stats_for_group, range(n)), ignore_index=True)
    out.to_parquet(OUT, index=False)
    print("Saved", OUT, out.shape)


if __name__ == "__main__":
    main()
