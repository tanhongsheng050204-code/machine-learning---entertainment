"""Step 1: download the IMDB Spoiler Dataset and convert it to Parquet.

Run:  python -m src.load_data

The reviews file has one JSON object per line. It is read in chunks so that
the whole file never has to fit in memory.
"""
import shutil
import urllib.request
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config as C


def download():
    if C.REVIEWS_JSON.exists() and C.MOVIES_JSON.exists():
        print("Raw files already present:", C.RAW_DIR)
        return
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = C.RAW_DIR / "archive.zip"
    if not archive.exists():
        print("Downloading", C.DATASET_URL)
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(C.DATASET_URL, timeout=60) as r, open(partial, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        for target in (C.REVIEWS_JSON, C.MOVIES_JSON):
            member = next(n for n in z.namelist() if n.split("/")[-1] == target.name)
            with z.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    print("Extracted to", C.RAW_DIR)


def convert(chunksize=50_000):
    movies = pd.read_json(C.MOVIES_JSON, lines=True, dtype=False, convert_dates=False)
    movies.to_parquet(C.MOVIES_PARQUET, index=False)
    print("movies:", movies.shape)

    writer, rows = None, 0
    reader = pd.read_json(C.REVIEWS_JSON, lines=True, chunksize=chunksize,
                          dtype=False, convert_dates=False)
    try:
        for chunk in reader:
            chunk["rating"] = pd.to_numeric(chunk["rating"], errors="coerce").astype("float32")
            chunk["review_date"] = pd.to_datetime(chunk["review_date"], format="%d %B %Y",
                                                  errors="coerce")
            chunk["is_spoiler"] = chunk["is_spoiler"].astype(bool)
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(C.REVIEWS_PARQUET, table.schema)
            writer.write_table(table)
            rows += len(chunk)
    finally:
        if writer:
            writer.close()
    print("reviews:", rows)


if __name__ == "__main__":
    download()
    convert()
