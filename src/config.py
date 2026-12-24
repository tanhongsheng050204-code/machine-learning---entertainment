"""Shared paths and settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The raw files are ~1 GB, so by default they live outside the project folder
# (which may be cloud-synced). Set IMDB_DATA_DIR to use another location.
RAW_DIR = Path(os.environ.get("IMDB_DATA_DIR", Path.home() / "datasets" / "imdb-spoiler"))
REVIEWS_JSON = RAW_DIR / "IMDB_reviews.json"
MOVIES_JSON = RAW_DIR / "IMDB_movie_details.json"
REVIEWS_PARQUET = RAW_DIR / "reviews.parquet"
MOVIES_PARQUET = RAW_DIR / "movies.parquet"

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"
for _d in (DATA_DIR, MODEL_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/rmisra/imdb-spoiler-dataset"
SEED = 42

# --- Data decisions (each one is reported in reports/tables/cleaning_log.csv) ---
MIN_YEAR = 2005      # before 2005 few reviews were tagged as spoilers (labels look unreliable)
MIN_WORDS = 10       # shorter texts are not meaningful reviews
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}      # share of FILMS in each split
# Reviews used from each split. None = all of them.
# The first version of the project trained on 100,000 reviews and scored its models on a random
# 25,000 test reviews. Those 25,000 are now left out, so the final test uses only reviews that
# no earlier model was scored on.
SAMPLE = {"train": None, "val": 25_000, "test": None}
USED_TEST_REVIEWS = 25_000
VOCAB_REVIEWS = 100_000  # training reviews used to choose the vocabulary (all would need too much memory)
FEATURE_DIR = RAW_DIR / "features"  # ~800 MB of TF-IDF arrays, kept outside the project folder
