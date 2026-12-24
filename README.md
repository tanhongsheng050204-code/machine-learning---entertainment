# Spoiler Check

Predicts whether an English film review contains spoilers. SAIA 2113 Machine Learning project, group G01 (Entertainment).

Dataset: [IMDB Spoiler Dataset](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset) by Rishabh Misra (Kaggle).

## Run the app

Made with Python 3.14. The trained model is included, so the dataset is not needed.

```
python -m venv .venv
.venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Try `samples/demo_reviews.csv` in the "Check a file" tab.

## Rebuild everything from the raw data

Run from the project folder, in this order:

| Step | Command | Result |
|---|---|---|
| 1 | `python -m src.load_data` | Downloads the dataset (348 MB, no login) and converts it. Needs about 2 GB of disk |
| 2 | `python -m src.review_stats` | Statistics per review |
| 3 | `python -m src.eda` | Exploration figures and tables |
| 4 | `python -m src.make_splits` | Cleaning and the split by film |
| 5 | `python -m src.train` | Tuning and training, saves `models/spoiler_model.joblib` |
| 6 | `python -m src.experiments` | Learning curve, extra inputs and the "spoiler" word experiment |
| 7 | `python -m src.evaluate` | Test results, figures and error analysis |

Training uses all 306,850 training reviews. Steps 5 and 6 need about 4 GB of free memory and can take over 10 minutes.

Raw data is stored in `~/datasets/imdb-spoiler`. Set the `IMDB_DATA_DIR` environment variable to use another folder.

Run the tests with `python -m pytest tests`.

## Folders

- `src/`: pipeline code. Settings such as the year filter and sample sizes are in `src/config.py`
- `app.py`: the Streamlit app
- `reports/figures`, `reports/tables`: output for the report
- `models/`: the trained model
- `docs/`: AI prompt log and the list of evidence for each report section
