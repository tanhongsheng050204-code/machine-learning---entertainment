# Evidence for each report section

Where to find the figures, tables and code for each section of the brief. The group writes the text. Figures are in `reports/figures/`, tables in `reports/tables/`.

| Report section | Figures | Tables | Code | Questions for the group to answer |
|---|---|---|---|---|
| Introduction | | | | Who needs this, and what goes wrong for them today? What is out of scope? |
| Dataset: source and attributes | | `dataset_overview`, `summary_by_class` | `load_data.py` | What does each column mean? Who applied the spoiler labels? |
| Dataset: quality and limits | 03 | `data_quality`, `mentions_word_spoiler` | `review_stats.py` | Why is the spoiler share so low before 2005? Can labels be wrong? |
| Dataset: exploration | 01 to 06 | `genre` | `eda.py` | Which patterns could help or mislead a model? |
| Preprocessing | | `cleaning_log`, `splits`, `ablation_spoiler_word` | `text.py`, `make_splits.py` | Why split by film? Why remove spoiler warnings? |
| Algorithms and configuration | | `tuning_results`, `feature_ablation`, `distilbert_training` | `train.py`, `bert_train.py` | Why these five? What does each setting control? How is class imbalance handled? |
| System architecture and interface | 12 to 17 | | `app.py`, `predict.py` | How does the app repeat the training preprocessing? |
| Results and comparison | 07, 08, 09 | `test_results`, `threshold_tradeoff`, `model_improvement` | `evaluate.py` | Why is accuracy misleading here? Is DistilBERT really better, and is it worth the larger size? |
| Error analysis | 11 | `error_by_group`, `error_examples`, `top_terms` | `evaluate.py` | How does review length affect errors? Read the examples: is the model wrong, or the label? |
| Limitations and future work | 10 | `learning_curve` | `experiments.py` | Would more data help? What can word counts not capture? |
| Appendix | | | `docs/ai_prompt_log.md` | Contributions of each member |

## How to read `test_results.csv`

- `f1_ci_low`, `f1_ci_high`: 95% interval for F1, found by resampling whole films 1,000 times.
- `f1_diff_final_minus_this_low`, `..._high`: 95% interval for the final model's F1 minus this model's F1. If it includes 0, the test does not show a clear difference.
- Precision, recall and F1 are for the spoiler class.

## Which test reviews were used

- The first version of the project was scored twice on 25,000 test reviews. After that, the training set was enlarged, so those reviews could no longer count as unseen.
- The final results use the other 43,332 reviews of the same 236 test films. The four word-count models were scored on them once. DistilBERT was added after that, so for DistilBERT these reviews had already been used once. No training, setting or threshold used any test review. State this in the report.
- `model_improvement.csv` compares the first version and the later models on these 43,332 reviews.
- `threshold_tradeoff.csv` shows each model with the threshold set for F1 (used) and for accuracy. Both thresholds were chosen on validation data.
