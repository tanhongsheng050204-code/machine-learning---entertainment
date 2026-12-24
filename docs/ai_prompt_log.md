# AI prompt log

Record of AI use for the Appendix. The brief requires every prompt to be listed. Add each new prompt, from every group member and every AI tool, on the day it is used.

## 24 December 2026, Claude Code (Claude Opus 5.6)

Used by: Tan Hong Sheng

| No. | Prompt (exact words) | What the AI did |
|---|---|---|
| 1 | No text. Two attachments only: the project brief (PDF) and a screenshot of the group's dataset registration | Read the brief, checked the empty project folder, and suggested the task (spoiler classification), using F1 and recall, and splitting by film |
| 2 | "just dive in, start with the data loading and exploration and help me to build all for the report" | Wrote the code in `src/`, `app.py` and `tests/`, ran it, and generated the figures and tables in `reports/`. Wrote the README, this log and `docs/report_evidence.md` |
| 3 | "show me the final results when training is done" | Reported the final test results |
| 4 | "commit and push everything to github" | Committed the project files and pushed them to GitHub. An automated security check then flagged three issues in the app and text cleaning, which the AI fixed |
| 5 | "yes, merge spoiler-check into main and push it" | Merged the branch into `main` and pushed it. A second security check found a gap in the CSV export fix, which the AI closed |
| 6 | "yes, merge the fix into main and push it" | Merged the CSV export fix into `main`, ran the tests and pushed it |
| 7 | "help me with the slides" | Built the slide file in `slides/` with Python code: layout, tables, charts, architecture diagram and measured numbers. Speaker notes list facts, evidence files and likely questions. The group writes the text in the boxes marked "[Write: ...]" |
| 8 | "yes, commit the slides and push to main" | Committed the slide file and this log, and pushed them to `main` |
| 9 | "help me with the report" | Built the Word file in `reports/` with Python code: cover page, headings, figures, tables, captions, reference list and this appendix. Comments list facts and evidence files. The group writes the text in the boxes marked "[Write, ...]". Fixed a rounding error in the results table and retook the app screenshots |
| 10 | "yes, commit the report and push to main" | Committed the report, the corrected figures and results, and this log, and pushed them to `main` |
| 11 | "help me put the ZIP together" | Built the source code ZIP from the project files and tested it in a clean folder |
| 12 | "yes, commit the prompt log and push to main" | Committed this log, pushed it to `main` and rebuilt the ZIP with it |

### Choices the AI proposed in the code

The group should review each one, then keep or change it, and be able to explain it in the Q&A.

- Use only reviews from 2005 onwards
- Remove texts that appear with both labels, repeated texts and texts under 10 words
- Split by film, 70/15/15, and sample 100,000 / 25,000 / 25,000 reviews
- Remove spoiler warnings such as "SPOILER ALERT" before training
- Use TF-IDF with single words and word pairs
- Compare Naive Bayes, Logistic Regression, Linear SVM and Random Forest, with the search values in `src/train.py`
- Pick models by validation average precision, and thresholds by validation F1
- The pipeline was evaluated on the test set twice. After the first run, the term list showed that "alert" was left behind from "spoiler alert". The cleaning rule was fixed and everything was retrained
