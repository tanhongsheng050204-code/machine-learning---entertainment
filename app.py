"""Spoiler Check: a Streamlit app around the trained model.

Run:  streamlit run app.py
"""
import csv
import html
import io
import re
from itertools import islice

import pandas as pd
import streamlit as st

from src import config as C
from src.predict import explain, load_best, predict, validate

MAX_ROWS = 5000
EXAMPLES = {
    "Example: no plot details": (
        "I went in with low expectations and had a great time. The acting is strong, the music "
        "fits every scene and the pacing never drags. If you enjoy smart thrillers, go and see "
        "it on a big screen. I would happily watch it again with friends."),
    "Example: reveals the plot": (
        "The whole film builds up to the moment when Daniel finds out that his brother killed "
        "their father. He confronts him at the lake house, they fight, and the brother falls to "
        "his death. In the final scene Daniel burns the letter and lies to his mother about "
        "what happened, so nobody ever learns the truth."),
}

st.set_page_config(page_title="Spoiler Check", page_icon="🎬", layout="centered")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=DM+Sans:wght@400;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp textarea, .stApp button {font-family:'DM Sans',system-ui,sans-serif;}
.stApp h1 {font-family:'Anton','Oswald',Impact,sans-serif; font-weight:400; text-transform:uppercase;
  font-size:clamp(44px,8vw,76px); line-height:1; letter-spacing:0; padding-bottom:.2em;}
.stButton button, .stDownloadButton button {border-radius:999px; min-height:44px;}
.result {border:1px solid rgba(21,20,15,.14); border-radius:28px; background:#FBF9F4; padding:24px 28px; margin:8px 0 16px;}
.result.spoiler {background:#4A1024; color:#FBF9F4;}
.result .label {font-family:'Anton',Impact,sans-serif; text-transform:uppercase; font-size:34px; line-height:1.15;}
.sentence {border:1px solid rgba(21,20,15,.25); border-radius:16px; padding:8px 16px; margin:6px 0; background:#FBF9F4;}
.term {display:inline-block; border:1px solid rgba(21,20,15,.25); border-radius:999px; padding:3px 12px; margin:3px 4px 3px 0; background:#FBF9F4;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_best()


def read_upload(file):
    """Return a DataFrame with a review_text column, or raise ValueError with a clear message."""
    try:
        if file.name.lower().endswith(".txt"):
            lines = (x.strip() for x in io.TextIOWrapper(file, encoding="utf-8-sig"))
            df = pd.DataFrame({"review_text": list(islice(filter(None, lines), MAX_ROWS + 1))})
        else:
            df = pd.read_csv(file, encoding="utf-8-sig", nrows=MAX_ROWS + 1)
    except UnicodeDecodeError:
        raise ValueError("The file is not UTF-8 text. Save it as UTF-8 and try again.")
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        raise ValueError("The file could not be read as a CSV table.")
    if "review_text" not in df.columns:
        raise ValueError("The CSV needs a column named review_text.")
    if df.empty:
        raise ValueError("The file has no reviews.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"The file has too many reviews. The limit is {MAX_ROWS:,}.")
    return df


# A formula sign at the start of a cell, or after a character that some Excel setups
# (for example those using semicolons) treat as the start of a new cell.
FORMULA = re.compile(r"""(^|[;,\t|])((?:[^\S\t]|["'])*)(?=[=+\-@])""")


def safe_csv(df):
    """CSV bytes in which no cell or header can run as a formula in Excel."""
    def fix(v):
        return FORMULA.sub(r"\1'\2", re.sub(r"[\r\n]+", " ", v)) if isinstance(v, str) else v
    out = df.astype(object).map(fix)
    out.columns = [fix(str(c)) for c in df.columns]
    return out.to_csv(index=False, quoting=csv.QUOTE_NONNUMERIC).encode("utf-8-sig")


def show_terms(title, terms):
    if terms:
        st.markdown(f"**{title}**")
        st.markdown("".join(f'<span class="term">{html.escape(t)}</span>' for t, _ in terms),
                    unsafe_allow_html=True)


st.title("Spoiler Check")
st.write("Paste a film review to check whether it gives away the plot.")

try:
    bundle, note = get_model()
except Exception as e:  # missing file or incompatible library version
    st.error(f"The model could not be loaded. {e}")
    st.stop()
if note:
    st.info(note)

one, many, about = st.tabs(["Check one review", "Check a file", "About the model"])

with one:
    for col, (name, text) in zip(st.columns(2), EXAMPLES.items()):
        if col.button(name, width="stretch"):
            st.session_state.review = text
    text = st.text_area("Film review (English)", key="review", height=220,
                        placeholder="Paste or type a review of at least 10 words")
    if st.button("Check review", type="primary"):
        problem = validate(text)
        if problem:
            st.warning(problem)
        else:
            flag, score, known = predict(bundle, [text])
            if not known[0]:
                st.warning("The model does not recognise any words here. It only works for English reviews.")
            else:
                label = "Likely contains spoilers" if flag[0] else "No spoiler found"
                st.markdown(f'<div class="result {"spoiler" if flag[0] else ""}"><div class="label">{label}</div>'
                            f'Model score {score[0]:.2f}. Reviews scoring {bundle["threshold"]:.2f} or more are flagged.</div>',
                            unsafe_allow_html=True)
                if "bert" in bundle:
                    key = bundle["bert"].explain(text)
                    if key and flag[0]:
                        st.markdown("**Sentences that raised the score most**")
                        for sentence, _ in key:
                            st.markdown(f'<div class="sentence">{html.escape(sentence)}</div>', unsafe_allow_html=True)
                up, down = explain(bundle, text)
                show_terms("Words that raised the score", up)
                show_terms("Words that lowered the score", down)
                st.caption("The model can be wrong. The score is not a probability.")

with many:
    st.write(f"Upload a CSV with a `review_text` column, or a TXT file with one review per line (up to {MAX_ROWS:,}).")
    file = st.file_uploader("Reviews file", type=["csv", "txt"])
    if file:
        try:
            df = read_upload(file)
        except ValueError as e:
            st.error(str(e))
        else:
            texts = df.review_text.where(df.review_text.notna(), "").astype(str)
            df["problem"] = [validate(t) or "" for t in texts]
            ok = df.problem == ""
            df["prediction"], df["score"] = "Not checked", float("nan")
            if ok.any():
                bar = st.progress(0.0, "Checking reviews")
                flag, score, known = predict(bundle, texts[ok].tolist(),
                                             lambda f: bar.progress(f, "Checking reviews"))
                bar.empty()
                df.loc[ok, "score"] = score.round(3)
                df.loc[ok, "prediction"] = ["Spoiler" if f else "No spoiler" for f in flag]
                bad = df.index[ok][~known]
                df.loc[bad, "prediction"], df.loc[bad, "score"] = "Not checked", float("nan")
                df.loc[bad, "problem"] = "No recognised English words."
            a, b, c = st.columns(3)
            a.metric("Spoiler", int((df.prediction == "Spoiler").sum()))
            b.metric("No spoiler", int((df.prediction == "No spoiler").sum()))
            c.metric("Not checked", int((df.prediction == "Not checked").sum()))
            st.dataframe(df[["prediction", "score", "review_text", "problem"]], hide_index=True)
            st.download_button("Download results", safe_csv(df),
                               "spoiler_results.csv", "text/csv")

with about:
    kind = "a language model that reads words in context" if "bert" in bundle else "TF-IDF word counts"
    st.write(f"**Model:** {bundle['name']} ({kind}). **Settings:** `{bundle['params']}`")
    results = C.TABLE_DIR / "test_results.csv"
    if results.exists():
        st.write("Results on reviews of films the model never saw in training:")
        cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
        st.dataframe(pd.read_csv(results)[cols].round(3), hide_index=True)
    st.write("Warnings such as \"spoiler alert\" are removed before scoring, so the model judges the content "
             "and not the reviewer's own warning.")
