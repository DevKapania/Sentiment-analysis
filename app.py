"""Streamlit app: analyse a single comment or a CSV of comments.

    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from sentiment.clean import clean_frame, clean_text  # noqa: E402
from sentiment.label import transformer_labels, vader_label  # noqa: E402

MODEL_PATH = Path("artifacts/model.joblib")

st.set_page_config(page_title="YouTube Comment Sentiment", page_icon="💬", layout="wide")
st.title("YouTube comment sentiment")
st.caption("VADER (lexicon) · TF-IDF + Logistic Regression · XLM-RoBERTa (transformer)")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


model = load_model()
use_tf = st.sidebar.checkbox("Use transformer (slower, first run downloads ~1 GB)", value=False)

tab1, tab2 = st.tabs(["Single comment", "Batch CSV"])

with tab1:
    text = st.text_area("Comment", "This is the best video I've seen all year 🔥")
    if st.button("Analyse") and text.strip():
        c = clean_text(text)
        cols = st.columns(3)
        lab, score = vader_label(c)
        cols[0].metric("VADER", lab, f"{score:+.2f}")
        if model is not None:
            cols[1].metric("TF-IDF + LR", model.predict([c])[0])
        if use_tf:
            l2, conf = transformer_labels([c])[0]
            cols[2].metric("XLM-RoBERTa", l2, f"{conf:.0%}")

with tab2:
    f = st.file_uploader("CSV with a 'comment' column", type="csv")
    if f is not None:
        df = clean_frame(pd.read_csv(f))
        df["vader"] = df["clean"].map(lambda t: vader_label(t)[0])
        if model is not None:
            df["tfidf_lr"] = model.predict(df["clean"])
        if use_tf:
            df["roberta"] = [label for label, _ in transformer_labels(df["clean"].tolist())]
        st.bar_chart(df["vader"].value_counts())
        st.dataframe(df, use_container_width=True)
        st.download_button("Download results", df.to_csv(index=False), "sentiment_results.csv")
