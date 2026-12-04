"""Labelling: VADER (lexicon, fast) and a pretrained transformer (contextual, multilingual-aware).

Neither is human ground truth. The pipeline reports *agreement* between them and uses
VADER labels only as weak supervision for the lightweight classifier.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

LABELS = ["negative", "neutral", "positive"]
TRANSFORMER = "cardiffnlp/twitter-xlm-roberta-base-sentiment"  # trained on tweets, 8 languages


@lru_cache(maxsize=1)
def _vader():
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        return SentimentIntensityAnalyzer()


def vader_label(text: str, pos: float = 0.05, neg: float = -0.05) -> tuple[str, float]:
    score = _vader().polarity_scores(text)["compound"]
    label = "positive" if score >= pos else "negative" if score <= neg else "neutral"
    return label, score


@lru_cache(maxsize=1)
def _pipe():
    from transformers import pipeline

    return pipeline("sentiment-analysis", model=TRANSFORMER, truncation=True, max_length=128)


def transformer_labels(texts: list[str], batch_size: int = 32) -> list[tuple[str, float]]:
    preds = _pipe()(texts, batch_size=batch_size)
    return [(p["label"].lower(), float(p["score"])) for p in preds]


def label_frame(df: pd.DataFrame, use_transformer: bool = True) -> pd.DataFrame:
    out = df.copy()
    v = out["clean"].map(vader_label)
    out["vader_label"], out["vader_score"] = zip(*v) if len(out) else ([], [])
    if use_transformer and len(out):
        t = transformer_labels(out["clean"].tolist())
        out["roberta_label"], out["roberta_conf"] = zip(*t)
    return out
