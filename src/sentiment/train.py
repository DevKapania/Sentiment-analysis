"""End-to-end run: clean -> label (VADER + RoBERTa) -> train TF-IDF classifier -> report.

    python -m sentiment.train --data data/youtube_comments_raw.csv

Outputs in artifacts/: labelled.csv, model.joblib, metrics.json, confusion_matrix.png

Why TF-IDF + Logistic Regression instead of the old spaCy-vector + MultinomialNB:
mean-pooled word vectors blur negation ("not good" ~ "good"), and MultinomialNB on
min-max-scaled dense vectors is a poor fit. Word + char n-grams keep negation, slang
and emoji cues, and class_weight="balanced" handles the skew without throwing away
~85% of the data by downsampling (the old notebook trained on 240 rows).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from sentiment.clean import clean_frame
from sentiment.label import LABELS, label_frame


def build_model() -> Pipeline:
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
        ]
    )
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)
    return Pipeline([("features", feats), ("clf", clf)])


def plot_cm(cm: np.ndarray, path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Predicted")
    plt.ylabel("VADER label")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run(data: str, out_dir: str = "artifacts", use_transformer: bool = True, seed: int = 42) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = label_frame(clean_frame(pd.read_csv(data)), use_transformer=use_transformer)
    df.to_csv(out / "labelled.csv", index=False)
    y = df["vader_label"]

    X_tr, X_te, y_tr, y_te = train_test_split(df["clean"], y, test_size=0.2, stratify=y, random_state=seed)
    model = build_model()
    cv_pred = cross_val_predict(model, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    metrics = {
        "n_comments": int(len(df)),
        "label_distribution": y.value_counts().to_dict(),
        "cv_macro_f1": round(f1_score(y_tr, cv_pred, average="macro"), 4),
        "test_macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
        "test_report": classification_report(y_te, pred, output_dict=True, zero_division=0),
    }
    if "roberta_label" in df:
        metrics["vader_vs_roberta_agreement"] = round(float((df["vader_label"] == df["roberta_label"]).mean()), 4)
        metrics["vader_vs_roberta_kappa"] = round(cohen_kappa_score(df["vader_label"], df["roberta_label"]), 4)

    plot_cm(confusion_matrix(y_te, pred, labels=LABELS), out / "confusion_matrix.png")
    joblib.dump(model, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "test_report"}, indent=2))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/youtube_comments_raw.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--no-transformer", action="store_true")
    a = ap.parse_args()
    run(a.data, a.out, use_transformer=not a.no_transformer)
