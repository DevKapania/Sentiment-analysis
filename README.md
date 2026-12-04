# YouTube Comment Sentiment Analysis

Sentiment analysis on YouTube comments. Collects comments with the YouTube Data API, cleans them (pandas, or PySpark for bigger dumps), labels them with VADER and a multilingual RoBERTa model, trains a TF-IDF + Logistic Regression classifier, and has a small Streamlit app to try it out.

Stack: Python, YouTube Data API, PySpark, NLTK (VADER), Hugging Face Transformers, scikit-learn, Streamlit.

## Pipeline

```mermaid
flowchart LR
    A[YouTube API] --> B[cleaning]
    B --> C1[VADER labels]
    B --> C2[XLM-RoBERTa labels]
    C1 --> D[TF-IDF + Logistic Regression]
    C1 --> E[agreement check]
    C2 --> E
    D --> F[Streamlit app]
```

| Step | File |
|---|---|
| Fetch comments | `src/sentiment/fetch.py`, reads the key from `YOUTUBE_API_KEY` |
| Clean text | `src/sentiment/clean.py`, removes HTML, links, @mentions and timestamps, keeps emojis |
| Same thing on Spark | `src/sentiment/spark_job.py` |
| Labelling | `src/sentiment/label.py`, VADER plus `cardiffnlp/twitter-xlm-roberta-base-sentiment` (a lot of the comments aren't in English) |
| Training + metrics | `src/sentiment/train.py` |
| App | `app.py` |

## v1 vs v2

The first version is in `notebooks/` (originally on Colab + Databricks). It used averaged spaCy word vectors with Multinomial Naive Bayes, trained on only 240 comments after downsampling. It got 46% accuracy.

What I changed in v2:
- Switched to TF-IDF with word and char n-grams. Averaged word vectors lose negation ("not good" ends up close to "good").
- Kept all the data and used `class_weight="balanced"` instead of downsampling.
- Used Logistic Regression. NB doesn't make much sense on min-max-scaled dense vectors.
- The labels come from VADER, not people, so I also compare VADER with RoBERTa (accuracy + Cohen's kappa) to see how noisy they are.

## Results

From `python -m sentiment.train` (`artifacts/metrics.json`):

| | |
|---|---|
| Comments after cleaning | TBD |
| Macro-F1, 5-fold CV | TBD |
| Macro-F1, test split | TBD |
| VADER vs RoBERTa agreement / kappa | TBD |
| v1 (spaCy + NB) accuracy | 0.46 |

## Running

```bash
pip install -r requirements.txt
export PYTHONPATH=src

# optional: fetch new comments
export YOUTUBE_API_KEY=...
python -m sentiment.fetch <VIDEO_ID> -o data/youtube_comments_raw.csv

python -m sentiment.train --data data/youtube_comments_raw.csv   # --no-transformer to skip RoBERTa
streamlit run app.py

# Spark version
spark-submit src/sentiment/spark_job.py data/youtube_comments_raw.csv data/spark_out
```

## Limitations
- No human-labelled test set. Hand-labelling a few hundred comments would be the next step.
- All comments come from one video, so the vocabulary is narrow.
