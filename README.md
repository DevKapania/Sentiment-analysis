# YouTube Comment Sentiment Pipeline

An end-to-end NLP pipeline that collects YouTube comments, cleans them at scale with **PySpark**, labels them with a **lexicon model (VADER)** and a **multilingual transformer (XLM-RoBERTa)**, trains a fast **TF-IDF + Logistic Regression** classifier, and serves all three in a **Streamlit** app.

**Stack:** Python · YouTube Data API v3 · PySpark · NLTK VADER · Hugging Face Transformers · scikit-learn · Streamlit · GitHub Actions

---

## Pipeline

```mermaid
flowchart LR
    A[YouTube Data API] --> B[Clean<br/>HTML, URLs, mentions,<br/>timestamps, dedup]
    B --> C1[VADER<br/>lexicon labels]
    B --> C2[XLM-RoBERTa<br/>transformer labels]
    C1 --> D[TF-IDF word + char n-grams<br/>+ Logistic Regression]
    C1 & C2 --> E[Agreement analysis<br/>accuracy, Cohen's kappa]
    D --> F[Streamlit app]
    C2 --> F
```

| Stage | Module | Notes |
|---|---|---|
| Collect | `src/sentiment/fetch.py` | Paginated `commentThreads` calls; the API key comes from the `YOUTUBE_API_KEY` env var |
| Clean | `src/sentiment/clean.py` | Removes HTML entities, URLs, @mentions and timestamps; keeps emoji; drops author handles |
| Scale-out | `src/sentiment/spark_job.py` | The same cleaning and labelling as Spark `pandas_udf`s, written to Parquet |
| Label | `src/sentiment/label.py` | VADER compound score at ±0.05; `cardiffnlp/twitter-xlm-roberta-base-sentiment`, chosen because many comments aren't in English |
| Train | `src/sentiment/train.py` | 5-fold stratified CV, held-out test split, saves model, metrics and confusion matrix |
| Serve | `app.py` | Single comment or batch CSV, with all three models side by side |

### What changed from v1 (see `notebooks/`)
The first version (notebook 03) averaged spaCy word vectors and trained Multinomial Naive Bayes on **240 downsampled comments**. It reached **46% accuracy**, below what you'd expect from a 3-class baseline. v2 fixes the main problems:
- **Negation.** Averaged word vectors make "not good" look like "good". Word and character n-grams keep that difference, along with slang and emoji cues.
- **Wasted data.** v1 threw away about 85% of the comments to balance the classes. v2 trains on all of them and uses `class_weight="balanced"` instead.
- **Model fit.** Multinomial NB expects counts, not min-max-scaled dense vectors. v2 uses Logistic Regression.
- **Honest evaluation.** VADER labels are *weak* labels, not human ground truth. v2 measures how often VADER agrees with an independent transformer (accuracy and Cohen's κ), so the label noise is visible.

## Results

Run `python -m sentiment.train` and copy the values from `artifacts/metrics.json`:

| Metric | Value |
|---|---|
| Comments after cleaning | _fill in_ |
| TF-IDF + LR macro-F1 (5-fold CV) | _fill in_ |
| TF-IDF + LR macro-F1 (held-out test) | _fill in_ |
| VADER vs XLM-RoBERTa agreement / κ | _fill in_ |
| v1 baseline (spaCy + NB) accuracy | 0.46 |

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=src

# optional: collect fresh comments
export YOUTUBE_API_KEY=...
python -m sentiment.fetch <VIDEO_ID> -o data/youtube_comments_raw.csv

python -m sentiment.train --data data/youtube_comments_raw.csv   # add --no-transformer for a CPU-light run
streamlit run app.py

# large dumps
spark-submit src/sentiment/spark_job.py data/youtube_comments_raw.csv data/spark_out
```

## Repository layout

```
src/sentiment/   fetch, clean, label, spark_job, train
app.py           Streamlit app
notebooks/       original exploratory notebooks (v1: Colab + Databricks)
data/            ~1.9k comments from a Red Bull video
tests/           unit tests (run in CI)
```

## Limitations
- Labels come from models, not human annotators. For a production system I'd hand-label a few hundred comments as a gold test set.
- The data comes from a single video, so the topic and vocabulary are narrow.
