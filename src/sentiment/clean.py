"""Text cleaning shared by the pandas pipeline, the Spark job and the app."""
from __future__ import annotations

import html
import re

import pandas as pd

_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_TIMESTAMP = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_SPACE = re.compile(r"\s+")
_REPEAT = re.compile(r"(.)\1{3,}")


def clean_text(text: str | None) -> str:
    """Normalise a raw YouTube comment. Emojis are kept: they carry sentiment signal."""
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = _TAG.sub(" ", t)
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = _TIMESTAMP.sub(" ", t)
    t = _REPEAT.sub(r"\1\1\1", t)  # "soooooo" -> "sooo"
    return _SPACE.sub(" ", t).strip()


def clean_frame(df: pd.DataFrame, text_col: str = "comment", min_chars: int = 2) -> pd.DataFrame:
    out = df.copy()
    out["clean"] = out[text_col].map(clean_text)
    out = out[out["clean"].str.len() >= min_chars]
    out = out.drop_duplicates(subset="clean").reset_index(drop=True)
    return out.drop(columns=[c for c in ("author",) if c in out.columns])  # drop personal handles
