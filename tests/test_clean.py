import pandas as pd

from sentiment.clean import clean_frame, clean_text
from sentiment.train import build_model


def test_clean_text_strips_noise_keeps_emoji():
    raw = "Love it &amp; <b>wow</b> 2:15 @someone https://x.co soooooo good 🔥"
    out = clean_text(raw)
    assert "&amp;" not in out and "<b>" not in out and "http" not in out and "@someone" not in out
    assert "sooo good" in out and "🔥" in out


def test_clean_frame_dedups_and_drops_author():
    df = pd.DataFrame({"author": ["a", "b", "c"], "comment": ["nice", "nice", ""]})
    out = clean_frame(df)
    assert list(out["clean"]) == ["nice"] and "author" not in out


def test_model_fits_tiny_data():
    X = ["great video", "awful video", "it is a video"] * 4
    y = ["positive", "negative", "neutral"] * 4
    m = build_model().set_params(features__word__min_df=1, features__char__min_df=1)
    m.fit(X, y)
    assert set(m.predict(X)) <= set(y)
