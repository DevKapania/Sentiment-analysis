"""Fetch all top-level comments of a YouTube video via the Data API v3.

    export YOUTUBE_API_KEY=...        # never hard-code keys
    python -m sentiment.fetch VIDEO_ID -o data/youtube_comments_raw.csv
"""
from __future__ import annotations

import argparse
import os

import pandas as pd


def fetch_comments(video_id: str, api_key: str, max_comments: int | None = None) -> pd.DataFrame:
    from googleapiclient.discovery import build

    yt = build("youtube", "v3", developerKey=api_key)
    rows, token = [], None
    while True:
        resp = (
            yt.commentThreads()
            .list(part="snippet", videoId=video_id, pageToken=token, maxResults=100, textFormat="plainText")
            .execute()
        )
        for item in resp["items"]:
            s = item["snippet"]["topLevelComment"]["snippet"]
            rows.append({"comment": s["textDisplay"], "published_at": s["publishedAt"], "likes": s["likeCount"]})
        token = resp.get("nextPageToken")
        if not token or (max_comments and len(rows) >= max_comments):
            break
    return pd.DataFrame(rows[:max_comments] if max_comments else rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    ap.add_argument("-o", "--out", default="data/youtube_comments_raw.csv")
    ap.add_argument("--max", type=int, default=None)
    a = ap.parse_args()
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        raise SystemExit("Set YOUTUBE_API_KEY in the environment.")
    df = fetch_comments(a.video_id, key, a.max)
    df.to_csv(a.out, index=False)
    print(f"Saved {len(df)} comments to {a.out}")


if __name__ == "__main__":
    main()
