"""
CSV loading and preprocessing for offline/demo mode.
Handles both AskReddit CSV format and Yelp-style reviews CSV format.

Column schemas confirmed from actual files:
  AskReddit CSVs:   created_utc, subreddit, author, url, num_comments,
                    score, title, selftext, id, permalink, ...
  filtered_reviews: review_id, user_id, business_id, stars, useful,
                    funny, cool, text, date
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from core.reddit_client import RedditPost


# Required columns (subset) for each format
REDDIT_REQUIRED_COLS = ["title", "selftext", "score", "num_comments",
                         "created_utc", "author", "id"]
REVIEW_REQUIRED_COLS = ["text", "stars", "review_id", "date"]


def clean_text(text) -> str:
    """
    Light preprocessing: converts None/NaN to empty string and strips whitespace.
    Does NOT remove punctuation — VADER relies on '!', ALLCAPS, etc. for heuristics.
    """
    if text is None or (isinstance(text, float)):
        return ""
    return str(text).strip()


def validate_csv_columns(df: pd.DataFrame, required_cols: list, filepath: str) -> None:
    """
    Raise a clear ValueError if any required column is missing from the DataFrame.
    """
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(
            f"CSV file '{filepath}' is missing required columns: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )


def load_reddit_csv(
    filepath: str,
    sample_n: Optional[int] = None,
    random_seed: int = 42,
) -> list:
    """
    Load an AskReddit-format CSV into a list of RedditPost objects.

    Args:
        filepath: Path to CSV file (absolute or relative)
        sample_n: If provided, randomly sample this many rows for speed
        random_seed: Seed for reproducible sampling

    Returns:
        List of RedditPost dataclass instances

    Raises:
        FileNotFoundError if the file does not exist
        ValueError if required columns are missing
    """
    from core.reddit_client import RedditPost  # local import avoids circular dep

    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    df = pd.read_csv(filepath, low_memory=False)
    validate_csv_columns(df, REDDIT_REQUIRED_COLS, filepath)

    if sample_n and sample_n < len(df):
        df = df.sample(n=sample_n, random_state=random_seed)

    posts = []
    for _, row in df.iterrows():
        post = RedditPost(
            post_id=clean_text(row.get("id", "")),
            title=clean_text(row.get("title", "")),
            selftext=clean_text(row.get("selftext", "")),
            score=int(row.get("score", 0)) if pd.notna(row.get("score")) else 0,
            num_comments=int(row.get("num_comments", 0)) if pd.notna(row.get("num_comments")) else 0,
            created_utc=float(row.get("created_utc", 0.0)) if pd.notna(row.get("created_utc")) else 0.0,
            subreddit=clean_text(row.get("subreddit", "unknown")),
            author=clean_text(row.get("author", "[deleted]")),
            url=clean_text(row.get("url", "")),
            permalink=clean_text(row.get("permalink", "")),
        )
        posts.append(post)

    return posts


def load_reviews_csv(
    filepath: str,
    sample_n: Optional[int] = None,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Load a Yelp-style reviews CSV into a pandas DataFrame.
    Keeps star ratings for ground-truth sentiment comparison.

    Args:
        filepath: Path to CSV file
        sample_n: If provided, randomly sample this many rows

    Returns:
        DataFrame with columns: text, stars, review_id, date
        'stars' is float 1.0–5.0 for correlation analysis

    Raises:
        FileNotFoundError if the file does not exist
        ValueError if required columns are missing
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    df = pd.read_csv(filepath, low_memory=False)
    validate_csv_columns(df, REVIEW_REQUIRED_COLS, filepath)

    if sample_n and sample_n < len(df):
        df = df.sample(n=sample_n, random_state=random_seed)

    # Clean text column
    df["text"] = df["text"].apply(clean_text)
    df["stars"] = pd.to_numeric(df["stars"], errors="coerce").fillna(3.0)

    # Drop rows with empty text
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    return df[["review_id", "text", "stars", "date"]].copy()


def posts_to_dataframe(posts: list) -> pd.DataFrame:
    """
    Convert a list of RedditPost objects to a pandas DataFrame.
    Column names are standardized for Streamlit chart functions.

    Returns:
        DataFrame with columns: post_id, title, text, score,
        num_comments, created_utc, subreddit, author
    """
    rows = []
    for post in posts:
        rows.append({
            "post_id": post.post_id,
            "title": post.title,
            "text": post.get_full_text(),
            "score": post.score,
            "num_comments": post.num_comments,
            "created_utc": post.created_utc,
            "subreddit": post.subreddit,
            "author": post.author,
        })
    return pd.DataFrame(rows)
