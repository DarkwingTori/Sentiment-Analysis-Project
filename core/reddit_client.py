"""
Reddit data fetching using PRAW (Python Reddit API Wrapper).
Credentials are loaded from a .env file. Degrades gracefully when
credentials are not configured — caller checks is_configured first.

Setup:
  1. Create a Reddit "script" app at https://www.reddit.com/prefs/apps
  2. Copy .env.example → .env and fill in your values
  3. Run the app: streamlit run app.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class RedditPost:
    """
    Raw Reddit post data before sentiment analysis.
    Decoupled from SentimentResult so data fetching is independent of analysis.
    """
    post_id: str
    title: str
    selftext: str
    score: int
    num_comments: int
    created_utc: float
    subreddit: str
    author: str
    url: str
    permalink: str

    def get_full_text(self) -> str:
        """
        Return combined title + selftext for VADER analysis.
        Combining gives richer signal than title alone.
        Separator ensures clean tokenization.
        """
        parts = [self.title]
        if self.selftext and self.selftext not in ("[removed]", "[deleted]", ""):
            parts.append(self.selftext)
        return " ".join(parts)

    def get_text_for_display(self, max_chars: int = 200) -> str:
        """Return truncated text safe for table display."""
        full = self.get_full_text()
        if len(full) <= max_chars:
            return full
        return full[:max_chars] + "..."


class RedditClient:
    """
    Wraps a PRAW Reddit instance with error handling and credential validation.
    Designed to degrade gracefully when .env is not configured — the app
    remains functional in Sample Data mode without any credentials.
    """

    def __init__(self):
        """
        Load credentials from environment variables via python-dotenv.
        Sets self.is_configured = True/False without raising on missing creds.
        """
        self.is_configured: bool = False
        self._reddit = None
        self._load_credentials()

    def _load_credentials(self) -> bool:
        """
        Load and validate environment variables. Initializes the PRAW Reddit
        instance if all three required vars are present.

        Returns True if successfully configured, False otherwise.
        """
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass  # dotenv optional — env vars may be set externally

        client_id = os.getenv("REDDIT_CLIENT_ID", "").strip()
        client_secret = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
        user_agent = os.getenv("REDDIT_USER_AGENT", "").strip()

        if not all([client_id, client_secret, user_agent]):
            self.is_configured = False
            return False

        try:
            import praw
            self._reddit = praw.Reddit(
                client_id=client_id,
                client_secret=client_secret,
                user_agent=user_agent,
            )
            self.is_configured = True
            return True
        except Exception:
            self.is_configured = False
            return False

    def fetch_hot_posts(
        self,
        subreddit: str = "AskReddit",
        limit: int = 25,
    ) -> list:
        """
        Fetch the hottest posts from a subreddit.

        Args:
            subreddit: Subreddit name without 'r/' prefix
            limit: Number of posts to fetch (1–100)

        Returns:
            List of RedditPost dataclass instances

        Raises:
            RuntimeError if credentials are not configured
            ConnectionError if the Reddit API is unreachable
        """
        self._require_configured()
        try:
            sub = self._reddit.subreddit(subreddit)
            return [self._submission_to_post(s) for s in sub.hot(limit=limit)]
        except Exception as e:
            raise ConnectionError(f"Failed to fetch hot posts from r/{subreddit}: {e}") from e

    def fetch_new_posts(
        self,
        subreddit: str = "AskReddit",
        limit: int = 25,
    ) -> list:
        """
        Fetch the newest posts from a subreddit.

        Args:
            subreddit: Subreddit name without 'r/' prefix
            limit: Number of posts to fetch (1–100)

        Returns:
            List of RedditPost dataclass instances
        """
        self._require_configured()
        try:
            sub = self._reddit.subreddit(subreddit)
            return [self._submission_to_post(s) for s in sub.new(limit=limit)]
        except Exception as e:
            raise ConnectionError(f"Failed to fetch new posts from r/{subreddit}: {e}") from e

    def fetch_search_posts(
        self,
        query: str,
        subreddit: str = "AskReddit",
        limit: int = 25,
        sort: str = "relevance",
    ) -> list:
        """
        Search for posts matching a query within a subreddit.

        Args:
            query: Search string
            subreddit: Subreddit to search within (use "all" to search everything)
            limit: Number of results (1–100)
            sort: "relevance", "hot", "new", or "top"

        Returns:
            List of RedditPost dataclass instances
        """
        self._require_configured()
        try:
            sub = self._reddit.subreddit(subreddit)
            return [
                self._submission_to_post(s)
                for s in sub.search(query, sort=sort, limit=limit)
            ]
        except Exception as e:
            raise ConnectionError(
                f"Failed to search r/{subreddit} for '{query}': {e}"
            ) from e

    def get_config_status(self) -> dict:
        """
        Return credential configuration status for display in the Streamlit sidebar.

        Returns:
            {
              "configured": bool,
              "client_id_set": bool,
              "secret_set": bool,
              "user_agent_set": bool,
              "message": str  — human-readable status for st.success/st.error
            }
        """
        client_id_set = bool(os.getenv("REDDIT_CLIENT_ID", "").strip())
        secret_set = bool(os.getenv("REDDIT_CLIENT_SECRET", "").strip())
        user_agent_set = bool(os.getenv("REDDIT_USER_AGENT", "").strip())

        if self.is_configured:
            message = "Reddit API credentials loaded successfully."
        else:
            missing = []
            if not client_id_set:
                missing.append("REDDIT_CLIENT_ID")
            if not secret_set:
                missing.append("REDDIT_CLIENT_SECRET")
            if not user_agent_set:
                missing.append("REDDIT_USER_AGENT")
            if missing:
                message = f"Missing credentials: {', '.join(missing)}. See README for setup."
            else:
                message = "Credentials found but PRAW failed to initialize. Check your values."

        return {
            "configured": self.is_configured,
            "client_id_set": client_id_set,
            "secret_set": secret_set,
            "user_agent_set": user_agent_set,
            "message": message,
        }

    def _submission_to_post(self, submission) -> RedditPost:
        """
        Convert a praw.models.Submission to a RedditPost dataclass.
        Handles deleted/removed posts and missing attributes gracefully.
        """
        author_name = "[deleted]"
        try:
            if submission.author:
                author_name = str(submission.author)
        except Exception:
            pass

        selftext = getattr(submission, "selftext", "") or ""
        if selftext in ("[removed]", "[deleted]"):
            selftext = ""

        return RedditPost(
            post_id=str(submission.id),
            title=str(submission.title),
            selftext=selftext,
            score=int(getattr(submission, "score", 0) or 0),
            num_comments=int(getattr(submission, "num_comments", 0) or 0),
            created_utc=float(getattr(submission, "created_utc", 0.0) or 0.0),
            subreddit=str(submission.subreddit),
            author=author_name,
            url=str(getattr(submission, "url", "")),
            permalink=str(getattr(submission, "permalink", "")),
        )

    def _require_configured(self) -> None:
        """Raise RuntimeError if credentials are not configured."""
        if not self.is_configured:
            raise RuntimeError(
                "Reddit credentials are not configured. "
                "Create a .env file with REDDIT_CLIENT_ID, "
                "REDDIT_CLIENT_SECRET, and REDDIT_USER_AGENT. "
                "See README.md for setup instructions."
            )
