"""
Sentiment analysis engine using VADER (Valence Aware Dictionary and sEntiment Reasoner).
Provides scoring, labeling, explainability, and batch processing for social media text.

Reference: Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for
Sentiment Analysis of Social Media Text. ICWSM-14.
"""

from dataclasses import dataclass, field
from typing import Optional
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# ===== DATA MODELS =====

@dataclass
class SentimentResult:
    """
    Immutable result object for a single analyzed piece of text.
    Holds all VADER scores plus metadata from the source post.
    """
    text: str
    compound: float           # -1.0 to 1.0, primary normalized score
    positive: float           # 0.0 to 1.0, proportion positive
    negative: float           # 0.0 to 1.0, proportion negative
    neutral: float            # 0.0 to 1.0, proportion neutral
    label: str                # "POSITIVE", "NEGATIVE", or "NEUTRAL"
    confidence: str           # "High", "Medium", or "Low"
    source: str = "manual"    # "reddit", "review", or "manual"
    post_score: Optional[int] = None        # Reddit upvote score
    num_comments: Optional[int] = None
    created_utc: Optional[float] = None    # Unix timestamp
    post_id: Optional[str] = None
    author: Optional[str] = None

    def is_positive(self) -> bool:
        """Return True if label is POSITIVE."""
        return self.label == "POSITIVE"

    def is_negative(self) -> bool:
        """Return True if label is NEGATIVE."""
        return self.label == "NEGATIVE"

    def get_compound_display(self) -> str:
        """Return compound score formatted to 3 decimal places."""
        return f"{self.compound:.3f}"

    def __str__(self) -> str:
        return f"{self.label} ({self.compound:.3f}) - {self.confidence} confidence"


@dataclass
class AggregateStats:
    """
    Summary statistics across a batch of SentimentResult objects.
    Drives the 4 KPI metric cards in the Streamlit dashboard.
    """
    total_analyzed: int
    avg_compound: float
    positive_count: int
    negative_count: int
    neutral_count: int
    positive_pct: float       # 0 to 100
    negative_pct: float
    neutral_pct: float
    most_positive_text: str
    most_negative_text: str


# ===== MAIN CLASS =====

class SentimentAnalyzer:
    """
    Wraps VADER SentimentIntensityAnalyzer with explainability and
    batch processing. Stateless — safe to cache with @st.cache_resource.

    VADER thresholds from Hutto & Gilbert (2014):
        compound >= 0.05  → POSITIVE
        compound <= -0.05 → NEGATIVE
        otherwise         → NEUTRAL
    """

    # VADER thresholds (from original paper)
    POSITIVE_THRESHOLD = 0.05
    NEGATIVE_THRESHOLD = -0.05

    # Confidence level cutoffs by abs(compound) magnitude
    HIGH_CONFIDENCE_THRESHOLD = 0.5
    MEDIUM_CONFIDENCE_THRESHOLD = 0.2

    VADER_HEURISTIC_RULES = [
        "ALLCAPS amplifies sentiment (e.g., 'GREAT' scores higher than 'great')",
        "Punctuation boosts intensity (e.g., 'great!!!' > 'great')",
        "Negation flips polarity (e.g., 'not good' becomes negative)",
        "Booster words modify intensity (e.g., 'very', 'extremely', 'barely')",
        "Contrastive conjunctions reduce prior sentiment (e.g., 'but')",
        "Emoji and emoticons carry sentiment weight (e.g., ':)', ':(')",
    ]

    MODEL_LIMITATIONS = [
        "May miss sarcasm and irony — VADER takes text at face value",
        "Optimized for English; accuracy drops significantly for other languages",
        "Not trained on domain-specific jargon (finance, medicine, gaming slang)",
        "Short texts with no clear sentiment words default to NEUTRAL",
        "Compound score near 0 does not always mean the text is truly neutral",
    ]

    def __init__(self):
        self._vader = SentimentIntensityAnalyzer()

    def analyze_text(
        self,
        text: str,
        source: str = "manual",
        post_score: Optional[int] = None,
        num_comments: Optional[int] = None,
        created_utc: Optional[float] = None,
        post_id: Optional[str] = None,
        author: Optional[str] = None,
    ) -> SentimentResult:
        """
        Analyze a single text string with VADER.

        Args:
            text: The text to analyze. Empty/None returns a neutral result.
            source: Origin label ("reddit", "review", "manual")
            post_score: Reddit upvote score for scatter plot correlation
            num_comments: Post comment count stored as metadata
            created_utc: Unix timestamp for time-series chart
            post_id: Reddit post ID for deduplication
            author: Reddit username for display

        Returns:
            SentimentResult with all scores, label, confidence, and metadata

        Example:
            >>> analyzer = SentimentAnalyzer()
            >>> result = analyzer.analyze_text("I love this!")
            >>> result.label
            'POSITIVE'
        """
        if not text or not text.strip():
            return SentimentResult(
                text=text or "",
                compound=0.0,
                positive=0.0,
                negative=0.0,
                neutral=1.0,
                label="NEUTRAL",
                confidence="Low",
                source=source,
                post_score=post_score,
                num_comments=num_comments,
                created_utc=created_utc,
                post_id=post_id,
                author=author,
            )

        scores = self._vader.polarity_scores(text)
        compound = scores["compound"]
        label = self.get_label(compound)
        confidence = self.get_confidence(compound)

        return SentimentResult(
            text=text,
            compound=compound,
            positive=scores["pos"],
            negative=scores["neg"],
            neutral=scores["neu"],
            label=label,
            confidence=confidence,
            source=source,
            post_score=post_score,
            num_comments=num_comments,
            created_utc=created_utc,
            post_id=post_id,
            author=author,
        )

    def analyze_batch(
        self,
        texts: list,
        sources: Optional[list] = None,
        metadata: Optional[list] = None,
    ) -> list:
        """
        Analyze a list of texts. Returns results in the same order as inputs.

        Args:
            texts: List of text strings
            sources: Optional parallel list of source labels. Defaults to "manual".
            metadata: Optional list of dicts with keys:
                      post_score, num_comments, created_utc, post_id, author

        Returns:
            List of SentimentResult objects, one per input text
        """
        if not texts:
            return []

        results = []
        for i, text in enumerate(texts):
            source = sources[i] if sources and i < len(sources) else "manual"
            meta = metadata[i] if metadata and i < len(metadata) else {}
            result = self.analyze_text(
                text=text,
                source=source,
                post_score=meta.get("post_score"),
                num_comments=meta.get("num_comments"),
                created_utc=meta.get("created_utc"),
                post_id=meta.get("post_id"),
                author=meta.get("author"),
            )
            results.append(result)

        return results

    def get_label(self, compound: float) -> str:
        """
        Convert a VADER compound score to a human-readable label.
        Uses standard thresholds from Hutto & Gilbert (2014).

        Returns:
            "POSITIVE" if compound >= 0.05
            "NEGATIVE" if compound <= -0.05
            "NEUTRAL"  otherwise
        """
        if compound >= self.POSITIVE_THRESHOLD:
            return "POSITIVE"
        elif compound <= self.NEGATIVE_THRESHOLD:
            return "NEGATIVE"
        else:
            return "NEUTRAL"

    def get_confidence(self, compound: float) -> str:
        """
        Derive a plain-English confidence level from the compound score magnitude.

        Returns:
            "High"   if abs(compound) >= 0.5
            "Medium" if abs(compound) >= 0.2
            "Low"    otherwise
        """
        magnitude = abs(compound)
        if magnitude >= self.HIGH_CONFIDENCE_THRESHOLD:
            return "High"
        elif magnitude >= self.MEDIUM_CONFIDENCE_THRESHOLD:
            return "Medium"
        else:
            return "Low"

    def get_explanation(self, result: SentimentResult) -> dict:
        """
        Generate a human-readable explanation of how VADER scored this text.
        Powers the Responsible AI / Explainability panel in the dashboard.

        Returns a dict with keys:
            algorithm        — model name and approach
            compound_meaning — plain-English description of the compound score
            score_breakdown  — formatted pos/neg/neu proportions
            threshold_rule   — explains why this label was assigned
            confidence_reason — explains the confidence level
            limitations      — list of model limitation bullet points
        """
        label = result.label
        compound = result.compound
        confidence = result.confidence

        # Threshold rule explanation
        if label == "POSITIVE":
            threshold_rule = (
                f"Labeled POSITIVE because compound score ({compound:.3f}) "
                f">= {self.POSITIVE_THRESHOLD} (VADER positive threshold)"
            )
        elif label == "NEGATIVE":
            threshold_rule = (
                f"Labeled NEGATIVE because compound score ({compound:.3f}) "
                f"<= {self.NEGATIVE_THRESHOLD} (VADER negative threshold)"
            )
        else:
            threshold_rule = (
                f"Labeled NEUTRAL because compound score ({compound:.3f}) "
                f"falls between {self.NEGATIVE_THRESHOLD} and {self.POSITIVE_THRESHOLD}"
            )

        # Confidence reason explanation
        magnitude = abs(compound)
        if confidence == "High":
            confidence_reason = (
                f"High confidence: |compound| = {magnitude:.3f} >= {self.HIGH_CONFIDENCE_THRESHOLD}. "
                "Strong, unambiguous sentiment signal."
            )
        elif confidence == "Medium":
            confidence_reason = (
                f"Medium confidence: |compound| = {magnitude:.3f} is between "
                f"{self.MEDIUM_CONFIDENCE_THRESHOLD} and {self.HIGH_CONFIDENCE_THRESHOLD}. "
                "Moderate sentiment signal."
            )
        else:
            confidence_reason = (
                f"Low confidence: |compound| = {magnitude:.3f} < {self.MEDIUM_CONFIDENCE_THRESHOLD}. "
                "Weak or mixed sentiment signal — interpret with caution."
            )

        return {
            "algorithm": (
                "VADER (Valence Aware Dictionary and sEntiment Reasoner) — "
                "a lexicon and rule-based model specifically tuned for social media text. "
                "It uses a curated sentiment dictionary combined with grammatical heuristics."
            ),
            "compound_meaning": (
                "The compound score is a normalized, weighted composite of all word-level "
                "valence scores in the text, ranging from -1 (most negative) to +1 (most positive). "
                "It is the single most useful metric for overall sentiment."
            ),
            "score_breakdown": (
                f"pos={result.positive:.3f}  |  "
                f"neu={result.neutral:.3f}  |  "
                f"neg={result.negative:.3f}  |  "
                f"compound={result.compound:.3f}"
            ),
            "threshold_rule": threshold_rule,
            "confidence_reason": confidence_reason,
            "limitations": self.MODEL_LIMITATIONS,
        }

    def aggregate_stats(self, results: list) -> AggregateStats:
        """
        Compute summary statistics across a batch of SentimentResult objects.
        Drives all 4 KPI metric cards and chart data in the dashboard.

        Returns:
            AggregateStats with counts, percentages, and extreme examples.
        """
        if not results:
            return AggregateStats(
                total_analyzed=0,
                avg_compound=0.0,
                positive_count=0,
                negative_count=0,
                neutral_count=0,
                positive_pct=0.0,
                negative_pct=0.0,
                neutral_pct=0.0,
                most_positive_text="N/A",
                most_negative_text="N/A",
            )

        total = len(results)
        compounds = [r.compound for r in results]
        avg_compound = sum(compounds) / total

        positive_count = sum(1 for r in results if r.label == "POSITIVE")
        negative_count = sum(1 for r in results if r.label == "NEGATIVE")
        neutral_count = sum(1 for r in results if r.label == "NEUTRAL")

        positive_pct = (positive_count / total) * 100
        negative_pct = (negative_count / total) * 100
        neutral_pct = (neutral_count / total) * 100

        most_positive = max(results, key=lambda r: r.compound)
        most_negative = min(results, key=lambda r: r.compound)

        return AggregateStats(
            total_analyzed=total,
            avg_compound=avg_compound,
            positive_count=positive_count,
            negative_count=negative_count,
            neutral_count=neutral_count,
            positive_pct=positive_pct,
            negative_pct=negative_pct,
            neutral_pct=neutral_pct,
            most_positive_text=most_positive.text[:200],
            most_negative_text=most_negative.text[:200],
        )

    def get_vader_lexicon_info(self) -> dict:
        """
        Return metadata about the VADER lexicon for the AI transparency panel.
        """
        return {
            "lexicon_size": len(self._vader.lexicon),
            "version": "vaderSentiment 3.3.2",
            "paper_citation": (
                "Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based "
                "Model for Sentiment Analysis of Social Media Text. ICWSM-14."
            ),
            "heuristic_rules": self.VADER_HEURISTIC_RULES,
        }
