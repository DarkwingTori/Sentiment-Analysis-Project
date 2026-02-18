"""
Unit tests for SentimentAnalyzer, SentimentResult, and AggregateStats.

Run with:
    pytest tests/test_analyzer.py -v

All tests are deterministic and require no API credentials or network access.
"""

import sys
import pytest
from pathlib import Path

# Ensure the project root is on the path so core/ is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.analyzer import SentimentAnalyzer, SentimentResult, AggregateStats


# ===== FIXTURES =====

@pytest.fixture
def analyzer():
    """Shared SentimentAnalyzer instance reused across all tests."""
    return SentimentAnalyzer()


@pytest.fixture
def positive_text():
    return "I absolutely love this! It's amazing and wonderful!"


@pytest.fixture
def negative_text():
    return "This is terrible, awful, and completely disgusting. Worst ever."


@pytest.fixture
def neutral_text():
    return "The meeting is scheduled for Tuesday at 3pm in the conference room."


# ===== GROUP 1: INSTANTIATION =====

def test_analyzer_creates_successfully(analyzer):
    """SentimentAnalyzer instantiates without raising."""
    assert analyzer is not None


def test_analyzer_has_vader_instance(analyzer):
    """SentimentAnalyzer has an internal VADER _vader attribute."""
    assert hasattr(analyzer, "_vader")
    assert analyzer._vader is not None


def test_analyzer_has_threshold_constants(analyzer):
    """Threshold constants are set to VADER paper values."""
    assert analyzer.POSITIVE_THRESHOLD == 0.05
    assert analyzer.NEGATIVE_THRESHOLD == -0.05


# ===== GROUP 2: LABELING LOGIC =====

def test_get_label_at_positive_threshold(analyzer):
    """Compound exactly at 0.05 returns POSITIVE."""
    assert analyzer.get_label(0.05) == "POSITIVE"


def test_get_label_strongly_positive(analyzer):
    """High positive compound returns POSITIVE."""
    assert analyzer.get_label(0.9) == "POSITIVE"


def test_get_label_max_positive(analyzer):
    """Compound of 1.0 returns POSITIVE."""
    assert analyzer.get_label(1.0) == "POSITIVE"


def test_get_label_at_negative_threshold(analyzer):
    """Compound exactly at -0.05 returns NEGATIVE."""
    assert analyzer.get_label(-0.05) == "NEGATIVE"


def test_get_label_strongly_negative(analyzer):
    """Low negative compound returns NEGATIVE."""
    assert analyzer.get_label(-0.9) == "NEGATIVE"


def test_get_label_min_negative(analyzer):
    """Compound of -1.0 returns NEGATIVE."""
    assert analyzer.get_label(-1.0) == "NEGATIVE"


def test_get_label_zero_is_neutral(analyzer):
    """Compound of 0.0 returns NEUTRAL."""
    assert analyzer.get_label(0.0) == "NEUTRAL"


def test_get_label_just_below_positive_threshold(analyzer):
    """Compound of 0.04 is still NEUTRAL (below 0.05)."""
    assert analyzer.get_label(0.04) == "NEUTRAL"


def test_get_label_just_above_negative_threshold(analyzer):
    """Compound of -0.04 is still NEUTRAL (above -0.05)."""
    assert analyzer.get_label(-0.04) == "NEUTRAL"


# ===== GROUP 3: CONFIDENCE LEVELS =====

def test_get_confidence_high_positive(analyzer):
    """abs(compound) >= 0.5 returns High."""
    assert analyzer.get_confidence(0.5) == "High"


def test_get_confidence_high_negative(analyzer):
    """Negative compound with abs >= 0.5 returns High."""
    assert analyzer.get_confidence(-0.8) == "High"


def test_get_confidence_high_boundary(analyzer):
    """Exactly 0.5 returns High."""
    assert analyzer.get_confidence(0.5) == "High"


def test_get_confidence_medium_lower_bound(analyzer):
    """abs(compound) = 0.2 returns Medium."""
    assert analyzer.get_confidence(0.2) == "Medium"


def test_get_confidence_medium_upper_bound(analyzer):
    """abs(compound) = 0.49 returns Medium (just below High)."""
    assert analyzer.get_confidence(0.49) == "Medium"


def test_get_confidence_low_zero(analyzer):
    """abs(compound) = 0 returns Low."""
    assert analyzer.get_confidence(0.0) == "Low"


def test_get_confidence_low_near_boundary(analyzer):
    """abs(compound) = 0.19 returns Low (just below Medium)."""
    assert analyzer.get_confidence(0.19) == "Low"


# ===== GROUP 4: ANALYZE_TEXT =====

def test_analyze_text_returns_sentiment_result(analyzer, positive_text):
    """analyze_text returns a SentimentResult instance."""
    result = analyzer.analyze_text(positive_text)
    assert isinstance(result, SentimentResult)


def test_analyze_text_positive(analyzer, positive_text):
    """Strongly positive text receives POSITIVE label and compound > 0.05."""
    result = analyzer.analyze_text(positive_text)
    assert result.label == "POSITIVE"
    assert result.compound > 0.05


def test_analyze_text_negative(analyzer, negative_text):
    """Strongly negative text receives NEGATIVE label and compound < -0.05."""
    result = analyzer.analyze_text(negative_text)
    assert result.label == "NEGATIVE"
    assert result.compound < -0.05


def test_analyze_text_neutral(analyzer, neutral_text):
    """Factual scheduling text does not produce extreme compound."""
    result = analyzer.analyze_text(neutral_text)
    assert -0.5 < result.compound < 0.5


def test_analyze_text_empty_string_returns_neutral(analyzer):
    """Empty string returns compound=0.0 and NEUTRAL label."""
    result = analyzer.analyze_text("")
    assert result.compound == 0.0
    assert result.label == "NEUTRAL"


def test_analyze_text_none_returns_neutral(analyzer):
    """None input returns compound=0.0 and NEUTRAL label without raising."""
    result = analyzer.analyze_text(None)
    assert result.compound == 0.0
    assert result.label == "NEUTRAL"


def test_analyze_text_preserves_source(analyzer, neutral_text):
    """source parameter is stored on the returned result."""
    result = analyzer.analyze_text(neutral_text, source="reddit")
    assert result.source == "reddit"


def test_analyze_text_preserves_post_score(analyzer, neutral_text):
    """post_score metadata is stored on the returned result."""
    result = analyzer.analyze_text(neutral_text, post_score=1500)
    assert result.post_score == 1500


def test_analyze_text_preserves_created_utc(analyzer, neutral_text):
    """created_utc metadata is stored on the returned result."""
    result = analyzer.analyze_text(neutral_text, created_utc=1535861152.0)
    assert result.created_utc == 1535861152.0


def test_analyze_text_scores_sum_to_one(analyzer, positive_text):
    """VADER guarantees pos + neg + neu ≈ 1.0."""
    result = analyzer.analyze_text(positive_text)
    total = result.positive + result.negative + result.neutral
    assert abs(total - 1.0) < 0.01


def test_analyze_text_compound_in_valid_range(analyzer, negative_text):
    """Compound score is always between -1 and 1."""
    result = analyzer.analyze_text(negative_text)
    assert -1.0 <= result.compound <= 1.0


# ===== GROUP 5: ANALYZE_BATCH =====

def test_analyze_batch_returns_list(analyzer):
    """analyze_batch returns a list."""
    results = analyzer.analyze_batch(["I love this", "I hate this"])
    assert isinstance(results, list)


def test_analyze_batch_correct_length(analyzer):
    """Returned list length matches input length."""
    texts = ["I love this", "I hate this", "The sky is blue"]
    results = analyzer.analyze_batch(texts)
    assert len(results) == 3


def test_analyze_batch_empty_input(analyzer):
    """Empty input returns empty list without raising."""
    results = analyzer.analyze_batch([])
    assert results == []


def test_analyze_batch_preserves_order(analyzer):
    """First result corresponds to first input text."""
    texts = ["I love this so much!", "I hate this completely."]
    results = analyzer.analyze_batch(texts)
    assert results[0].label == "POSITIVE"
    assert results[1].label == "NEGATIVE"


def test_analyze_batch_passes_source(analyzer):
    """sources list is applied to each corresponding result."""
    texts = ["I love this", "I hate this"]
    sources = ["reddit", "review"]
    results = analyzer.analyze_batch(texts, sources=sources)
    assert results[0].source == "reddit"
    assert results[1].source == "review"


def test_analyze_batch_passes_metadata(analyzer):
    """metadata dicts are applied to each corresponding result."""
    texts = ["I love this"]
    metadata = [{"post_score": 999, "created_utc": 1234567890.0}]
    results = analyzer.analyze_batch(texts, metadata=metadata)
    assert results[0].post_score == 999
    assert results[0].created_utc == 1234567890.0


# ===== GROUP 6: AGGREGATE STATS =====

def test_aggregate_stats_returns_aggregate_stats(analyzer):
    """aggregate_stats returns an AggregateStats instance."""
    results = analyzer.analyze_batch(["I love this"])
    stats = analyzer.aggregate_stats(results)
    assert isinstance(stats, AggregateStats)


def test_aggregate_stats_total_correct(analyzer):
    """total_analyzed equals the number of input results."""
    texts = ["I love this", "I hate this", "Meeting at 3pm"]
    results = analyzer.analyze_batch(texts)
    stats = analyzer.aggregate_stats(results)
    assert stats.total_analyzed == 3


def test_aggregate_stats_counts_sum_to_total(analyzer):
    """positive_count + negative_count + neutral_count == total_analyzed."""
    texts = ["I love this!", "I hate this.", "The sky is blue."]
    results = analyzer.analyze_batch(texts)
    stats = analyzer.aggregate_stats(results)
    assert (stats.positive_count + stats.negative_count + stats.neutral_count) == stats.total_analyzed


def test_aggregate_stats_percentages_sum_to_100(analyzer):
    """Positive + negative + neutral percentages sum to ~100."""
    texts = ["I love this!", "I hate this.", "Meeting at 3pm"]
    results = analyzer.analyze_batch(texts)
    stats = analyzer.aggregate_stats(results)
    total_pct = stats.positive_pct + stats.negative_pct + stats.neutral_pct
    assert abs(total_pct - 100.0) < 0.1


def test_aggregate_stats_single_result(analyzer, positive_text):
    """aggregate_stats works correctly with a single result."""
    results = analyzer.analyze_batch([positive_text])
    stats = analyzer.aggregate_stats(results)
    assert stats.total_analyzed == 1
    assert stats.positive_count == 1


def test_aggregate_stats_empty_list(analyzer):
    """aggregate_stats handles empty list without raising."""
    stats = analyzer.aggregate_stats([])
    assert stats.total_analyzed == 0
    assert stats.avg_compound == 0.0


# ===== GROUP 7: EXPLANATION STRUCTURE =====

def test_get_explanation_returns_dict(analyzer, positive_text):
    """get_explanation returns a dict."""
    result = analyzer.analyze_text(positive_text)
    explanation = analyzer.get_explanation(result)
    assert isinstance(explanation, dict)


def test_get_explanation_has_all_required_keys(analyzer, positive_text):
    """Explanation dict contains all 6 required keys."""
    result = analyzer.analyze_text(positive_text)
    explanation = analyzer.get_explanation(result)
    required_keys = [
        "algorithm", "compound_meaning", "score_breakdown",
        "threshold_rule", "confidence_reason", "limitations",
    ]
    for key in required_keys:
        assert key in explanation, f"Missing key: {key}"


def test_get_explanation_threshold_rule_mentions_label(analyzer, positive_text):
    """threshold_rule string references the actual label."""
    result = analyzer.analyze_text(positive_text)
    explanation = analyzer.get_explanation(result)
    assert result.label in explanation["threshold_rule"]


def test_get_explanation_limitations_is_list(analyzer, neutral_text):
    """limitations value is a non-empty list."""
    result = analyzer.analyze_text(neutral_text)
    explanation = analyzer.get_explanation(result)
    assert isinstance(explanation["limitations"], list)
    assert len(explanation["limitations"]) >= 1


def test_get_explanation_score_breakdown_contains_compound(analyzer, positive_text):
    """score_breakdown string contains the word 'compound'."""
    result = analyzer.analyze_text(positive_text)
    explanation = analyzer.get_explanation(result)
    assert "compound" in explanation["score_breakdown"].lower()


# ===== GROUP 8: SENTIMENTRESULT METHODS =====

def test_is_positive_true_for_positive_label(analyzer, positive_text):
    """is_positive() returns True when label is POSITIVE."""
    result = analyzer.analyze_text(positive_text)
    assert result.is_positive() is True


def test_is_positive_false_for_negative_label(analyzer, negative_text):
    """is_positive() returns False when label is NEGATIVE."""
    result = analyzer.analyze_text(negative_text)
    assert result.is_positive() is False


def test_is_negative_true_for_negative_label(analyzer, negative_text):
    """is_negative() returns True when label is NEGATIVE."""
    result = analyzer.analyze_text(negative_text)
    assert result.is_negative() is True


def test_is_negative_false_for_positive_label(analyzer, positive_text):
    """is_negative() returns False when label is POSITIVE."""
    result = analyzer.analyze_text(positive_text)
    assert result.is_negative() is False


def test_get_compound_display_returns_string(analyzer, neutral_text):
    """get_compound_display() returns a string."""
    result = analyzer.analyze_text(neutral_text)
    display = result.get_compound_display()
    assert isinstance(display, str)


def test_get_compound_display_parseable_as_float(analyzer, neutral_text):
    """get_compound_display() output can be parsed back to float."""
    result = analyzer.analyze_text(neutral_text)
    display = result.get_compound_display()
    parsed = float(display)
    assert abs(parsed - result.compound) < 0.001


def test_str_contains_label(analyzer, negative_text):
    """__str__ output includes the label."""
    result = analyzer.analyze_text(negative_text)
    assert result.label in str(result)


def test_str_contains_confidence(analyzer, positive_text):
    """__str__ output includes the confidence level."""
    result = analyzer.analyze_text(positive_text)
    assert result.confidence in str(result)
