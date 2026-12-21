"""Unit tests for the sentiment_analysis module."""

import pytest

from zerkalo.sentiment_analysis import (
    SentimentAnalysisResult,
    calculate_message_sentiment,
    perform_sentiment_analysis,
)


def test_calculate_message_sentiment_positive():
    assert calculate_message_sentiment("This is a great message") == pytest.approx(1.0)
    assert calculate_message_sentiment("Excellent support") == pytest.approx(1.0)
    assert calculate_message_sentiment("Positive favorable") == pytest.approx(1.0)


def test_calculate_message_sentiment_negative():
    assert calculate_message_sentiment("This is a bad message") == pytest.approx(-1.0)
    assert calculate_message_sentiment("Terrible opposition") == pytest.approx(-1.0)
    assert calculate_message_sentiment("Negative unfavorable") == pytest.approx(-1.0)


def test_calculate_message_sentiment_neutral():
    assert calculate_message_sentiment("This is a neutral message") == pytest.approx(0.0)
    assert calculate_message_sentiment("") == pytest.approx(0.0)
    assert calculate_message_sentiment("   ") == pytest.approx(0.0)


def test_calculate_message_sentiment_mixed():
    assert calculate_message_sentiment("Mixed good bad") == pytest.approx(0.0)
    assert calculate_message_sentiment("good good bad") == pytest.approx(1.0 / 3.0)


def test_calculate_message_sentiment_punctuation_and_case():
    assert calculate_message_sentiment("GREAT, really!") == pytest.approx(1.0)
    assert calculate_message_sentiment("bad... terrible?") == pytest.approx(-1.0)


def test_perform_sentiment_analysis():
    messages = [
        "This is a great message",
        "This is a bad message",
        "This is a neutral message",
        "Excellent support",
        "Terrible opposition",
        "Positive favorable",
        "Negative unfavorable",
        "Mixed good bad",
    ]

    result = perform_sentiment_analysis(messages)

    expected = {
        0: 1.0,
        1: -1.0,
        2: 0.0,
        3: 1.0,
        4: -1.0,
        5: 1.0,
        6: -1.0,
        7: 0.0,
    }
    assert result.message_sentiments == expected
    assert result.average_sentiment == pytest.approx(sum(expected.values()) / len(expected))


def test_perform_sentiment_analysis_empty():
    result = perform_sentiment_analysis([])
    assert result.message_sentiments == {}
    assert result.average_sentiment == pytest.approx(0.0)


def test_result_validation_rejects_out_of_range():
    with pytest.raises(ValueError):
        SentimentAnalysisResult(
            message_sentiments={0: 2.0},
            average_sentiment=0.0,
        )
    with pytest.raises(ValueError):
        SentimentAnalysisResult(
            message_sentiments={0: 0.0},
            average_sentiment=-1.5,
        )


def test_result_validation_accepts_in_range():
    result = SentimentAnalysisResult(
        message_sentiments={0: 0.5, 1: -0.5},
        average_sentiment=0.0,
    )
    assert result.message_sentiments == {0: 0.5, 1: -0.5}
    assert result.average_sentiment == pytest.approx(0.0)
