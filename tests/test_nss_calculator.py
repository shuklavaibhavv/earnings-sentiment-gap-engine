import pytest
import pandas as pd
from src.sentiment.nss_calculator import calculate_nss, compute_transcript_nss_and_gap

def test_nss_formula_calculation():
    """
    (a) Test NSS formula produces correct value for known pos/neg/neutral counts.
    NSS = (N_pos - N_neg) / (N_pos + N_neg + N_neutral)
    """
    # 5 positive, 2 negative, 3 neutral -> Total = 10. NSS = (5 - 2) / 10 = 0.3
    assert calculate_nss(pos_count=5, neg_count=2, neutral_count=3) == 0.3

    # 0 positive, 4 negative, 1 neutral -> Total = 5. NSS = (0 - 4) / 5 = -0.8
    assert calculate_nss(pos_count=0, neg_count=4, neutral_count=1) == -0.8

    # All neutral -> NSS = 0.0
    assert calculate_nss(pos_count=0, neg_count=0, neutral_count=10) == 0.0

    # Empty -> NSS = 0.0
    assert calculate_nss(pos_count=0, neg_count=0, neutral_count=0) == 0.0

def test_sentiment_gap_computation():
    """
    (b) Test Sentiment Gap is correctly computed as QA_NSS - Presentation_NSS.
    """
    # Synthetic sentences DataFrame
    data = [
        # Presentation: 4 positive, 1 negative (NSS = 3/5 = 0.6)
        {"ticker": "AAPL", "date": "2020-01-15", "section": "presentation", "predicted_label": "positive"},
        {"ticker": "AAPL", "date": "2020-01-15", "section": "presentation", "predicted_label": "positive"},
        {"ticker": "AAPL", "date": "2020-01-15", "section": "presentation", "predicted_label": "positive"},
        {"ticker": "AAPL", "date": "2020-01-15", "section": "presentation", "predicted_label": "positive"},
        {"ticker": "AAPL", "date": "2020-01-15", "section": "presentation", "predicted_label": "negative"},

        # QA: 1 positive, 4 negative (NSS = -3/5 = -0.6)
        {"ticker": "AAPL", "date": "2020-01-15", "section": "qa", "predicted_label": "positive"},
        {"ticker": "AAPL", "date": "2020-01-15", "section": "qa", "predicted_label": "negative"},
        {"ticker": "AAPL", "date": "2020-01-15", "section": "qa", "predicted_label": "negative"},
        {"ticker": "AAPL", "date": "2020-01-15", "section": "qa", "predicted_label": "negative"},
        {"ticker": "AAPL", "date": "2020-01-15", "section": "qa", "predicted_label": "negative"},
    ]
    df_sents = pd.DataFrame(data)
    df_nss, warnings = compute_transcript_nss_and_gap(df_sents)

    assert len(df_nss) == 1
    row = df_nss.iloc[0]
    assert row["Presentation_NSS"] == 0.6
    assert row["QA_NSS"] == -0.6
    # Sentiment_Gap = QA_NSS - Presentation_NSS = -0.6 - 0.6 = -1.2
    assert row["Sentiment_Gap"] == -1.2

def test_low_sentence_count_warning_flag():
    """
    (c) Test low sentence count (< 5) triggers the warning flag.
    """
    data = [
        # Presentation has only 2 sentences (< 5)
        {"ticker": "MSFT", "date": "2020-01-15", "section": "presentation", "predicted_label": "positive"},
        {"ticker": "MSFT", "date": "2020-01-15", "section": "presentation", "predicted_label": "positive"},

        # QA has 6 sentences (>= 5)
        {"ticker": "MSFT", "date": "2020-01-15", "section": "qa", "predicted_label": "positive"},
        {"ticker": "MSFT", "date": "2020-01-15", "section": "qa", "predicted_label": "positive"},
        {"ticker": "MSFT", "date": "2020-01-15", "section": "qa", "predicted_label": "neutral"},
        {"ticker": "MSFT", "date": "2020-01-15", "section": "qa", "predicted_label": "neutral"},
        {"ticker": "MSFT", "date": "2020-01-15", "section": "qa", "predicted_label": "negative"},
        {"ticker": "MSFT", "date": "2020-01-15", "section": "qa", "predicted_label": "negative"},
    ]
    df_sents = pd.DataFrame(data)
    df_nss, warnings = compute_transcript_nss_and_gap(df_sents)

    assert len(df_nss) == 1
    row = df_nss.iloc[0]
    assert bool(row["low_sentence_count_flag"]) is True
    assert len(warnings) == 1
    assert "Presentation sentence count (2) < 5" in warnings[0]
