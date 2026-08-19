import os
import json
import pytest
import pandas as pd
from src.utils.validators import (
    validate_no_duplicate_transcripts,
    validate_no_price_gaps,
    validate_transcript_date_coverage
)

@pytest.fixture
def setup_mock_data(tmp_path, monkeypatch):
    """
    Sets up temporary directories and mock files for validation testing.
    """
    transcripts_dir = tmp_path / "data" / "raw" / "transcripts"
    prices_dir = tmp_path / "data" / "raw" / "prices"
    transcripts_dir.mkdir(parents=True)
    prices_dir.mkdir(parents=True)

    monkeypatch.setattr("src.utils.validators.TRANSCRIPTS_DIR", str(transcripts_dir))
    monkeypatch.setattr("src.utils.validators.PRICES_DIR", str(prices_dir))

    # Mock Transcript 1
    t1 = {"ticker": "AAPL", "date": "2020-01-15", "transcript": "Sample text", "paragraphs": []}
    with open(transcripts_dir / "AAPL_2020-01-15.json", "w") as f:
        json.dump(t1, f)

    # Mock Transcript 2
    t2 = {"ticker": "MSFT", "date": "2020-01-20", "transcript": "Sample text", "paragraphs": []}
    with open(transcripts_dir / "MSFT_2020-01-20.json", "w") as f:
        json.dump(t2, f)

    # Mock Price CSV for AAPL (no gaps > 5 days)
    dates_aapl = pd.date_range("2020-01-05", "2020-01-25", freq="B")
    df_aapl = pd.DataFrame({"Date": dates_aapl, "Open": 100, "High": 105, "Low": 95, "Close": 102, "Volume": 1000})
    df_aapl.to_csv(prices_dir / "AAPL.csv", index=False)

    # Mock Price CSV for MSFT
    dates_msft = pd.date_range("2020-01-10", "2020-01-25", freq="B")
    df_msft = pd.DataFrame({"Date": dates_msft, "Open": 200, "High": 205, "Low": 195, "Close": 202, "Volume": 2000})
    df_msft.to_csv(prices_dir / "MSFT.csv", index=False)

    return transcripts_dir, prices_dir

def test_validate_no_duplicate_transcripts_pass(setup_mock_data):
    passed, msg, details = validate_no_duplicate_transcripts()
    assert passed is True
    assert details["total_unique"] == 2

def test_validate_no_duplicate_transcripts_fail(setup_mock_data):
    transcripts_dir, _ = setup_mock_data
    # Add a duplicate transcript
    t_dup = {"ticker": "AAPL", "date": "2020-01-15", "transcript": "Duplicate", "paragraphs": []}
    with open(transcripts_dir / "AAPL_2020-01-15_dup.json", "w") as f:
        json.dump(t_dup, f)

    passed, msg, details = validate_no_duplicate_transcripts()
    assert passed is False
    assert len(details["duplicates"]) == 1

def test_validate_no_price_gaps_pass(setup_mock_data):
    passed, msg, details = validate_no_price_gaps(max_gap_days=5)
    assert passed is True

def test_validate_no_price_gaps_fail(setup_mock_data):
    _, prices_dir = setup_mock_data
    # Introduce a 10-day gap in price data for AAPL
    df_gap = pd.DataFrame({
        "Date": ["2020-01-01", "2020-01-15"],
        "Open": [100, 105], "High": [105, 110], "Low": [95, 100], "Close": [102, 108], "Volume": [1000, 1500]
    })
    df_gap.to_csv(prices_dir / "GAP_TICKER.csv", index=False)

    passed, msg, details = validate_no_price_gaps(max_gap_days=5)
    assert passed is False
    assert len(details["gaps"]) >= 1

def test_validate_transcript_date_coverage_pass(setup_mock_data):
    passed, msg, details = validate_transcript_date_coverage()
    assert passed is True
    assert details["covered_count"] == 2
