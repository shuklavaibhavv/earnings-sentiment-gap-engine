import os
import pytest
import pandas as pd
import numpy as np
import src.event_study.car_calculator as car_calc
from src.event_study.car_calculator import calculate_car_for_all_transcripts

def test_car_formula_correctness(tmp_path, monkeypatch):
    """
    (a) Test that the CAR formula produces the correct sum for a known 4-day window of synthetic returns.
    """
    # Create temporary directories
    prices_dir = tmp_path / "prices"
    prices_dir.mkdir()
    
    # Patch RAW_PRICES_DIR and MASTER_DATASET_PARQUET
    monkeypatch.setattr(car_calc, "RAW_PRICES_DIR", str(prices_dir))
    
    master_path = tmp_path / "master_dataset.parquet"
    monkeypatch.setattr(car_calc, "MASTER_DATASET_PARQUET", str(master_path))

    warnings_path = tmp_path / "car_warnings.log"
    monkeypatch.setattr(car_calc, "CAR_WARNINGS_LOG", str(warnings_path))

    # 1. Create synthetic master dataset (1 transcript: AAPL on 2020-01-15)
    df_master = pd.DataFrame([{
        "ticker": "AAPL",
        "date": "2020-01-15",
        "Presentation_NSS": 0.2,
        "QA_NSS": 0.1,
        "Presentation_sentence_count": 100,
        "QA_sentence_count": 100
    }])
    df_master.to_parquet(master_path)

    # 2. Create synthetic price CSVs (trading days: Jan 13, 14, 15, 16, 17)
    # Event day is Jan 15 (index position 2 in prices)
    # Event window indices: index 1 (Jan 14), index 2 (Jan 15), index 3 (Jan 16), index 4 (Jan 17)
    # returns = Close_t / Close_{t-1} - 1
    # Ticker prices:
    # Jan 13: Close=100
    # Jan 14: Close=101 (R = 0.01)
    # Jan 15: Close=102.01 (R = 0.01)
    # Jan 16: Close=100.9899 (R = -0.01)
    # Jan 17: Close=102.0 (R = 0.01)
    ticker_df = pd.DataFrame({
        "Date": ["2020-01-13 00:00:00-05:00", "2020-01-14 00:00:00-05:00", "2020-01-15 00:00:00-05:00", "2020-01-16 00:00:00-05:00", "2020-01-17 00:00:00-05:00"],
        "Close": [100.0, 101.0, 102.01, 100.9899, 102.0]
    })
    ticker_df.to_csv(prices_dir / "AAPL.csv", index=False)

    # SPY prices:
    # Jan 13: Close=300
    # Jan 14: Close=301.5 (R = 0.005)
    # Jan 15: Close=300.0 (R = -0.005)
    # Jan 16: Close=300.0 (R = 0.0)
    # Jan 17: Close=301.5 (R = 0.005)
    spy_df = pd.DataFrame({
        "Date": ["2020-01-13 00:00:00-05:00", "2020-01-14 00:00:00-05:00", "2020-01-15 00:00:00-05:00", "2020-01-16 00:00:00-05:00", "2020-01-17 00:00:00-05:00"],
        "Close": [300.0, 301.5, 300.0, 300.0, 301.5]
    })
    spy_df.to_csv(prices_dir / "SPY.csv", index=False)

    # 3. Expected returns calculation:
    # Index 1 (Jan 14): R_ticker = 0.01, R_spy = 0.005  => AR = 0.005
    # Index 2 (Jan 15): R_ticker = 0.01, R_spy = -0.005 => AR = 0.015
    # Index 3 (Jan 16): R_ticker = -0.01, R_spy = 0.0   => AR = -0.01
    # Index 4 (Jan 17): R_ticker = 0.01, R_spy = 0.005  => AR = 0.005
    # Expected CAR = 0.005 + 0.015 - 0.01 + 0.005 = 0.015
    
    df_car = calculate_car_for_all_transcripts()
    assert len(df_car) == 1
    assert np.isclose(df_car.iloc[0]["CAR"], 0.014977, atol=1e-5)
    
    # naive Overall_NSS = (100 * 0.2 + 100 * 0.1) / 200 = 0.15
    assert np.isclose(df_car.iloc[0]["Overall_NSS"], 0.15, atol=1e-5)

def test_missing_price_day_exclusion(tmp_path, monkeypatch):
    """
    (b) Test that a missing price day in the window is correctly logged and the row excluded.
    """
    prices_dir = tmp_path / "prices"
    prices_dir.mkdir()
    
    monkeypatch.setattr(car_calc, "RAW_PRICES_DIR", str(prices_dir))
    
    master_path = tmp_path / "master_dataset.parquet"
    monkeypatch.setattr(car_calc, "MASTER_DATASET_PARQUET", str(master_path))

    warnings_path = tmp_path / "car_warnings.log"
    monkeypatch.setattr(car_calc, "CAR_WARNINGS_LOG", str(warnings_path))

    # Transcript date Jan 15
    df_master = pd.DataFrame([{
        "ticker": "AAPL",
        "date": "2020-01-15",
        "Presentation_NSS": 0.2,
        "QA_NSS": 0.1,
        "Presentation_sentence_count": 100,
        "QA_sentence_count": 100
    }])
    df_master.to_parquet(master_path)

    # AAPL is missing Jan 17 (index 4 is missing)
    ticker_df = pd.DataFrame({
        "Date": ["2020-01-13 00:00:00-05:00", "2020-01-14 00:00:00-05:00", "2020-01-15 00:00:00-05:00", "2020-01-16 00:00:00-05:00"],
        "Close": [100.0, 101.0, 102.01, 100.9899]
    })
    ticker_df.to_csv(prices_dir / "AAPL.csv", index=False)

    spy_df = pd.DataFrame({
        "Date": ["2020-01-13 00:00:00-05:00", "2020-01-14 00:00:00-05:00", "2020-01-15 00:00:00-05:00", "2020-01-16 00:00:00-05:00", "2020-01-17 00:00:00-05:00"],
        "Close": [300.0, 301.5, 300.0, 300.0, 301.5]
    })
    spy_df.to_csv(prices_dir / "SPY.csv", index=False)

    df_car = calculate_car_for_all_transcripts()
    assert len(df_car) == 1
    assert pd.isna(df_car.iloc[0]["CAR"])  # CAR should be None/NaN

    # Check warnings log contains the bounds error or index issue
    with open(warnings_path, "r") as f:
        log_content = f.read()
    assert "indices out of price data bounds" in log_content
