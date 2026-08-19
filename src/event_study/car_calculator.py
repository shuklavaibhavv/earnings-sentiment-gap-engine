import os
import logging
import pandas as pd
import numpy as np
from src.config import (
    RAW_PRICES_DIR,
    PROCESSED_DIR,
    MASTER_DATASET_PARQUET,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CAR_WARNINGS_LOG = os.path.join(PROCESSED_DIR, "car_warnings.log")

def calculate_car_for_all_transcripts() -> pd.DataFrame:
    """
    Computes trading-day aligned [-1, +2] window CAR for every transcript in master_dataset.parquet,
    along with the weighted Overall_NSS metric.
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    # Clean/Reset the warnings log
    with open(CAR_WARNINGS_LOG, "w", encoding="utf-8") as f:
        f.write("CAR Calculation Warnings Log\n" + "="*80 + "\n")

    if not os.path.exists(MASTER_DATASET_PARQUET):
        raise FileNotFoundError(f"Master dataset missing: {MASTER_DATASET_PARQUET}. Run Phase 3 first.")

    df_master = pd.read_parquet(MASTER_DATASET_PARQUET)
    logger.info(f"Loaded master dataset with {len(df_master)} rows.")

    # Load SPY prices
    spy_path = os.path.join(RAW_PRICES_DIR, "SPY.csv")
    if not os.path.exists(spy_path):
        raise FileNotFoundError(f"SPY prices CSV missing: {spy_path}")
    
    spy_df = pd.read_csv(spy_path)
    spy_df["Date_parsed"] = pd.to_datetime(spy_df["Date"], utc=True).dt.date
    spy_df = spy_df.sort_values("Date_parsed").reset_index(drop=True)
    spy_df["Return"] = spy_df["Close"].pct_change()

    # Pre-load ticker price datasets to avoid re-reading them constantly
    ticker_data = {}
    tickers = df_master["ticker"].unique()
    for t in tickers:
        t_path = os.path.join(RAW_PRICES_DIR, f"{t}.csv")
        if not os.path.exists(t_path):
            logger.warning(f"Price CSV for ticker {t} is missing at {t_path}.")
            continue
        try:
            t_df = pd.read_csv(t_path)
            t_df["Date_parsed"] = pd.to_datetime(t_df["Date"], utc=True).dt.date
            t_df = t_df.sort_values("Date_parsed").reset_index(drop=True)
            t_df["Return"] = t_df["Close"].pct_change()
            ticker_data[t] = t_df
        except Exception as e:
            logger.error(f"Error loading price CSV for {t}: {e}")

    car_results = []
    
    with open(CAR_WARNINGS_LOG, "a", encoding="utf-8") as log_file:
        for row in df_master.itertuples():
            t = row.ticker
            d_str = row.date
            t_date = pd.to_datetime(d_str).date()
            
            # naive overall NSS baseline calculation
            total_sent = row.Presentation_sentence_count + row.QA_sentence_count
            if total_sent > 0:
                overall_nss = (row.Presentation_sentence_count * row.Presentation_NSS +
                               row.QA_sentence_count * row.QA_NSS) / total_sent
            else:
                overall_nss = 0.0

            if t not in ticker_data:
                log_file.write(f"TICKER: {t} | DATE: {d_str} | ERROR: Missing ticker price file\n")
                car_results.append({
                    "ticker": t,
                    "date": d_str,
                    "CAR": None,
                    "Overall_NSS": overall_nss
                })
                continue
            
            t_df = ticker_data[t]
            
            # Find closest date
            date_diffs = t_df["Date_parsed"].apply(lambda d: abs((d - t_date).days))
            if date_diffs.empty:
                log_file.write(f"TICKER: {t} | DATE: {d_str} | ERROR: Empty price dates series\n")
                car_results.append({
                    "ticker": t,
                    "date": d_str,
                    "CAR": None,
                    "Overall_NSS": overall_nss
                })
                continue
                
            event_idx = date_diffs.idxmin()
            event_date = t_df.loc[event_idx, "Date_parsed"]
            cal_diff = abs((event_date - t_date).days)
            
            if cal_diff > 2:
                log_file.write(f"TICKER: {t} | DATE: {d_str} | WARNING: Nearest price date match {event_date} is {cal_diff} calendar days away\n")
            
            # event window check: idx - 1, idx, idx + 1, idx + 2
            window_indices = [event_idx - 1, event_idx, event_idx + 1, event_idx + 2]
            
            # Out of bounds check
            if window_indices[0] < 0 or window_indices[-1] >= len(t_df):
                log_file.write(f"TICKER: {t} | DATE: {d_str} | ERROR: Event window indices out of price data bounds\n")
                car_results.append({
                    "ticker": t,
                    "date": d_str,
                    "CAR": None,
                    "Overall_NSS": overall_nss
                })
                continue
                
            # Compute abnormal returns in trading day window
            ar_window = []
            has_error = False
            
            for idx in window_indices:
                day_date = t_df.loc[idx, "Date_parsed"]
                r_ticker = t_df.loc[idx, "Return"]
                
                spy_row = spy_df[spy_df["Date_parsed"] == day_date]
                if spy_row.empty:
                    log_file.write(f"TICKER: {t} | DATE: {d_str} | ERROR: Date {day_date} missing in SPY dataset\n")
                    has_error = True
                    break
                    
                r_spy = spy_row.iloc[0]["Return"]
                
                if pd.isna(r_ticker) or pd.isna(r_spy):
                    log_file.write(f"TICKER: {t} | DATE: {d_str} | ERROR: NaNs present in returns on {day_date} (Ticker Return: {r_ticker}, SPY Return: {r_spy})\n")
                    has_error = True
                    break
                    
                ar = r_ticker - r_spy
                ar_window.append(ar)
                
            if has_error:
                car_results.append({
                    "ticker": t,
                    "date": d_str,
                    "CAR": None,
                    "Overall_NSS": overall_nss
                })
            else:
                car_val = sum(ar_window)
                car_results.append({
                    "ticker": t,
                    "date": d_str,
                    "CAR": round(car_val, 6),
                    "Overall_NSS": round(overall_nss, 6)
                })

    df_car = pd.DataFrame(car_results)
    return df_car

if __name__ == "__main__":
    df_car = calculate_car_for_all_transcripts()
    print(df_car.head())
