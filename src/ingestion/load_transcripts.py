import os
import json
import logging
import pandas as pd
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TRANSCRIPTS_DIR = os.path.join("data", "raw", "transcripts")

def load_and_save_transcripts(dataset_name: str = "jlh-ibm/earnings_call") -> dict:
    """
    Loads earnings call transcripts from Hugging Face dataset,
    validates schema columns, groups paragraph records into full transcripts,
    and saves each transcript to data/raw/transcripts/{ticker}_{date}.json.
    """
    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
    logger.info(f"Loading Hugging Face dataset '{dataset_name}'...")
    
    dataset = load_dataset(dataset_name, trust_remote_code=True)
    
    # Combine train and test splits if available to form full dataset
    dfs = []
    for split in dataset.keys():
        dfs.append(dataset[split].to_pandas())
    df = pd.concat(dfs, ignore_index=True)
    
    actual_columns = list(df.columns)
    print("\n" + "="*50)
    print(f"HUGGING FACE DATASET SCHEMA CONFIRMATION")
    print(f"Dataset Name   : {dataset_name}")
    print(f"Actual Columns : {actual_columns}")
    print("="*50 + "\n")
    
    # Required logical fields: ticker (company), date, text, para_no
    expected_cols = {"company", "date", "text", "para_no"}
    missing = expected_cols - set(actual_columns)
    if missing:
        err_msg = f"SCHEMA ERROR: Missing expected columns {missing}. Actual schema: {actual_columns}"
        logger.error(err_msg)
        raise ValueError(err_msg)
    
    # Standardize column mappings
    df["ticker"] = df["company"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["para_no"] = pd.to_numeric(df["para_no"], errors="coerce").fillna(0).astype(int)
    
    # Group by (ticker, date) and assemble full transcript
    grouped = df.groupby(["ticker", "date"])
    
    saved_files = []
    unique_tickers = sorted(df["ticker"].unique())
    all_dates = sorted(df["date"].unique())
    min_date, max_date = all_dates[0], all_dates[-1]
    
    for (ticker, date_str), group in grouped:
        # Sort paragraphs sequentially
        group_sorted = group.sort_values("para_no")
        paragraphs = group_sorted[["para_no", "text", "label"]].to_dict(orient="records")
        full_transcript = "\n\n".join(group_sorted["text"].fillna("").values)
        
        transcript_data = {
            "ticker": ticker,
            "date": date_str,
            "transcript": full_transcript,
            "paragraphs": paragraphs
        }
        
        file_path = os.path.join(TRANSCRIPTS_DIR, f"{ticker}_{date_str}.json")
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(transcript_data, f, indent=2)
        saved_files.append(file_path)
    
    summary = {
        "total_transcripts": len(saved_files),
        "unique_tickers": unique_tickers,
        "ticker_count": len(unique_tickers),
        "date_range": (min_date, max_date)
    }
    
    logger.info(f"Loaded and saved {summary['total_transcripts']} transcripts across {summary['ticker_count']} tickers.")
    logger.info(f"Unique tickers: {summary['unique_tickers']}")
    logger.info(f"Date range: {summary['date_range'][0]} to {summary['date_range'][1]}")
    
    return summary

if __name__ == "__main__":
    load_and_save_transcripts()
