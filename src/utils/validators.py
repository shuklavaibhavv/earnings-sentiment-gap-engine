import os
import glob
import json
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TRANSCRIPTS_DIR = os.path.join("data", "raw", "transcripts")
PRICES_DIR = os.path.join("data", "raw", "prices")

def validate_no_duplicate_transcripts() -> tuple[bool, str, dict]:
    """
    Rule 1: Verify no duplicate (ticker, date) transcript pairs exist in data/raw/transcripts/.
    """
    transcript_files = glob.glob(os.path.join(TRANSCRIPTS_DIR, "*.json"))
    if not transcript_files:
        return False, "FAIL: No transcript files found in data/raw/transcripts/", {"duplicates": []}

    seen_pairs = set()
    duplicates = []

    for filepath in transcript_files:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            pair = (data["ticker"], data["date"])
            if pair in seen_pairs:
                duplicates.append(pair)
            else:
                seen_pairs.add(pair)

    if duplicates:
        msg = f"FAIL: Found {len(duplicates)} duplicate (ticker, date) transcript pair(s)."
        return False, msg, {"duplicates": duplicates, "total_unique": len(seen_pairs)}
    
    msg = f"PASS: All {len(seen_pairs)} transcripts are unique (0 duplicates)."
    return True, msg, {"total_unique": len(seen_pairs)}

def validate_no_price_gaps(max_gap_days: int = 5) -> tuple[bool, str, dict]:
    """
    Rule 2: Verify no price CSV has gaps of more than max_gap_days consecutive trading/calendar days
    within the fetched date range.
    """
    price_files = glob.glob(os.path.join(PRICES_DIR, "*.csv"))
    # Exclude earnings surprise files
    price_files = [f for f in price_files if not f.endswith("_earnings_surprise.csv")]

    if not price_files:
        return False, "FAIL: No price CSV files found in data/raw/prices/", {"gaps": []}

    gap_violations = []
    checked_tickers = []

    for filepath in price_files:
        ticker = os.path.basename(filepath).replace(".csv", "")
        checked_tickers.append(ticker)

        df = pd.read_csv(filepath)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], utc=True).dt.date
        elif df.columns[0] == "Date" or "Date" in str(df.columns[0]):
            df["Date"] = pd.to_datetime(df.iloc[:, 0], utc=True).dt.date
        else:
            df["Date"] = pd.to_datetime(df.index, utc=True).dt.date

        dates = df["Date"].sort_values().drop_duplicates().values
        if len(dates) < 2:
            continue

        for i in range(1, len(dates)):
            diff_days = (dates[i] - dates[i-1]).days
            if diff_days > max_gap_days:
                gap_violations.append({
                    "ticker": ticker,
                    "start_date": str(dates[i-1]),
                    "end_date": str(dates[i]),
                    "gap_days": diff_days
                })

    if gap_violations:
        msg = f"FAIL: Found {len(gap_violations)} price gap(s) exceeding {max_gap_days} consecutive days."
        return False, msg, {"gaps": gap_violations, "tickers_checked": len(checked_tickers)}

    msg = f"PASS: All {len(checked_tickers)} price series have no gaps > {max_gap_days} consecutive days."
    return True, msg, {"tickers_checked": len(checked_tickers)}

def validate_transcript_date_coverage() -> tuple[bool, str, dict]:
    """
    Rule 3: Verify every transcript's event date falls within its ticker's fetched price data range.
    """
    transcript_files = glob.glob(os.path.join(TRANSCRIPTS_DIR, "*.json"))
    if not transcript_files:
        return False, "FAIL: No transcript files found in data/raw/transcripts/", {"uncovered": []}

    uncovered = []
    covered_count = 0

    for filepath in transcript_files:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            ticker = data["ticker"]
            t_date = pd.to_datetime(data["date"]).date()

        price_path = os.path.join(PRICES_DIR, f"{ticker}.csv")
        if not os.path.exists(price_path):
            uncovered.append({"ticker": ticker, "date": str(t_date), "reason": "Price CSV missing"})
            continue

        price_df = pd.read_csv(price_path)
        if "Date" in price_df.columns:
            price_dates = pd.to_datetime(price_df["Date"], utc=True).dt.date
        else:
            price_dates = pd.to_datetime(price_df.iloc[:, 0], utc=True).dt.date

        min_price_date = price_dates.min()
        max_price_date = price_dates.max()

        if min_price_date <= t_date <= max_price_date:
            covered_count += 1
        else:
            uncovered.append({
                "ticker": ticker,
                "transcript_date": str(t_date),
                "price_range": (str(min_price_date), str(max_price_date))
            })

    if uncovered:
        msg = f"FAIL: {len(uncovered)} transcript(s) date fell outside fetched price data range."
        return False, msg, {"uncovered": uncovered, "covered_count": covered_count}

    msg = f"PASS: All {covered_count} transcript event dates fall within fetched price data ranges."
    return True, msg, {"covered_count": covered_count}

def run_all_validators() -> dict:
    """
    Runs all 3 validation checks and returns a summary dict.
    """
    r1_pass, r1_msg, r1_details = validate_no_duplicate_transcripts()
    r2_pass, r2_msg, r2_details = validate_no_price_gaps(max_gap_days=5)
    r3_pass, r3_msg, r3_details = validate_transcript_date_coverage()

    results = {
        "Rule 1 - No Duplicate Transcripts": (r1_pass, r1_msg, r1_details),
        "Rule 2 - No Price Gaps (>5 Days)": (r2_pass, r2_msg, r2_details),
        "Rule 3 - Transcript Date Coverage": (r3_pass, r3_msg, r3_details)
    }

    all_passed = r1_pass and r2_pass and r3_pass
    return {
        "all_passed": all_passed,
        "results": results
    }

if __name__ == "__main__":
    summary = run_all_validators()
    for rule, (passed, msg, _) in summary["results"].items():
        print(f"[{'PASS' if passed else 'FAIL'}] {rule}: {msg}")
