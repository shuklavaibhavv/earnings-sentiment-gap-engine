import os
import glob
import json
import time
import logging
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TRANSCRIPTS_DIR = os.path.join("data", "raw", "transcripts")
PRICES_DIR = os.path.join("data", "raw", "prices")
FAILED_TICKERS_LOG = os.path.join("data", "raw", "failed_tickers.log")
MISSING_SUE_LOG = os.path.join("data", "raw", "missing_sue_data.log")

def get_transcript_metadata():
    """
    Reads transcript files from data/raw/transcripts to extract
    all unique tickers and the overall min/max transcript dates.
    """
    transcript_files = glob.glob(os.path.join(TRANSCRIPTS_DIR, "*.json"))
    if not transcript_files:
        raise FileNotFoundError("No transcript JSON files found in data/raw/transcripts/. Run load_transcripts.py first.")
    
    tickers = set()
    dates = []
    
    for filepath in transcript_files:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            tickers.add(data["ticker"])
            dates.append(data["date"])
            
    unique_tickers = sorted(list(tickers))
    min_date = min(dates)
    max_date = max(dates)
    
    return unique_tickers, min_date, max_date

def fetch_with_retry(fetch_func, max_retries: int = 3, initial_delay: float = 1.0):
    """
    Executes a fetch function with exponential backoff retry logic.
    """
    delay = initial_delay
    last_exception = None
    
    for attempt in range(1, max_retries + 1):
        try:
            result = fetch_func()
            if result is not None and (isinstance(result, pd.DataFrame) and not result.empty):
                return result, None
            elif result is not None and not isinstance(result, pd.DataFrame):
                return result, None
        except Exception as e:
            last_exception = e
            logger.warning(f"Attempt {attempt}/{max_retries} failed: {e}")
            
        if attempt < max_retries:
            time.sleep(delay)
            delay *= 2.0
            
    return None, last_exception

def fetch_prices_and_surprises(buffer_days: int = 10, max_retries: int = 3):
    """
    Fetches daily OHLCV market price history and earnings surprise history for all transcript tickers + SPY.
    Saves price history to data/raw/prices/{ticker}.csv and earnings surprise to data/raw/prices/{ticker}_earnings_surprise.csv.
    """
    os.makedirs(PRICES_DIR, exist_ok=True)
    
    unique_tickers, min_date_str, max_date_str = get_transcript_metadata()
    all_tickers = sorted(list(set(unique_tickers + ["SPY"])))
    
    # Calculate date range with +/- buffer_days
    start_dt = pd.to_datetime(min_date_str) - pd.Timedelta(days=buffer_days)
    end_dt = pd.to_datetime(max_date_str) + pd.Timedelta(days=buffer_days)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")
    
    logger.info(f"Target Tickers ({len(all_tickers)}): {all_tickers}")
    logger.info(f"Date Window (with +/- {buffer_days}d buffer): {start_str} to {end_str}")
    
    # Clear previous logs if they exist
    for log_path in [FAILED_TICKERS_LOG, MISSING_SUE_LOG]:
        if os.path.exists(log_path):
            os.remove(log_path)
            
    successful_prices = 0
    successful_sue = 0
    
    for ticker in all_tickers:
        logger.info(f"Fetching data for ticker: {ticker}")
        ticker_obj = yf.Ticker(ticker)
        
        # 1. Fetch OHLCV Market Prices
        def _get_price():
            df = ticker_obj.history(start=start_str, end=end_str, auto_adjust=False)
            if df.empty:
                # Fallback without explicit end date buffer if needed
                df = ticker_obj.history(start=start_str)
            return df
        
        price_df, price_err = fetch_with_retry(_get_price, max_retries=max_retries)
        
        if price_df is not None and not price_df.empty:
            price_csv_path = os.path.join(PRICES_DIR, f"{ticker}.csv")
            price_df.to_csv(price_csv_path)
            logger.info(f"Saved price data: {price_csv_path} ({len(price_df)} rows)")
            successful_prices += 1
        else:
            reason = str(price_err) if price_err else "Returned empty price dataframe"
            log_msg = f"TICKER: {ticker} | REASON: Failed price fetch after {max_retries} retries - {reason}\n"
            logger.error(log_msg.strip())
            with open(FAILED_TICKERS_LOG, "a", encoding="utf-8") as f:
                f.write(log_msg)
                
        # 2. Fetch Earnings Surprise Data (SUE Control Variable)
        if ticker == "SPY":
            continue  # Market benchmark index has no corporate earnings surprise
            
        def _get_earnings_surprise():
            try:
                # Use limit=50 to fetch recent earnings surprise dates without paginating indefinitely
                ed = ticker_obj.get_earnings_dates(limit=50)
                if ed is not None and not ed.empty:
                    return ed
            except Exception as e:
                logger.debug(f"get_earnings_dates failed for {ticker}: {e}")
            # Fallback to property access if method returns empty/fails
            return ticker_obj.earnings_dates
            
        sue_df, sue_err = fetch_with_retry(_get_earnings_surprise, max_retries=max_retries)
        
        if sue_df is not None and isinstance(sue_df, pd.DataFrame) and not sue_df.empty:
            sue_csv_path = os.path.join(PRICES_DIR, f"{ticker}_earnings_surprise.csv")
            sue_df.to_csv(sue_csv_path)
            logger.info(f"Saved earnings surprise data: {sue_csv_path} ({len(sue_df)} rows)")
            successful_sue += 1
        else:
            reason = str(sue_err) if sue_err else "Earnings dates data unavailable or empty"
            log_msg = f"TICKER: {ticker} | REASON: {reason}\n"
            logger.warning(f"Missing SUE data for {ticker}: {reason}")
            with open(MISSING_SUE_LOG, "a", encoding="utf-8") as f:
                f.write(log_msg)
                
    summary = {
        "total_tickers": len(all_tickers),
        "successful_prices": successful_prices,
        "successful_sue": successful_sue,
        "failed_tickers_count": len(all_tickers) - successful_prices,
        "missing_sue_count": len(unique_tickers) - successful_sue
    }
    
    logger.info("=" * 50)
    logger.info(f"PRICE INGESTION SUMMARY: {summary['successful_prices']}/{summary['total_tickers']} price series downloaded.")
    logger.info(f"SUE DATA SUMMARY   : {summary['successful_sue']}/{len(unique_tickers)} earnings surprise tables downloaded.")
    logger.info("=" * 50)
    
    return summary

if __name__ == "__main__":
    fetch_prices_and_surprises()
