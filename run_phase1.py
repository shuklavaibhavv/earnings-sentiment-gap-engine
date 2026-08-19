import os
import sys
import logging
from src.ingestion.load_transcripts import load_and_save_transcripts
from src.ingestion.fetch_prices import fetch_prices_and_surprises
from src.utils.validators import run_all_validators

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    print("\n" + "="*80)
    print("EARNINGS SENTIMENT GAP ENGINE — PHASE 1 INGESTION & VERIFICATION")
    print("="*80 + "\n")
    
    # Step 1: Load Transcripts from Hugging Face
    logger.info("STEP 1: Loading & Structuring Hugging Face Transcripts...")
    transcript_summary = load_and_save_transcripts()
    
    # Step 2: Fetch Market Prices & Earnings Surprises via yfinance
    logger.info("STEP 2: Fetching Market Prices & Earnings Surprises via yfinance...")
    price_summary = fetch_prices_and_surprises(buffer_days=10, max_retries=3)
    
    # Step 3: Run Validation Suite
    logger.info("STEP 3: Running Ingestion Validation Suite...")
    validation_summary = run_all_validators()
    
    # Step 4: Display Final PASS/FAIL Summary Table
    print("\n" + "="*85)
    print(f"{'RULE / CHECK DESCRIPTION':<50} | {'METRICS / DETAILS':<20} | {'STATUS':<8}")
    print("="*85)
    
    results = validation_summary["results"]
    
    for rule_name, (passed, msg, details) in results.items():
        status_str = "PASS" if passed else "FAIL"
        metric_str = ""
        if "total_unique" in details:
            metric_str = f"{details['total_unique']} unique pairs"
        elif "tickers_checked" in details:
            metric_str = f"{details['tickers_checked']} series checked"
        elif "covered_count" in details:
            metric_str = f"{details['covered_count']} covered"
            
        print(f"{rule_name:<50} | {metric_str:<20} | {status_str:<8}")
        
    print("="*85)
    
    overall_status = "PASSED" if validation_summary["all_passed"] else "FAILED"
    print(f"\nOVERALL PHASE 1 INGESTION & VERIFICATION STATUS: [{overall_status}]")
    print("="*85 + "\n")

    if not validation_summary["all_passed"]:
        logger.error("Phase 1 verification failed. Inspect log files and fix errors before proceeding.")
        sys.exit(1)

if __name__ == "__main__":
    main()
