import os
import glob
import logging
import pandas as pd
from src.config import (
    NSS_SCORES_PARQUET,
    RAW_PRICES_DIR,
    FINAL_DIR,
    MASTER_DATASET_PARQUET,
    MISSING_SUE_LOG,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def calculate_sue_from_surprise_row(eps_estimate, reported_eps) -> float:
    """
    Computes Standardized Unexpected Earnings (SUE):
    SUE = (EPS_actual - EPS_consensus) / abs(EPS_consensus)
    """
    if pd.isna(eps_estimate) or pd.isna(reported_eps):
        return None
    try:
        est = float(eps_estimate)
        rep = float(reported_eps)
        if est == 0:
            # Avoid division by zero: if consensus is 0, use difference directly
            return round(rep - est, 4)
        sue = (rep - est) / abs(est)
        return round(sue, 4)
    except Exception:
        return None

def match_sue_for_transcript(ticker: str, transcript_date_str: str, window_days: int = 3) -> tuple[float, float, float, str]:
    """
    Finds the closest earnings_date match within +/- window_days in raw/prices/{ticker}_earnings_surprise.csv,
    and computes SUE.

    Returns tuple: (SUE, EPS_Estimate, Reported_EPS, match_date_str_or_None)
    """
    sue_path = os.path.join(RAW_PRICES_DIR, f"{ticker}_earnings_surprise.csv")
    if not os.path.exists(sue_path):
        return None, None, None, None

    try:
        df_sue = pd.read_csv(sue_path)
        if df_sue.empty:
            return None, None, None, None

        # Standardize date column in earnings surprise file
        date_col = None
        for col in df_sue.columns:
            if "date" in col.lower():
                date_col = col
                break

        if not date_col:
            date_col = df_sue.columns[0]

        df_sue["clean_date"] = pd.to_datetime(df_sue[date_col], utc=True).dt.date
        t_date = pd.to_datetime(transcript_date_str).date()

        # Find closest date within +/- window_days
        df_sue["date_diff"] = df_sue["clean_date"].apply(lambda d: abs((d - t_date).days))
        valid_matches = df_sue[df_sue["date_diff"] <= window_days].sort_values("date_diff")

        if valid_matches.empty:
            return None, None, None, None

        best_match = valid_matches.iloc[0]
        
        # Look for EPS Estimate and Reported EPS columns
        est_col = [c for c in df_sue.columns if "estimate" in c.lower() or "eps estimate" in c.lower()]
        rep_col = [c for c in df_sue.columns if "reported" in c.lower() or "reported eps" in c.lower()]

        est_val = best_match[est_col[0]] if est_col else None
        rep_val = best_match[rep_col[0]] if rep_col else None

        sue_val = calculate_sue_from_surprise_row(est_val, rep_val)
        return sue_val, (float(est_val) if pd.notna(est_val) else None), (float(rep_val) if pd.notna(rep_val) else None), str(best_match["clean_date"])

    except Exception as e:
        logger.debug(f"Error reading SUE CSV for {ticker}: {e}")
        return None, None, None, None

def build_master_dataset() -> pd.DataFrame:
    """
    Merges NSS results with earnings surprise SUE data to build final master dataset.
    """
    os.makedirs(FINAL_DIR, exist_ok=True)

    if not os.path.exists(NSS_SCORES_PARQUET):
        raise FileNotFoundError(f"NSS scores file missing: {NSS_SCORES_PARQUET}. Run nss_calculator.py first.")

    df_nss = pd.read_parquet(NSS_SCORES_PARQUET)
    logger.info(f"Loaded {len(df_nss)} NSS transcript records.")

    missing_sue_logs = []
    sue_values = []
    eps_estimates = []
    reported_eps_list = []

    for row in df_nss.itertuples():
        t = row.ticker
        d = row.date
        
        sue, est, rep, m_date = match_sue_for_transcript(t, d, window_days=3)
        sue_values.append(sue)
        eps_estimates.append(est)
        reported_eps_list.append(rep)

        if sue is None:
            log_msg = f"TICKER: {t} | TRANSCRIPT_DATE: {d} | REASON: No earnings surprise match within +/- 3 days window\n"
            missing_sue_logs.append(log_msg)

    df_master = df_nss.copy()
    df_master["SUE"] = sue_values
    df_master["EPS_Estimate"] = eps_estimates
    df_master["Reported_EPS"] = reported_eps_list

    # Save master dataset
    df_master.to_parquet(MASTER_DATASET_PARQUET, index=False)
    logger.info(f"Saved master dataset to {MASTER_DATASET_PARQUET} ({len(df_master)} rows).")

    # Also save CSV copy in data/final for easy inspection
    master_csv_path = os.path.join(FINAL_DIR, "master_dataset.csv")
    df_master.to_csv(master_csv_path, index=False)

    # Save missing SUE log
    with open(MISSING_SUE_LOG, "w", encoding="utf-8") as f:
        if missing_sue_logs:
            f.write("".join(missing_sue_logs))
        else:
            f.write("All transcripts matched an earnings surprise record.\n")

    logger.info(f"Saved missing SUE log to {MISSING_SUE_LOG} ({len(missing_sue_logs)} missing).")

    non_null_sue_count = df_master["SUE"].notna().sum()
    low_sentence_count = df_master["low_sentence_count_flag"].sum()

    print("\n" + "="*80)
    print("MASTER DATASET BUILD SUMMARY")
    print("="*80)
    print(f"Total Transcript Calls        : {len(df_master)}")
    print(f"Calls with Non-Null SUE       : {non_null_sue_count} ({(non_null_sue_count/len(df_master))*100:.2f}%)")
    print(f"Calls Flagged for Low Sentences: {low_sentence_count} ({(low_sentence_count/len(df_master))*100:.2f}%)")
    print("="*80 + "\n")

    return df_master

if __name__ == "__main__":
    build_master_dataset()
