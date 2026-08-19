import os
import logging
import pandas as pd
from src.config import (
    SENTENCE_SCORES_PARQUET,
    NSS_SCORES_PARQUET,
    NSS_WARNINGS_LOG,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def calculate_nss(pos_count: int, neg_count: int, neutral_count: int) -> float:
    """
    Computes Net Sentiment Score (NSS):
    NSS = (N_pos - N_neg) / (N_pos + N_neg + N_neutral)
    """
    total = pos_count + neg_count + neutral_count
    if total == 0:
        return 0.0
    return (pos_count - neg_count) / total

def compute_transcript_nss_and_gap(df_sentences: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Computes Presentation NSS, QA NSS, and Sentiment Gap per (ticker, date).
    Logs warnings for low sentence counts (<5 sentences).
    """
    warnings = []
    nss_rows = []

    # Group by (ticker, date, section)
    grouped = df_sentences.groupby(["ticker", "date", "section"])

    section_stats = {}
    for (ticker, date_str, section), group in grouped:
        counts = group["predicted_label"].value_counts()
        n_pos = int(counts.get("positive", 0))
        n_neg = int(counts.get("negative", 0))
        n_neu = int(counts.get("neutral", 0))
        n_total = len(group)
        
        nss_val = calculate_nss(n_pos, n_neg, n_neu)
        
        section_stats[(ticker, date_str, section)] = {
            "nss": round(nss_val, 4),
            "sentence_count": n_total,
            "pos_count": n_pos,
            "neg_count": n_neg,
            "neu_count": n_neu
        }

    # Group by unique (ticker, date) calls
    unique_calls = df_sentences[["ticker", "date"]].drop_duplicates().sort_values(["ticker", "date"])

    for row in unique_calls.itertuples():
        t = row.ticker
        d = row.date

        pres_data = section_stats.get((t, d, "presentation"), {"nss": 0.0, "sentence_count": 0})
        qa_data = section_stats.get((t, d, "qa"), {"nss": 0.0, "sentence_count": 0})

        pres_nss = pres_data["nss"]
        qa_nss = qa_data["nss"]
        pres_count = pres_data["sentence_count"]
        qa_count = qa_data["sentence_count"]

        sentiment_gap = round(qa_nss - pres_nss, 4)

        # Flag low sentence counts (< 5)
        low_pres = pres_count < 5
        low_qa = qa_count < 5
        is_low_count = low_pres or low_qa

        if is_low_count:
            warn_reasons = []
            if low_pres:
                warn_reasons.append(f"Presentation sentence count ({pres_count}) < 5")
            if low_qa:
                warn_reasons.append(f"QA sentence count ({qa_count}) < 5")
            
            warn_msg = f"TRANSCRIPT: {t}_{d} | REASON: {'; '.join(warn_reasons)}"
            warnings.append(warn_msg)
            logger.warning(warn_msg)

        nss_rows.append({
            "ticker": t,
            "date": d,
            "Presentation_NSS": pres_nss,
            "QA_NSS": qa_nss,
            "Presentation_sentence_count": pres_count,
            "QA_sentence_count": qa_count,
            "Sentiment_Gap": sentiment_gap,
            "low_sentence_count_flag": is_low_count
        })

    df_nss = pd.DataFrame(nss_rows)
    return df_nss, warnings

def process_nss_pipeline() -> pd.DataFrame:
    if not os.path.exists(SENTENCE_SCORES_PARQUET):
        raise FileNotFoundError(f"Sentence scores parquet missing: {SENTENCE_SCORES_PARQUET}. Run finbert_engine.py first.")

    logger.info(f"Loading sentence scores from {SENTENCE_SCORES_PARQUET}...")
    df_sentences = pd.read_parquet(SENTENCE_SCORES_PARQUET)

    df_nss, warnings = compute_transcript_nss_and_gap(df_sentences)

    # Save outputs
    df_nss.to_parquet(NSS_SCORES_PARQUET, index=False)
    logger.info(f"Saved NSS scores to {NSS_SCORES_PARQUET} ({len(df_nss)} transcript calls).")

    with open(NSS_WARNINGS_LOG, "w", encoding="utf-8") as f:
        if warnings:
            f.write("\n".join(warnings) + "\n")
        else:
            f.write("No NSS low sentence count warnings detected.\n")

    logger.info(f"Saved NSS warnings to {NSS_WARNINGS_LOG} ({len(warnings)} warnings).")

    return df_nss

if __name__ == "__main__":
    process_nss_pipeline()
