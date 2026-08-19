import os
import glob
import time
import logging
import torch
import pandas as pd
from tqdm import tqdm
from transformers import pipeline
from src.config import (
    SECTIONS_PARQUET_PATH,
    PARTIAL_FINBERT_DIR,
    SENTENCE_SCORES_PARQUET,
    FINBERT_ERRORS_LOG,
    FINBERT_MODEL_NAME,
    FINBERT_BATCH_SIZE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def get_device():
    """
    Returns optimal PyTorch device (CUDA, MPS, or CPU).
    """
    if torch.cuda.is_available():
        logger.info("Using CUDA GPU for FinBERT inference.")
        return 0  # GPU device index
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("Using Apple Silicon MPS for FinBERT inference.")
        return "mps"
    else:
        logger.info("Using CPU for FinBERT inference.")
        return -1

def run_finbert_sentiment_pipeline(batch_size: int = FINBERT_BATCH_SIZE) -> tuple[pd.DataFrame, float]:
    """
    Runs FinBERT text-classification pipeline across all sentence rows in sections_split.parquet,
    using ticker-level checkpointing to data/processed/finbert_scores_partial/.
    """
    os.makedirs(PARTIAL_FINBERT_DIR, exist_ok=True)

    if not os.path.exists(SECTIONS_PARQUET_PATH):
        raise FileNotFoundError(f"Processed sections file missing: {SECTIONS_PARQUET_PATH}. Run Phase 2 first.")

    logger.info(f"Loading sections dataset from {SECTIONS_PARQUET_PATH}...")
    df_sections = pd.read_parquet(SECTIONS_PARQUET_PATH)
    total_sentences_all = len(df_sections)
    tickers = sorted(df_sections["ticker"].unique())

    logger.info(f"Total Sentences: {total_sentences_all:,} across {len(tickers)} tickers.")

    # Check existing partial checkpoints
    done_tickers = set()
    for partial_file in glob.glob(os.path.join(PARTIAL_FINBERT_DIR, "*.parquet")):
        tname = os.path.basename(partial_file).replace(".parquet", "")
        done_tickers.add(tname)

    remaining_tickers = [t for t in tickers if t not in done_tickers]
    logger.info(f"Checkpointing Status: {len(done_tickers)}/{len(tickers)} tickers already completed. {len(remaining_tickers)} remaining.")

    if not remaining_tickers:
        logger.info("All tickers already processed! Combining partial checkpoints...")
        partial_dfs = [pd.read_parquet(f) for f in glob.glob(os.path.join(PARTIAL_FINBERT_DIR, "*.parquet"))]
        combined_df = pd.concat(partial_dfs, ignore_index=True)
        combined_df.to_parquet(SENTENCE_SCORES_PARQUET, index=False)
        return combined_df, 0.0

    # Load FinBERT pipeline
    device = get_device()
    logger.info(f"Loading Hugging Face pipeline for '{FINBERT_MODEL_NAME}'...")
    nlp = pipeline(
        "text-classification",
        model=FINBERT_MODEL_NAME,
        top_k=None,
        truncation=True,
        max_length=512,
        device=device
    )

    start_time = time.time()
    total_processed = 0

    # Open error log
    with open(FINBERT_ERRORS_LOG, "a", encoding="utf-8") as err_file:
        for ticker in remaining_tickers:
            ticker_df = df_sections[df_sections["ticker"] == ticker].copy()
            ticker_sentences = ticker_df["sentence_text"].tolist()
            
            logger.info(f"Processing ticker {ticker} ({len(ticker_sentences):,} sentences)...")
            
            results = []
            
            # Process in batches
            for i in tqdm(range(0, len(ticker_sentences), batch_size), desc=f"FinBERT [{ticker}]"):
                batch_text = ticker_sentences[i : i + batch_size]
                batch_meta = ticker_df.iloc[i : i + batch_size]
                
                try:
                    # Run FinBERT inference on batch
                    outputs = nlp(batch_text)
                    
                    for row_tuple, scores in zip(batch_meta.itertuples(), outputs):
                        # scores is list of dicts: [{'label': 'positive', 'score': 0.9}, ...]
                        prob_map = {item["label"].lower(): item["score"] for item in scores}
                        p_pos = float(prob_map.get("positive", 0.0))
                        p_neg = float(prob_map.get("negative", 0.0))
                        p_neu = float(prob_map.get("neutral", 0.0))
                        
                        # Determine argmax predicted label
                        if p_pos >= p_neg and p_pos >= p_neu:
                            pred = "positive"
                        elif p_neg >= p_pos and p_neg >= p_neu:
                            pred = "negative"
                        else:
                            pred = "neutral"
                            
                        results.append({
                            "ticker": row_tuple.ticker,
                            "date": row_tuple.date,
                            "section": row_tuple.section,
                            "para_no": row_tuple.para_no,
                            "sentence_id": row_tuple.sentence_id,
                            "sentence_text": row_tuple.sentence_text,
                            "prob_positive": p_pos,
                            "prob_negative": p_neg,
                            "prob_neutral": p_neu,
                            "predicted_label": pred
                        })
                        
                except Exception as batch_err:
                    # Single sentence fallback for error isolate
                    logger.warning(f"Batch error for {ticker} at index {i}: {batch_err}. Retrying sentence by sentence.")
                    for row_tuple, txt in zip(batch_meta.itertuples(), batch_text):
                        try:
                            output = nlp([txt])[0]
                            prob_map = {item["label"].lower(): item["score"] for item in output}
                            p_pos = float(prob_map.get("positive", 0.0))
                            p_neg = float(prob_map.get("negative", 0.0))
                            p_neu = float(prob_map.get("neutral", 0.0))
                            pred = "positive" if (p_pos >= p_neg and p_pos >= p_neu) else ("negative" if (p_neg >= p_pos and p_neg >= p_neu) else "neutral")
                            results.append({
                                "ticker": row_tuple.ticker,
                                "date": row_tuple.date,
                                "section": row_tuple.section,
                                "para_no": row_tuple.para_no,
                                "sentence_id": row_tuple.sentence_id,
                                "sentence_text": row_tuple.sentence_text,
                                "prob_positive": p_pos,
                                "prob_negative": p_neg,
                                "prob_neutral": p_neu,
                                "predicted_label": pred
                            })
                        except Exception as single_err:
                            log_entry = f"TICKER: {row_tuple.ticker} | DATE: {row_tuple.date} | ERROR: {single_err} | SENTENCE: {repr(txt[:100])}\n"
                            err_file.write(log_entry)
                            logger.error(f"Skipping bad sentence: {single_err}")

                total_processed += len(batch_text)
                if total_processed % 1000 == 0:
                    elapsed = time.time() - start_time
                    sps = total_processed / elapsed if elapsed > 0 else 0
                    logger.info(f"RUNNING SUMMARY: Processed {total_processed:,} sentences | Speed: {sps:.1f} sent/sec.")

            # Save ticker partial checkpoint
            ticker_df_res = pd.DataFrame(results)
            partial_path = os.path.join(PARTIAL_FINBERT_DIR, f"{ticker}.parquet")
            ticker_df_res.to_parquet(partial_path, index=False)
            logger.info(f"Saved ticker checkpoint: {partial_path} ({len(ticker_df_res):,} rows).")

    # Combine all partial checkpoints into final sentence scores parquet
    all_partial_files = glob.glob(os.path.join(PARTIAL_FINBERT_DIR, "*.parquet"))
    combined_df = pd.concat([pd.read_parquet(f) for f in all_partial_files], ignore_index=True)
    combined_df.to_parquet(SENTENCE_SCORES_PARQUET, index=False)
    logger.info(f"Combined all ticker checkpoints -> {SENTENCE_SCORES_PARQUET} ({len(combined_df):,} total rows).")

    elapsed_time = time.time() - start_time
    return combined_df, elapsed_time

if __name__ == "__main__":
    run_finbert_sentiment_pipeline()
