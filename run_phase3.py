import os
import sys
import time
import logging
import pandas as pd
from src.sentiment.finbert_engine import run_finbert_sentiment_pipeline
from src.sentiment.nss_calculator import process_nss_pipeline
from src.sentiment.build_master_dataset import build_master_dataset
from src.config import SENTENCE_SCORES_PARQUET, MASTER_DATASET_PARQUET

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    print("\n" + "="*80)
    print("EARNINGS SENTIMENT GAP ENGINE — PHASE 3 FINBERT INFERENCE & SENTIMENT ENGINE")
    print("="*80 + "\n")

    overall_start_time = time.time()

    # Step 1: Run FinBERT Inference Pipeline
    logger.info("STEP 1: Running FinBERT Inference across all sentences...")
    df_sentence_scores, inference_time = run_finbert_sentiment_pipeline()

    total_sentences = len(df_sentence_scores)
    sps = total_sentences / inference_time if inference_time > 0 else 0

    # Step 2: Calculate NSS & Sentiment Gap
    logger.info("STEP 2: Calculating Net Sentiment Scores (NSS) and Sentiment Gaps...")
    df_nss = process_nss_pipeline()

    # Step 3: Build Master Dataset with SUE
    logger.info("STEP 3: Merging Earnings Surprise (SUE) and Building Master Dataset...")
    df_master = build_master_dataset()

    total_pipeline_time = time.time() - overall_start_time

    # Step 4: Step 5 Output Reports
    print("\n" + "="*85)
    print("PHASE 3 FINAL EXECUTION & SENTIMENT DIAGNOSTICS REPORT")
    print("="*85)

    print(f"\n1. PERFORMANCE METRICS:")
    print(f"   - Total Sentences Processed : {total_sentences:,}")
    print(f"   - Total Pipeline Time       : {total_pipeline_time:.2f} seconds ({total_pipeline_time/60:.2f} minutes)")
    print(f"   - Inference Throughput      : {sps:.1f} sentences/second")

    # Class distribution of predicted_label
    label_counts = df_sentence_scores["predicted_label"].value_counts()
    print(f"\n2. FINBERT PREDICTED LABEL CLASS DISTRIBUTION:")
    for lbl, count in label_counts.items():
        pct = (count / total_sentences) * 100
        print(f"   - {lbl.capitalize():<12}: {count:,} sentences ({pct:.2f}%)")

    # Summary statistics of Presentation_NSS, QA_NSS, Sentiment_Gap
    print(f"\n3. SUMMARY STATISTICS ACROSS ALL TRANSCRIPTS (master_dataset.parquet):")
    cols_to_stat = ["Presentation_NSS", "QA_NSS", "Sentiment_Gap"]
    stat_df = df_master[cols_to_stat].describe().T[["mean", "50%", "min", "max", "std"]]
    stat_df.rename(columns={"50%": "median"}, inplace=True)
    
    print(f"{'METRIC':<20} | {'MEAN':<8} | {'MEDIAN':<8} | {'MIN':<8} | {'MAX':<8} | {'STD':<8}")
    print("-" * 75)
    for row in stat_df.itertuples():
        print(f"{row.Index:<20} | {row.mean:<8.4f} | {row.median:<8.4f} | {row.min:<8.4f} | {row.max:<8.4f} | {row.std:<8.4f}")

    # Top 5 Most Negative Sentiment Gap
    top5_neg = df_master.sort_values("Sentiment_Gap").head(5)
    print(f"\n4. TOP 5 MOST NEGATIVE SENTIMENT GAP TRANSCRIPTS (Q&A much worse than Presentation):")
    print(f"{'TICKER':<8} | {'DATE':<12} | {'PRES NSS':<10} | {'QA NSS':<10} | {'GAP (QA-PRES)':<12} | {'SUE':<8}")
    print("-" * 70)
    for r in top5_neg.itertuples():
        sue_str = f"{r.SUE:.4f}" if pd.notna(r.SUE) else "N/A"
        print(f"{r.ticker:<8} | {r.date:<12} | {r.Presentation_NSS:<10.4f} | {r.QA_NSS:<10.4f} | {r.Sentiment_Gap:<12.4f} | {sue_str:<8}")

    # Top 5 Most Positive Sentiment Gap
    top5_pos = df_master.sort_values("Sentiment_Gap", ascending=False).head(5)
    print(f"\n5. TOP 5 MOST POSITIVE SENTIMENT GAP TRANSCRIPTS (Q&A much better than Presentation):")
    print(f"{'TICKER':<8} | {'DATE':<12} | {'PRES NSS':<10} | {'QA NSS':<10} | {'GAP (QA-PRES)':<12} | {'SUE':<8}")
    print("-" * 70)
    for r in top5_pos.itertuples():
        sue_str = f"{r.SUE:.4f}" if pd.notna(r.SUE) else "N/A"
        print(f"{r.ticker:<8} | {r.date:<12} | {r.Presentation_NSS:<10.4f} | {r.QA_NSS:<10.4f} | {r.Sentiment_Gap:<12.4f} | {sue_str:<8}")

    print("\n" + "="*85)
    print("PHASE 3 COMPLETE. STOPPING FOR USER REVIEW BEFORE PHASE 4.")
    print("="*85 + "\n")

if __name__ == "__main__":
    main()
