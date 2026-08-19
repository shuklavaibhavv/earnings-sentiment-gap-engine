import os
import glob
import json
import random
import logging
import pandas as pd
from src.config import (
    RAW_TRANSCRIPTS_DIR,
    PROCESSED_DIR,
    SECTIONS_PARQUET_PATH,
    DIAGNOSTICS_CSV_PATH,
    WARNINGS_LOG_PATH,
    MANUAL_REVIEW_SAMPLE_PATH,
)
from src.preprocessing.section_splitter import split_transcript_sections
from src.preprocessing.sentence_tokenizer import tokenize_section_sentences

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def process_all_transcripts(seed: int = 42):
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    transcript_files = sorted(glob.glob(os.path.join(RAW_TRANSCRIPTS_DIR, "*.json")))
    if not transcript_files:
        raise FileNotFoundError(f"No raw transcript JSON files found in {RAW_TRANSCRIPTS_DIR}")
        
    logger.info(f"Processing {len(transcript_files)} raw transcripts for Phase 2...")
    
    all_sections_rows = []
    diagnostics_rows = []
    warnings_list = []
    processed_samples = []  # Will store metadata for manual review sample
    
    method_counts = {}
    
    for filepath in transcript_files:
        with open(filepath, "r", encoding="utf-8") as f:
            tdata = json.load(f)
            
        ticker = tdata["ticker"]
        date_str = tdata["date"]
        paragraphs = tdata.get("paragraphs", [])
        
        # 1. Split Into Presentation vs Q&A
        split_res = split_transcript_sections(paragraphs)
        
        pres_paras = split_res["presentation"]
        qa_paras = split_res["qa"]
        method_used = split_res["method_used"]
        status = split_res["status"]
        pres_frac = split_res["presentation_fraction"]
        warning = split_res["warning"]
        
        base_method = method_used.split()[0]
        method_counts[base_method] = method_counts.get(base_method, 0) + 1
        
        diagnostics_rows.append({
            "ticker": ticker,
            "date": date_str,
            "total_paragraphs": split_res["total_paragraphs"],
            "presentation_paragraphs": split_res["presentation_count"],
            "qa_paragraphs": split_res["qa_count"],
            "presentation_fraction": pres_frac,
            "method_used": method_used,
            "status": status
        })
        
        if status == "SUSPECT" or warning:
            warn_msg = f"TRANSCRIPT: {ticker}_{date_str} | STATUS: {status} | METHOD: {method_used} | REASON: {warning or 'Suspect presentation fraction'}"
            warnings_list.append(warn_msg)
            logger.warning(warn_msg)
            
        # 2. Tokenize Sentences per Section
        pres_sents = tokenize_section_sentences(pres_paras)
        qa_sents = tokenize_section_sentences(qa_paras)
        
        sent_id = 1
        for s in pres_sents:
            all_sections_rows.append({
                "ticker": ticker,
                "date": date_str,
                "section": "presentation",
                "para_no": s["para_no"],
                "sentence_id": sent_id,
                "sentence_text": s["sentence_text"]
            })
            sent_id += 1
            
        for s in qa_sents:
            all_sections_rows.append({
                "ticker": ticker,
                "date": date_str,
                "section": "qa",
                "para_no": s["para_no"],
                "sentence_id": sent_id,
                "sentence_text": s["sentence_text"]
            })
            sent_id += 1
            
        # Record sample details
        first_2_pres = [s["sentence_text"] for s in pres_sents[:2]]
        first_2_qa = [s["sentence_text"] for s in qa_sents[:2]]
        processed_samples.append({
            "ticker": ticker,
            "date": date_str,
            "method_used": method_used,
            "first_2_pres": first_2_pres,
            "first_2_qa": first_2_qa
        })
        
    # 3. Save sections_split.parquet
    df_sections = pd.DataFrame(all_sections_rows)
    df_sections.to_parquet(SECTIONS_PARQUET_PATH, index=False)
    logger.info(f"Saved split sections to {SECTIONS_PARQUET_PATH} ({len(df_sections)} total sentence rows).")
    
    # 4. Save split_diagnostics.csv
    df_diag = pd.DataFrame(diagnostics_rows)
    df_diag.to_csv(DIAGNOSTICS_CSV_PATH, index=False)
    logger.info(f"Saved diagnostics to {DIAGNOSTICS_CSV_PATH} ({len(df_diag)} rows).")
    
    # 5. Save split_warnings.log
    with open(WARNINGS_LOG_PATH, "w", encoding="utf-8") as f:
        if warnings_list:
            f.write("\n".join(warnings_list) + "\n")
        else:
            f.write("No splitting warnings or suspect transcripts detected.\n")
    logger.info(f"Saved split warnings to {WARNINGS_LOG_PATH} ({len(warnings_list)} warnings).")
    
    # 6. Generate 15-Sample Manual Review File
    random.seed(seed)
    sampled_15 = random.sample(processed_samples, min(15, len(processed_samples)))
    
    review_lines = []
    review_lines.append("="*80)
    review_lines.append("PHASE 2 SECTION SPLITTING — 15 TRANSCRIPT MANUAL REVIEW SAMPLE")
    review_lines.append("="*80 + "\n")
    
    for idx, sample in enumerate(sampled_15, 1):
        review_lines.append(f"SAMPLE {idx}/15: {sample['ticker']} ({sample['date']})")
        review_lines.append(f"Method Used: {sample['method_used']}")
        review_lines.append("First 2 Presentation Sentences:")
        for s in sample["first_2_pres"]:
            review_lines.append(f"  - {s}")
        if not sample["first_2_pres"]:
            review_lines.append("  - [None detected]")
            
        review_lines.append("First 2 Q&A Sentences:")
        for s in sample["first_2_qa"]:
            review_lines.append(f"  - {s}")
        if not sample["first_2_qa"]:
            review_lines.append("  - [None detected]")
        review_lines.append("-" * 80)
        
    with open(MANUAL_REVIEW_SAMPLE_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(review_lines) + "\n")
    logger.info(f"Saved 15-transcript manual review sample to {MANUAL_REVIEW_SAMPLE_PATH}.")
    
    # Print Execution Summary
    print("\n" + "="*80)
    print("PHASE 2 PREPROCESSING & SECTION SPLITTING SUMMARY")
    print("="*80)
    print(f"Total Transcripts Processed : {len(transcript_files)}")
    print(f"Total Sentences Tokenized   : {len(df_sections)}")
    print(f"Total Warnings / Suspects   : {len(warnings_list)}")
    print(f"Method Breakdown:")
    for method, count in method_counts.items():
        pct = (count / len(transcript_files)) * 100
        print(f"  - {method:<30}: {count} ({pct:.2f}%)")
    print("="*80 + "\n")
    
    return {
        "total_transcripts": len(transcript_files),
        "total_sentences": len(df_sections),
        "suspect_count": len(warnings_list),
        "method_counts": method_counts
    }

if __name__ == "__main__":
    process_all_transcripts()
