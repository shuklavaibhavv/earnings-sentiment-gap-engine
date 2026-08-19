import os
import glob
import json
import pandas as pd
from collections import Counter

TRANSCRIPTS_DIR = os.path.join("data", "raw", "transcripts")

def inspect_transcripts():
    files = sorted(glob.glob(os.path.join(TRANSCRIPTS_DIR, "*.json")))
    if not files:
        print("ERROR: No transcript files found in data/raw/transcripts/")
        return

    print("================================================================================")
    print(f"PHASE 2 DATA INSPECTION (Total Transcripts: {len(files)})")
    print("================================================================================")

    # 1. Print 5 sample rows (text, label, para_no) from one transcript in para_no order
    sample_file = files[0]
    with open(sample_file, "r", encoding="utf-8") as f:
        sample_data = json.load(f)

    print(f"\n--- ITEM 1: 5 Sample Paragraphs from Transcript ({sample_data['ticker']} - {sample_data['date']}) ---")
    paragraphs = sample_data.get("paragraphs", [])
    # Sort by para_no
    paragraphs_sorted = sorted(paragraphs, key=lambda x: int(x.get("para_no", 0)))
    
    for i, p in enumerate(paragraphs_sorted[:5]):
        print(f"\n[Paragraph #{p.get('para_no')}] (Label: {p.get('label')})")
        print(f"Text Snippet: {repr(p.get('text', '')[:250])}")

    # Also inspect speaker tags across several paragraphs in multiple transcripts
    speaker_tag_samples = []
    for fpath in files[:10]:
        with open(fpath, "r", encoding="utf-8") as f:
            tdata = json.load(f)
            for p in tdata.get("paragraphs", [])[:15]:
                txt = p.get("text", "")
                if ":" in txt[:50] or "-" in txt[:50] or "Operator" in txt:
                    speaker_tag_samples.append((tdata["ticker"], p.get("para_no"), txt[:80]))
    
    print("\n--- ITEM 1 (Addendum): Examples of Inline Speaker Tags / Lines ---")
    for ticker, pno, line in speaker_tag_samples[:8]:
        print(f"[{ticker} p#{pno}]: {repr(line)}")

    # 2. Distinct/range of values in label column & distribution across dataset
    all_labels = []
    label_by_position = {"early": [], "middle": [], "late": []}

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            tdata = json.load(f)
            paras = tdata.get("paragraphs", [])
            n = len(paras)
            for idx, p in enumerate(paras):
                lbl = p.get("label")
                all_labels.append(lbl)
                rel_pos = idx / max(1, n - 1)
                if rel_pos < 0.33:
                    label_by_position["early"].append(lbl)
                elif rel_pos < 0.66:
                    label_by_position["middle"].append(lbl)
                else:
                    label_by_position["late"].append(lbl)

    label_counts = Counter(all_labels)
    print(f"\n--- ITEM 2: Label Column Values & Distribution ---")
    print(f"Distinct Labels & Counts across {len(all_labels)} total paragraphs:")
    for lbl, count in label_counts.most_common():
        pct = (count / len(all_labels)) * 100
        print(f"  - Label {repr(lbl)}: {count} paragraphs ({pct:.2f}%)")

    print("\nLabel distribution by transcript position (Early vs Middle vs Late):")
    for pos in ["early", "middle", "late"]:
        pos_counts = Counter(label_by_position[pos])
        print(f"  - {pos.capitalize()} 33% of transcript: {dict(pos_counts)}")

    # 3. Common Q&A section markers search across all 188 transcripts
    markers = [
        "question-and-answer",
        "questions and answers",
        "question and answer",
        "q&a",
        "first question",
        "operator",
        "question-and-answer session",
        "questions & answers"
    ]

    has_marker_count = 0
    marker_matched_detail = Counter()
    transcripts_without_marker = []

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            tdata = json.load(f)
            paras = tdata.get("paragraphs", [])
            paras_sorted = sorted(paras, key=lambda x: int(x.get("para_no", 0)))
            
            found_marker = False
            first_match = None
            
            for p in paras_sorted:
                text_lower = p.get("text", "").lower()
                for m in markers:
                    if m in text_lower:
                        found_marker = True
                        if not first_match:
                            first_match = (m, p.get("para_no"), p.get("text")[:100])
                        break
            
            if found_marker:
                has_marker_count += 1
                marker_matched_detail[first_match[0]] += 1
            else:
                transcripts_without_marker.append((tdata["ticker"], tdata["date"]))

    total_t = len(files)
    pct_marker = (has_marker_count / total_t) * 100
    print(f"\n--- ITEM 3: Search for Q&A Section Markers ---")
    print(f"Transcripts with at least one Q&A marker: {has_marker_count} / {total_t} ({pct_marker:.2f}%)")
    print(f"Transcripts WITHOUT clear marker: {total_t - has_marker_count} / {total_t} ({(100 - pct_marker):.2f}%)")
    print(f"Breakdown of first matched marker terms:")
    for m, cnt in marker_matched_detail.most_common():
        print(f"  - Term {repr(m)}: {cnt} transcripts")

    if transcripts_without_marker:
        print(f"\nSample transcripts without clear marker (first 5):")
        for t, d in transcripts_without_marker[:5]:
            print(f"  - {t}_{d}")

    print("\n================================================================================")
    print("INSPECTION COMPLETE. STOPPING FOR USER REVIEW BEFORE BUILDING SPLITTER.")
    print("================================================================================")

if __name__ == "__main__":
    inspect_transcripts()
