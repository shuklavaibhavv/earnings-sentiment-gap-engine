import re
import logging
from src.config import (
    HIGH_PRECISION_MARKERS,
    OPERATOR_MIN_POS_FRACTION,
    SUSPECT_MIN_PRESENTATION_FRACTION,
    SUSPECT_MAX_PRESENTATION_FRACTION,
)

logger = logging.getLogger(__name__)

def contains_forward_looking_disclaimer(text: str) -> bool:
    """
    Checks if the paragraph text contains forward-referencing disclaimers/boilerplate.
    """
    text_lower = text.lower()
    disclaimer_patterns = [
        r"will\s+be\s+followed\s+by",
        r"followed\s+by\s+a\s+question",
        r"followed\s+by\s+questions",
        r"followed\s+by\s+q&a",
        r"followed\s+by\s+q\s+and\s+a",
        r"followed\s+by\s+the\s+q&a",
        r"followed\s+by\s+the\s+q\s+and\s+a",
        r"there\s+will\s+be\s+an\s+opportunity",
        r"opportunity\s+for\s+a\s+question",
        r"opportunity\s+for\s+questions",
        r"opportunity\s+to\s+ask\s+questions",
        r"after\s+the\s+presentation",
        r"after\s+prepared\s+remarks",
        r"after\s+the\s+prepared\s+remarks",
        r"after\s+the\s+opening\s+remarks",
        r"after\s+introduction",
        r"after\s+the\s+introduction"
    ]
    for pattern in disclaimer_patterns:
        if re.search(pattern, text_lower):
            return True
    return False

def is_valid_qa_start(ordered_paras: list[dict], candidate_idx: int) -> bool:
    """
    Validates a candidate split point by inspecting candidate_idx and the next 5 paragraphs.
    First sentence-tokenizes these paragraphs (using tokenize_section_sentences from sentence_tokenizer),
    then concatenates them and checks if validation signals (analyst tags, question marks)
    appear within the first 500 characters of the concatenated text.
    """
    from src.preprocessing.sentence_tokenizer import tokenize_section_sentences

    paras_to_check = ordered_paras[candidate_idx : candidate_idx + 6]
    if not paras_to_check:
        return False

    section_paras = [(p.get("para_no", 0), p.get("text", "")) for p in paras_to_check]
    tokenized_sents = tokenize_section_sentences(section_paras)
    if not tokenized_sents:
        return False

    content = " ".join(s["sentence_text"] for s in tokenized_sents)
    target_text = content[:500]

    analyst_pattern = re.compile(r"-\s*Analyst|Research Analyst|\bAnalyst\b", re.IGNORECASE)
    has_analyst = bool(analyst_pattern.search(target_text))
    has_question = "?" in target_text

    return has_analyst or has_question

def split_transcript_sections(paragraphs: list[dict]) -> dict:
    """
    Splits a transcript into presentation and qa sections using cross-validated
    high-precision markers and position safeguards.
    """
    if not paragraphs:
        return {
            "presentation": [],
            "qa": [],
            "method_used": "none",
            "split_index": 0,
            "presentation_count": 0,
            "qa_count": 0,
            "total_paragraphs": 0,
            "presentation_fraction": 0.0,
            "status": "SUSPECT",
            "warning": "Empty paragraphs list provided."
        }

    ordered_paras = sorted(paragraphs, key=lambda x: int(x.get("para_no", 0)))
    total_n = len(ordered_paras)
    max_allowed_idx = int(0.90 * total_n)  # Exclude last 10% of transcript

    split_idx = None
    method_used = None

    # 1. Primary Strategy: High-precision marker search with cross-validation
    for idx in range(0, max_allowed_idx):
        text_lower = ordered_paras[idx].get("text", "").lower()
        if contains_forward_looking_disclaimer(text_lower):
            continue

        matched_marker = None
        for marker in HIGH_PRECISION_MARKERS:
            pattern = r"\b" + re.escape(marker) + r"\b"
            if re.search(pattern, text_lower):
                matched_marker = marker
                break

        if matched_marker is not None:
            if is_valid_qa_start(ordered_paras, idx):
                split_idx = idx
                method_used = f"high_precision_marker ({matched_marker})"
                break
            else:
                logger.debug(f"Candidate marker '{matched_marker}' at para {idx} failed Q&A validation. Continuing search.")

    # 2. Secondary Strategy: Lone 'operator' fallback (between 40% and 90% of call)
    if split_idx is None:
        min_op_idx = int(OPERATOR_MIN_POS_FRACTION * total_n)
        for idx in range(min_op_idx, max_allowed_idx):
            text_lower = ordered_paras[idx].get("text", "").lower()
            if contains_forward_looking_disclaimer(text_lower):
                continue
            if re.search(r"\boperator\b", text_lower):
                if is_valid_qa_start(ordered_paras, idx):
                    split_idx = idx
                    method_used = "operator_fallback (validated)"
                    break

    # 3. Tertiary Strategy: Speaker turn / question density fallback (between 10% and 90% of call)
    if split_idx is None:
        min_turn_idx = max(1, int(0.10 * total_n))
        analyst_pattern = re.compile(r"-\s*Analyst|Research Analyst|\bAnalyst\b", re.IGNORECASE)
        for idx in range(min_turn_idx, max_allowed_idx):
            txt = ordered_paras[idx].get("text", "")
            if contains_forward_looking_disclaimer(txt):
                continue
            is_analyst = bool(analyst_pattern.search(txt))
            is_question = "?" in txt or bool(re.search(r"\b(first question|follow-up)\b", txt, re.IGNORECASE))
            if is_analyst or is_question:
                if is_valid_qa_start(ordered_paras, idx):
                    split_idx = idx
                    method_used = "turn_density_fallback (validated)"
                    break

    # 4. Default Fallback if no candidate passed validation
    if split_idx is None:
        split_idx = max(1, int(0.15 * total_n)) if total_n > 1 else 0
        method_used = "default_fallback"

    presentation_paras = [(p.get("para_no"), p.get("text")) for p in ordered_paras[:split_idx]]
    qa_paras = [(p.get("para_no"), p.get("text")) for p in ordered_paras[split_idx:]]

    pres_count = len(presentation_paras)
    qa_count = len(qa_paras)
    pres_fraction = pres_count / total_n if total_n > 0 else 0.0

    warning = None
    if pres_fraction < SUSPECT_MIN_PRESENTATION_FRACTION:
        status = "SUSPECT"
        warning = f"Presentation fraction ({pres_fraction:.2f}) < {SUSPECT_MIN_PRESENTATION_FRACTION}"
    elif pres_fraction > SUSPECT_MAX_PRESENTATION_FRACTION:
        status = "SUSPECT"
        warning = f"Presentation fraction ({pres_fraction:.2f}) > {SUSPECT_MAX_PRESENTATION_FRACTION}"
    elif pres_count == 0:
        status = "SUSPECT"
        warning = "Presentation section is empty."
    elif qa_count == 0:
        status = "SUSPECT"
        warning = "Q&A section is empty."
    else:
        status = "OK"

    return {
        "presentation": presentation_paras,
        "qa": qa_paras,
        "method_used": method_used,
        "split_index": split_idx,
        "presentation_count": pres_count,
        "qa_count": qa_count,
        "total_paragraphs": total_n,
        "presentation_fraction": round(pres_fraction, 4),
        "status": status,
        "warning": warning
    }
