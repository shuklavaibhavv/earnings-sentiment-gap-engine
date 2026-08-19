import re
import spacy
import logging
from src.config import SPACY_MODEL_NAME, MIN_SENTENCE_LENGTH

logger = logging.getLogger(__name__)

_nlp = None

def get_spacy_nlp():
    """
    Lazy loads or downloads spaCy's en_core_web_sm pipeline.
    """
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load(SPACY_MODEL_NAME)
        except OSError:
            logger.info(f"spaCy model '{SPACY_MODEL_NAME}' not found. Downloading...")
            spacy.cli.download(SPACY_MODEL_NAME)
            _nlp = spacy.load(SPACY_MODEL_NAME)
    return _nlp

def is_junk_sentence(text: str, min_len: int = MIN_SENTENCE_LENGTH) -> bool:
    """
    Returns True if the sentence is junk, noise, under min_len characters,
    or pure numbers/table formatting.
    """
    clean_text = text.strip()
    if len(clean_text) < min_len:
        return True

    # Check ratio of alphabetic letters vs numbers/punctuation/symbols
    letters = [ch for ch in clean_text if ch.isalpha()]
    if not letters:
        return True  # Pure numbers or symbols

    # If alphabetic characters account for less than 30% of total non-whitespace chars, treat as table/numeric junk
    non_space_chars = len(clean_text.replace(" ", ""))
    if len(letters) / non_space_chars < 0.30:
        return True

    # Check for pure bullet/number lists (e.g. "1. 2. 3. 4. 5.")
    if re.match(r"^(\d+[\.\)]\s*)+$", clean_text):
        return True

    return False

def tokenize_section_sentences(section_paras: list[tuple[int, str]]) -> list[dict]:
    """
    Tokenizes a list of (para_no, paragraph_text) tuples into filtered sentences.
    Returns list of dicts: [{'para_no': int, 'sentence_text': str}]
    """
    nlp = get_spacy_nlp()
    tokenized_sentences = []
    
    for para_no, para_text in section_paras:
        if not para_text or not para_text.strip():
            continue
            
        doc = nlp(para_text)
        for sent in doc.sents:
            sent_text = sent.text.strip()
            # Replace whitespace newlines/tabs with single space
            sent_text = re.sub(r"\s+", " ", sent_text)
            
            if not is_junk_sentence(sent_text):
                tokenized_sentences.append({
                    "para_no": para_no,
                    "sentence_text": sent_text
                })
                
    return tokenized_sentences
