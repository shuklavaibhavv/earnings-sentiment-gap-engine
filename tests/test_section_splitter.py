import pytest
from src.preprocessing.section_splitter import split_transcript_sections
from src.preprocessing.sentence_tokenizer import is_junk_sentence, tokenize_section_sentences

def test_high_precision_marker_split():
    """
    (a) Test high-precision marker-based splitting works correctly when followed by live Q&A.
    """
    paragraphs = [
        {"para_no": 1, "text": "Good morning and welcome to the quarterly earnings conference call."},
        {"para_no": 2, "text": "Revenue was up 15% year over year with strong margin expansion."},
        {"para_no": 3, "text": "We will now begin the Question-and-Answer Session."},
        {"para_no": 4, "text": "Jim Suva - Analyst: Can you elaborate on your growth in international markets?"},
        {"para_no": 5, "text": "CEO: Sure, international demand remained robust across all regions."},
        {"para_no": 6, "text": "Katy Huberty - Analyst: What are your capital expenditure plans?"},
        {"para_no": 7, "text": "CFO: We expect CapEx of approximately $500 million."}
    ]
    
    result = split_transcript_sections(paragraphs)
    assert "high_precision_marker" in result["method_used"]
    assert result["split_index"] == 2
    assert len(result["presentation"]) == 2
    assert len(result["qa"]) == 5

def test_operator_disclaimer_false_positive_prevention():
    """
    REGRESSION TEST: Test that an operator's opening disclaimer at paragraph 2 mentioning
    'question-and-answer session' is REJECTED by cross-validation because the next 5 paragraphs
    are presentation remarks, correctly delaying split until real Q&A begins.
    """
    paragraphs = [
        {"para_no": 1, "text": "Good afternoon, my name is Operator and I will be your conference facilitator today."},
        # Paragraph 2 contains forward-looking disclaimer mentioning 'question-and-answer session'
        {"para_no": 2, "text": "After management introduction, there will be an opportunity for a question-and-answer session."},
        {"para_no": 3, "text": "Here is Chief Executive Officer Tim Cook for opening remarks."},
        {"para_no": 4, "text": "Thank you, and welcome everyone. We had a record-breaking quarter with total revenue up 12%."},
        {"para_no": 5, "text": "Services revenue reached $15 billion, driven by strength in App Store and cloud subscriptions."},
        {"para_no": 6, "text": "Gross margins were 38.5%, coming at the top end of our guidance range."},
        {"para_no": 7, "text": "Now I will turn the call over to our CFO Luca Maestri for detailed financial results."},
        # Real Q&A starts here at paragraph 8
        {"para_no": 8, "text": "We will now take our first question. Operator, please open the line."},
        {"para_no": 9, "text": "Jim Suva - Analyst: Thanks for taking my question. Can you talk about iPhone demand in China?"},
        {"para_no": 10, "text": "Tim Cook: Demand in Greater China was exceptionally strong throughout the quarter."},
        {"para_no": 11, "text": "Katy Huberty - Analyst: Follow-up on gross margins, what impact did FX have?"},
        {"para_no": 12, "text": "Luca Maestri: FX was a 100 basis point headwind."}
    ]

    result = split_transcript_sections(paragraphs)
    # Paragraph 2 should be rejected. Real Q&A starts at paragraph 7 (0-indexed index 7 = para_no 8)
    assert result["split_index"] == 7
    assert len(result["presentation"]) == 7
    assert len(result["qa"]) == 5
    assert result["presentation"][1][0] == 2  # Paragraph 2 remains in presentation!

def test_operator_fallback_and_position_safeguard():
    """
    Test lone operator fallback respects the >= 40% position safeguard and validation layer.
    """
    paragraphs = [
        {"para_no": 1, "text": "Executive introducing call."},
        {"para_no": 2, "text": "Operator introducing speakers list."},  # Early operator at index 1 (10% of call)
        {"para_no": 3, "text": "Financial overview by CFO."},
        {"para_no": 4, "text": "Operating highlights by CEO."},
        {"para_no": 5, "text": "Outlook for full year."},
        {"para_no": 6, "text": "Operator: We will now take questions."}, # Operator at index 5 (50% of call)
        {"para_no": 7, "text": "Analyst: What is your capital allocation plan?"},
        {"para_no": 8, "text": "CEO: We prioritize R&D and dividends."},
        {"para_no": 9, "text": "Analyst: Follow-up question on debt levels?"},
        {"para_no": 10, "text": "CFO: Debt levels remain conservative."}
    ]

    result = split_transcript_sections(paragraphs)
    assert "operator_fallback" in result["method_used"]
    assert result["split_index"] == 5
    assert len(result["presentation"]) == 5
    assert len(result["qa"]) == 5

def test_turn_density_fallback_no_marker():
    """
    (b) Test fallback triggers when no marker exists in paragraph text.
    """
    paragraphs = [
        {"para_no": 1, "text": "Welcome to our corporate presentation."},
        {"para_no": 2, "text": "Net income grew significantly this quarter."},
        {"para_no": 3, "text": "Cash flow from operations reached record levels."},
        {"para_no": 4, "text": "John Smith - Analyst: Can you provide more detail on gross margins?"},
        {"para_no": 5, "text": "CFO: Margins expanded by 200 basis points."},
        {"para_no": 6, "text": "Katy Huberty - Analyst: Follow-up question on guidance?"},
        {"para_no": 7, "text": "CEO: Guidance reflects current market conditions."}
    ]

    result = split_transcript_sections(paragraphs)
    assert "turn_density_fallback" in result["method_used"]
    assert result["split_index"] == 3
    assert len(result["presentation"]) == 3
    assert len(result["qa"]) == 4

def test_sentence_tokenizer_junk_filtering():
    """
    (c) Test sentence tokenizer filters junk lines under 5 chars and pure-numeric formatting.
    """
    assert is_junk_sentence("Hi") is True  # Under 5 chars
    assert is_junk_sentence("12345 67890") is True  # Pure numbers
    assert is_junk_sentence("1. 2. 3. 4. 5.") is True  # Pure bullet formatting
    assert is_junk_sentence("   ") is True

    valid = "Apple reported record quarterly revenue of $75.9 billion."
    assert is_junk_sentence(valid) is False

    paras = [(1, "Hi\n1. 2. 3.\nApple reported record quarterly revenue of $75.9 billion.")]
    tokenized = tokenize_section_sentences(paras)
    assert len(tokenized) == 1
    assert tokenized[0]["sentence_text"] == valid

def test_oversized_paragraph_disclaimer_prevention():
    """
    Test that a forward-looking disclaimer paragraph followed by an oversized prepared remarks
    paragraph containing embedded analyst tags (simulating the INTC bug) is REJECTED by both
    forward-looking exclusion and the granularity-robust lookahead validator.
    """
    paragraphs = [
        {"para_no": 1, "text": "Names of executives: Tim Cook, Luca Maestri."},
        # Paragraph 2 contains the disclaimer phrase "followed by Q&A"
        {"para_no": 2, "text": "In a moment, we will hear brief remarks from Bob, followed by Q&A."},
        # Paragraph 3 is a massive merged block (prepared remarks) with no Q&A at the start,
        # but contains analyst names/questions at the very end (simulating consolidated rows)
        {"para_no": 3, "text": (
            "Thanks Mark. Our revenue grew 12% in the quarter. We saw strength in all divisions, "
            "especially mobile chips and memory storage. CapEx is expected to be flat. We are very proud of our team. "
            "This is some filler prepared remarks text that is long and represents consolidated prepared remarks. " * 10 +
            " Let's go to Harlan Sur - Analyst: Can you comment on 10nm?"
        )},
        {"para_no": 4, "text": "Bob Swan: Yes, 10nm is on track."},
        {"para_no": 5, "text": "Timothy Michael Arcuri - Analyst: What about gross margins?"},
        {"para_no": 6, "text": "CFO: Gross margins will remain stable."}
    ]

    result = split_transcript_sections(paragraphs)
    # Paragraph 2 must be rejected. The split should not occur at paragraph 2 (index 1).
    # Since paragraph 3 has prepared remarks, the split point should be at paragraph 5 (index 4).
    assert result["split_index"] == 4
    assert result["presentation"][1][0] == 2  # Paragraph 2 (disclaimer) remains in presentation
    assert result["presentation"][2][0] == 3  # Paragraph 3 (prepared remarks) remains in presentation

