import pytest

from src.tools.enhanced_answer_extraction import CoffeeAnswerExtractor

RESULTS = [{"success": True, "result": {"min_price": 100.0, "max_price": 250.0}}]


@pytest.mark.parametrize("question, answer", [
    ("What was the coffee price range?", "150.0"),
    ("What was the average coffee price?", "175.0"),
    ("What was the highest coffee price?", "250.0"),
])
def test_reference_answer_does_not_change_what_is_extracted(question, answer):
    # The extractor used to return whichever reading was closest to the reference.
    for reference in ("", "350", "100", "250"):
        assert CoffeeAnswerExtractor().extract(RESULTS, question, reference) == answer
