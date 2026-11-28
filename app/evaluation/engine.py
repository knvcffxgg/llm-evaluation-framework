
from app.evaluation.metrics import (
    calculate_token_metrics,
    calculate_keyword_coverage,
    calculate_completeness
)

from app.evaluation.scoring import (
    calculate_overall_score,
    determine_status
)


def evaluate_response(
    test_case: dict,
    actual_response: str
) -> dict:
    """Evaluate an AI-generated response."""

    expected = test_case["expected_answer"]
    required_keywords = test_case.get(
        "required_keywords", []
    )

    token_metrics = calculate_token_metrics(
        expected,
        actual_response
    )

    keyword_coverage = calculate_keyword_coverage(
        actual_response,
        required_keywords
    )

    completeness = calculate_completeness(
        actual_response
    )

    metrics = {
        "token_precision": token_metrics["precision"],
        "token_recall": token_metrics["recall"],
        "token_f1": token_metrics["f1"],
        "keyword_coverage": keyword_coverage,
        "completeness": completeness
    }

    overall_score = calculate_overall_score({
        "token_f1": token_metrics["f1"],
        "keyword_coverage": keyword_coverage,
        "completeness": completeness
    })

    return {
        "test_id": test_case["id"],
        "category": test_case["category"],
        "prompt": test_case["prompt"],
        "actual_response": actual_response,
        "metrics": metrics,
        "overall_score": overall_score,
        "status": determine_status(overall_score)
    }
