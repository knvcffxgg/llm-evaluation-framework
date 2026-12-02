
from app.evaluation.metrics import (
    calculate_token_metrics,
    calculate_keyword_coverage,
    calculate_completeness
)

from app.evaluation.scoring import (
    calculate_overall_score,
    determine_status
)

from app.models.ollama_client import (
    generate_embedding,
    cosine_similarity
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

    # Calculate traditional metrics
    token_metrics = calculate_token_metrics(
        expected,
        actual_response
    )

    keyword_coverage = calculate_keyword_coverage(
        actual_response,
        required_keywords
    )

    completeness = calculate_completeness(
        expected,
        actual_response
    )

    # Calculate semantic similarity
    if expected.strip() and actual_response.strip():
        expected_embedding = generate_embedding(expected)
        actual_embedding = generate_embedding(actual_response)

        semantic_similarity = cosine_similarity(
            expected_embedding,
            actual_embedding
        )

        # Keep the score within the 0-1 range
        semantic_similarity = max(
            0.0,
            min(1.0, semantic_similarity)
        )
    else:
        semantic_similarity = 0.0

    metrics = {
        "token_precision": token_metrics["precision"],
        "token_recall": token_metrics["recall"],
        "token_f1": token_metrics["f1"],
        "keyword_coverage": keyword_coverage,
        "completeness": completeness,
        "semantic_similarity": round(
            semantic_similarity, 4
        )
    }

    overall_score = calculate_overall_score(metrics)

    return {
        "test_id": test_case["id"],
        "category": test_case["category"],
        "prompt": test_case["prompt"],
        "expected_answer": expected,
        "actual_response": actual_response,
        "metrics": metrics,
        "overall_score": overall_score,
        "status": determine_status(overall_score)
    }
