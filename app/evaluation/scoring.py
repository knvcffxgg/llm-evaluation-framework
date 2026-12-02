
def calculate_overall_score(metrics: dict) -> float:
    """Calculate weighted evaluation score."""

    weights = {
        "semantic_similarity": 0.40,
        "keyword_coverage": 0.25,
        "token_f1": 0.15,
        "completeness": 0.20
    }

    score = sum(
        metrics.get(metric, 0.0) * weight
        for metric, weight in weights.items()
    )

    return round(max(0.0, min(score, 1.0)) * 100, 2)


def determine_status(score: float) -> str:
    """Determine whether an evaluation passes."""

    return "PASS" if score >= 75 else "FAIL"
