
def calculate_overall_score(metrics: dict) -> float:
    """Calculate weighted evaluation score."""

    score = (
        metrics["token_f1"] * 0.50
        + metrics["keyword_coverage"] * 0.35
        + metrics["completeness"] * 0.15
    )

    return round(score * 100, 2)


def determine_status(score: float) -> str:
    """Determine whether an evaluation passes."""

    if score >= 75:
        return "PASS"

    return "FAIL"
