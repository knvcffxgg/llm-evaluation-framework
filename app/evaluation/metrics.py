
import re


def tokenize(text: str) -> list[str]:
    """Normalize text and split it into tokens."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def calculate_token_metrics(
    expected: str,
    actual: str
) -> dict:
    """Calculate token precision, recall, and F1."""

    expected_tokens = tokenize(expected)
    actual_tokens = tokenize(actual)

    if not expected_tokens or not actual_tokens:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0
        }

    expected_counts = {}
    actual_counts = {}

    for token in expected_tokens:
        expected_counts[token] = expected_counts.get(token, 0) + 1

    for token in actual_tokens:
        actual_counts[token] = actual_counts.get(token, 0) + 1

    common = sum(
        min(count, actual_counts.get(token, 0))
        for token, count in expected_counts.items()
    )

    precision = common / len(actual_tokens)
    recall = common / len(expected_tokens)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4)
    }


def calculate_keyword_coverage(
    actual: str,
    required_keywords: list[str]
) -> float:
    """Measure required keyword coverage."""

    if not required_keywords:
        return 1.0

    actual_normalized = actual.lower()

    matches = sum(
        1 for keyword in required_keywords
        if keyword.lower() in actual_normalized
    )

    return round(matches / len(required_keywords), 4)


def calculate_completeness(actual: str) -> float:
    """Basic response completeness check."""

    words = tokenize(actual)

    if not words:
        return 0.0

    if len(words) < 5:
        return 0.25

    if len(words) < 10:
        return 0.50

    return 1.0
