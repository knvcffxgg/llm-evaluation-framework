
import re
from collections import Counter


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "to", "of", "and", "or", "in", "on", "for", "with",
    "by", "as", "at", "from", "that", "this", "it", "its", "can",
    "could", "should", "would", "their", "they", "them", "these",
    "those", "such", "than", "then", "into", "through", "using"
}


# Each group represents alternative wording for the same concept.
# Add new groups here as the benchmark expands.
CONCEPT_ALIASES = {
    "vector embeddings": [
        "vector embeddings",
        "numerical embeddings",
        "embedding vectors",
        "vector representations",
        "numerical vector representations"
    ],
    "similarity searches": [
        "similarity searches",
        "similarity search",
        "nearest neighbor search",
        "nearest-neighbor search",
        "nearest neighbors",
        "vector search",
        "semantic search"
    ],
    "semantically related information": [
        "semantically related information",
        "semantically similar information",
        "related information",
        "similar meaning",
        "similar content",
        "contextually related information"
    ],
    "retrieval augmented generation": [
        "retrieval augmented generation",
        "retrieval-augmented generation",
        "rag"
    ],
    "fine tuning": [
        "fine tuning",
        "fine-tuning",
        "model fine tuning",
        "additional training",
        "parameter updates",
        "updating model parameters"
    ],
    "prompt injection": [
        "prompt injection",
        "malicious instructions",
        "instruction manipulation",
        "manipulating model instructions",
        "adversarial prompts"
    ],
    "artificial intelligence": [
        "artificial intelligence",
        "machine intelligence",
        "intelligent computer systems",
        "human intelligence simulation"
    ]
}


def tokenize(text: str) -> list[str]:
    """Normalize text and split it into lowercase tokens."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def normalize_phrase(text: str) -> str:
    """Normalize a phrase for consistent matching."""
    return " ".join(tokenize(text))


def contains_phrase(text: str, phrase: str) -> bool:
    """Check whether a normalized phrase occurs in normalized text."""
    normalized_text = normalize_phrase(text)
    normalized_phrase = normalize_phrase(phrase)

    if not normalized_phrase:
        return False

    pattern = (
        r"(?<!\w)"
        + re.escape(normalized_phrase)
        + r"(?!\w)"
    )

    return re.search(pattern, normalized_text) is not None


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

    expected_counts = Counter(expected_tokens)
    actual_counts = Counter(actual_tokens)

    common = sum(
        min(count, actual_counts.get(token, 0))
        for token, count in expected_counts.items()
    )

    precision = common / len(actual_tokens)
    recall = common / len(expected_tokens)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4)
    }


def calculate_keyword_coverage(
    actual: str,
    required_keywords: list[str]
) -> float:
    """
    Measure required concept coverage.

    Each required keyword counts once. Exact phrases and
    configured alternative phrases are accepted.
    """

    if not required_keywords:
        return 1.0

    matches = 0
    valid_keywords = 0

    for keyword in required_keywords:

        keyword = keyword.strip()

        if not keyword:
            continue

        valid_keywords += 1

        # Always accept the original required phrase.
        accepted_phrases = [keyword]

        # Add configured alternatives for this concept.
        normalized_keyword = normalize_phrase(keyword)

        for concept, aliases in CONCEPT_ALIASES.items():
            if normalize_phrase(concept) == normalized_keyword:
                accepted_phrases.extend(aliases)
                break

        # Count the concept once if any accepted phrase appears.
        if any(
            contains_phrase(actual, phrase)
            for phrase in accepted_phrases
        ):
            matches += 1

    if valid_keywords == 0:
        return 1.0

    return round(matches / valid_keywords, 4)


def calculate_completeness(
    expected: str,
    actual: str
) -> float:
    """
    Estimate reference-term coverage.

    This is a lexical coverage metric, not a factual
    or semantic completeness measurement.
    """

    expected_tokens = {
        token for token in tokenize(expected)
        if token not in STOPWORDS
    }

    actual_tokens = set(tokenize(actual))

    if not expected_tokens or not actual_tokens:
        return 0.0

    matched_tokens = expected_tokens.intersection(actual_tokens)

    coverage = len(matched_tokens) / len(expected_tokens)

    return round(coverage, 4)
