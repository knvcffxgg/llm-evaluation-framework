

import pytest

from app.evaluation.engine import evaluate_response
from app.evaluation.scoring import calculate_overall_score


@pytest.fixture
def test_case():
    return {
        "id": "TC001",
        "category": "technical",
        "prompt": "What is AI?",
        "expected_answer": (
            "Artificial intelligence allows computer "
            "systems to perform tasks requiring human "
            "intelligence, learning, and reasoning."
        ),
        "required_keywords": [
            "computer systems",
            "human intelligence",
            "learning",
            "reasoning"
        ]
    }


def test_perfect_response(test_case, monkeypatch):
    monkeypatch.setattr(
        "app.evaluation.engine.generate_embedding",
        lambda text: [1.0, 0.0]
    )

    result = evaluate_response(
        test_case,
        test_case["expected_answer"]
    )

    assert result["overall_score"] == 100.0
    assert result["status"] == "PASS"


def test_empty_response(test_case):
    result = evaluate_response(test_case, "")

    assert result["overall_score"] == 0.0
    assert result["status"] == "FAIL"


def test_incomplete_response(test_case, monkeypatch):
    monkeypatch.setattr(
        "app.evaluation.engine.generate_embedding",
        lambda text: [1.0, 0.0]
    )

    result = evaluate_response(test_case, "AI")

    assert result["overall_score"] < 75
    assert result["status"] == "FAIL"


def test_semantic_similarity_is_recorded(
    test_case,
    monkeypatch
):
    monkeypatch.setattr(
        "app.evaluation.engine.generate_embedding",
        lambda text: [1.0, 0.0]
    )

    result = evaluate_response(
        test_case,
        "Artificial intelligence enables computers to learn."
    )

    assert "semantic_similarity" in result["metrics"]
    assert result["metrics"]["semantic_similarity"] == 1.0


def test_semantic_similarity_affects_score(
    test_case,
    monkeypatch
):
    response = "Artificial intelligence enables computers to learn."

    embeddings = {
        test_case["expected_answer"]: [1.0, 0.0],
        response: [1.0, 0.0]
    }

    monkeypatch.setattr(
        "app.evaluation.engine.generate_embedding",
        lambda text: embeddings[text]
    )

    similar_result = evaluate_response(test_case, response)

    embeddings[response] = [0.0, 1.0]

    different_result = evaluate_response(test_case, response)

    assert (
        similar_result["overall_score"]
        > different_result["overall_score"]
    )


def test_score_weights_total_100():
    metrics = {
        "semantic_similarity": 1.0,
        "keyword_coverage": 1.0,
        "token_f1": 1.0,
        "completeness": 1.0
    }

    assert calculate_overall_score(metrics) == 100.0
