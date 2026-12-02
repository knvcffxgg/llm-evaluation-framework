import requests
from unittest.mock import patch

from app.evaluation.llm_judge import judge_response


def mock_ollama_response(score, reasoning):
    return {
        "response": (
            '{"accuracy": 9, "relevance": 9, "clarity": 9, '
            f'"completeness": 9, "hallucination": {score}, '
            f'"reasoning": "{reasoning}"'
            "}"
        )
    }


@patch("app.evaluation.llm_judge.requests.post")
def test_judge_flags_contradictory_hallucination_score(mock_post):
    mock_response = mock_ollama_response(
        0,
        "The response contains no unsupported claims."
    )

    mock_post.return_value.json.return_value = mock_response
    mock_post.return_value.raise_for_status.return_value = None

    result = judge_response(
        "What is RAG?",
        "RAG retrieves relevant information before generating an answer.",
        "RAG retrieves relevant information before generating an answer."
    )

    assert result["needs_review"] is True
    assert "hallucination_score_conflict" in result["quality_flags"]


@patch("app.evaluation.llm_judge.requests.post")
def test_judge_accepts_consistent_hallucination_score(mock_post):
    mock_response = mock_ollama_response(
        10,
        "The response contains no unsupported claims."
    )

    mock_post.return_value.json.return_value = mock_response
    mock_post.return_value.raise_for_status.return_value = None

    result = judge_response(
        "What is RAG?",
        "RAG retrieves relevant information before generating an answer.",
        "RAG retrieves relevant information before generating an answer."
    )

    assert result["needs_review"] is False
    assert "hallucination_score_conflict" not in result["quality_flags"]