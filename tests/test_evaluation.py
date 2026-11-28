

from app.evaluation.engine import evaluate_response


def test_perfect_response():
    test_case = {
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

    response = (
        "Artificial intelligence allows computer "
        "systems to perform tasks requiring human "
        "intelligence, learning, and reasoning."
    )

    result = evaluate_response(test_case, response)

    assert result["overall_score"] == 100.0
    assert result["status"] == "PASS"


def test_empty_response():
    test_case = {
        "id": "TC002",
        "category": "technical",
        "prompt": "What is AI?",
        "expected_answer": "Artificial intelligence is a technology.",
        "required_keywords": ["artificial intelligence"]
    }

    result = evaluate_response(test_case, "")

    assert result["overall_score"] == 0.0
    assert result["status"] == "FAIL"


def test_incomplete_response():
    test_case = {
        "id": "TC003",
        "category": "technical",
        "prompt": "What is AI?",
        "expected_answer": "Artificial intelligence enables machines to learn.",
        "required_keywords": ["machines", "learn"]
    }

    result = evaluate_response(test_case, "AI")

    assert result["status"] == "FAIL"
