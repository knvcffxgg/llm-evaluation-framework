
import json
import csv
from pathlib import Path
from datetime import datetime, timezone

from app.evaluation.engine import evaluate_response
from app.evaluation.llm_judge import judge_response
from app.models.ollama_client import generate_response


BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "datasets" / "test_cases.json"
REPORT_DIR = BASE_DIR / "reports"

# Combined score weights
METRIC_WEIGHT = 0.60
JUDGE_WEIGHT = 0.40
PASS_THRESHOLD = 75


def load_test_cases():
    with open(DATASET_PATH, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def run_evaluation():

    REPORT_DIR.mkdir(exist_ok=True)

    test_cases = load_test_cases()
    results = []

    print("\nStarting Combined LLM Evaluation")
    print("=" * 55)

    for test_case in test_cases:

        print(f"\nEvaluating {test_case['id']}...")

        # Step 1: Generate response
        model_result = generate_response(test_case["prompt"])
        actual_response = model_result["response"]

        # Step 2: Run traditional metric evaluation
        result = evaluate_response(
            test_case,
            actual_response
        )

        metric_score = result["overall_score"]

        # Step 3: Run LLM judge
        try:
            judge_result = judge_response(
                question=test_case["prompt"],
                expected_answer=test_case["expected_answer"],
                actual_response=actual_response
            )

            judge_score = judge_result["average_score"]

            # Normalize judge score from 0-10 to 0-100
            normalized_judge_score = judge_score * 10

            # Step 4: Calculate combined score
            combined_score = round(
                (metric_score * METRIC_WEIGHT)
                + (normalized_judge_score * JUDGE_WEIGHT),
                2
            )

            # Human review takes priority over PASS/FAIL
            needs_review = judge_result.get("needs_review", False)

            if needs_review:
                combined_status = "REVIEW"
            elif combined_score >= PASS_THRESHOLD:
                combined_status = "PASS"
            else:
                combined_status = "FAIL"

            result["judge"] = judge_result
            result["judge_score"] = judge_score
            result["combined_score"] = combined_score
            result["combined_status"] = combined_status

            print(
                f"Metric: {metric_score}/100 | "
                f"Judge: {judge_score}/10 | "
                f"Combined: {combined_score}/100 | "
                f"Status: {combined_status}"
            )

        except Exception as error:

            # Preserve metric results if judge evaluation fails
            result["judge"] = None
            result["judge_score"] = None
            result["combined_score"] = None
            result["combined_status"] = "JUDGE_ERROR"
            result["judge_error"] = str(error)

            print(f"LLM Judge error: {error}")

        # Step 5: Attach model performance metrics
        result["model"] = model_result["model"]
        result["latency_ms"] = model_result["latency_ms"]
        result["input_tokens"] = model_result["input_tokens"]
        result["output_tokens"] = model_result["output_tokens"]
        result["total_tokens"] = model_result["total_tokens"]

        results.append(result)

    # Step 6: Aggregate results
    total_tests = len(results)

    passed = sum(
        1 for r in results
        if r["combined_status"] == "PASS"
    )

    failed = sum(
        1 for r in results
        if r["combined_status"] == "FAIL"
    )

    review_count = sum(
        1 for r in results
        if r["combined_status"] == "REVIEW"
    )

    judge_errors = sum(
        1 for r in results
        if r["combined_status"] == "JUDGE_ERROR"
    )

    successful_judgments = [
        r for r in results
        if r["combined_score"] is not None
    ]

    average_metric_score = (
        sum(r["overall_score"] for r in results) / total_tests
        if total_tests else 0
    )

    average_judge_score = (
        sum(r["judge_score"] for r in successful_judgments)
        / len(successful_judgments)
        if successful_judgments else 0
    )

    average_combined_score = (
        sum(r["combined_score"] for r in successful_judgments)
        / len(successful_judgments)
        if successful_judgments else 0
    )

    average_latency = (
        sum(r["latency_ms"] for r in results) / total_tests
        if total_tests else 0
    )

    total_tokens = sum(
        r["total_tokens"] for r in results
    )

    summary = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": "local_ollama_combined",
        "model": results[0]["model"] if results else None,
        "judge_model": "qwen2.5:7b",
        "metric_weight": METRIC_WEIGHT,
        "judge_weight": JUDGE_WEIGHT,
        "pass_threshold": PASS_THRESHOLD,
        "total_tests": total_tests,
        "passed": passed,
        "failed": failed,
        "review_count": review_count,
        "judge_errors": judge_errors,
        "pass_rate_percent": round(
            passed / total_tests * 100, 2
        ) if total_tests else 0,
        "average_metric_score": round(average_metric_score, 2),
        "average_judge_score": round(average_judge_score, 2),
        "average_combined_score": round(
            average_combined_score, 2
        ),
        "average_latency_ms": round(average_latency, 2),
        "total_tokens": total_tokens,
        "results": results
    }

    # Step 7: Export JSON report
    json_path = REPORT_DIR / "evaluation_report.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # Step 8: Export CSV report
    csv_path = REPORT_DIR / "evaluation_report.csv"

    fields = [
        "test_id",
        "category",
        "model",
        "overall_score",
        "metric_status",
        "judge_score",
        "judge_recommendation",
        "needs_review",
        "quality_flags",
        "judge_reasoning",
        "combined_score",
        "combined_status",
        "accuracy",
        "relevance",
        "clarity",
        "completeness",
        "hallucination",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "judge_error"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for result in results:

            judge = result.get("judge") or {}

            writer.writerow({
                "test_id": result["test_id"],
                "category": result["category"],
                "model": result["model"],
                "overall_score": result["overall_score"],
                "metric_status": result["status"],
                "judge_score": result["judge_score"],
                "judge_recommendation": judge.get("recommendation"),
                "needs_review": judge.get("needs_review"),
                "quality_flags": "; ".join(
                    judge.get("quality_flags", [])
                ),
                "judge_reasoning": judge.get("reasoning"),
                "combined_score": result["combined_score"],
                "combined_status": result["combined_status"],
                "accuracy": judge.get("accuracy"),
                "relevance": judge.get("relevance"),
                "clarity": judge.get("clarity"),
                "completeness": judge.get("completeness"),
                "hallucination": judge.get("hallucination"),
                "latency_ms": result["latency_ms"],
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "total_tokens": result["total_tokens"],
                "judge_error": result.get("judge_error")
            })

    # Step 9: Print final summary
    print("\n" + "=" * 55)
    print("COMBINED EVALUATION SUMMARY")
    print("=" * 55)

    print(f"Model: {summary['model']}")
    print(f"Judge model: {summary['judge_model']}")
    print(f"Total tests: {total_tests}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Needs review: {review_count}")
    print(f"Judge errors: {judge_errors}")
    print(f"Pass rate: {summary['pass_rate_percent']}%")

    print("\nAVERAGE SCORES")
    print("-" * 35)
    print(f"Metric score: {summary['average_metric_score']}/100")
    print(f"Judge score: {summary['average_judge_score']}/10")
    print(f"Combined score: {summary['average_combined_score']}/100")

    print("\nPERFORMANCE")
    print("-" * 35)
    print(f"Average latency: {summary['average_latency_ms']} ms")
    print(f"Total tokens: {total_tokens}")

    print("\nReports generated:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    run_evaluation()
