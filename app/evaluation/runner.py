import json
import csv
from pathlib import Path
from datetime import datetime, timezone

from app.evaluation.engine import evaluate_response


# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "datasets" / "test_cases.json"
REPORT_DIR = BASE_DIR / "reports"


def load_test_cases():
    """Load benchmark questions from JSON."""

    with open(DATASET_PATH, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def run_evaluation():
    """Execute the complete evaluation benchmark."""

    REPORT_DIR.mkdir(exist_ok=True)

    test_cases = load_test_cases()
    results = []

    print("\nStarting LLM Evaluation Benchmark")
    print("=" * 45)

    for test_case in test_cases:

        # Deterministic fixture for pipeline validation.
        # Replace with actual model responses in a later stage.
        actual_response = test_case["expected_answer"]

        result = evaluate_response(
            test_case,
            actual_response
        )

        results.append(result)

        print(
            f'{result["test_id"]} | '
            f'{result["status"]} | '
            f'{result["overall_score"]}/100'
        )

    # Aggregate performance
    total_tests = len(results)

    passed = sum(
        1 for result in results
        if result["status"] == "PASS"
    )

    failed = total_tests - passed

    average_score = (
        sum(r["overall_score"] for r in results) / total_tests
        if total_tests else 0
    )

    summary = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": "deterministic_fixture",
        "total_tests": total_tests,
        "passed": passed,
        "failed": failed,
        "pass_rate_percent": round(
            passed / total_tests * 100, 2
        ) if total_tests else 0,
        "average_score": round(average_score, 2),
        "results": results
    }

    # Export JSON report
    json_path = REPORT_DIR / "evaluation_report.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # Export CSV report
    csv_path = REPORT_DIR / "evaluation_report.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "test_id",
                "category",
                "overall_score",
                "status",
                "token_f1",
                "keyword_coverage",
                "completeness"
            ]
        )

        writer.writeheader()

        for result in results:
            writer.writerow({
                "test_id": result["test_id"],
                "category": result["category"],
                "overall_score": result["overall_score"],
                "status": result["status"],
                "token_f1": result["metrics"]["token_f1"],
                "keyword_coverage": result["metrics"]["keyword_coverage"],
                "completeness": result["metrics"]["completeness"]
            })

    # Print final summary
    print("\n" + "=" * 45)
    print("EVALUATION SUMMARY")
    print("=" * 45)

    print(f"Total tests: {total_tests}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Pass rate: {summary['pass_rate_percent']}%")
    print(f"Average score: {summary['average_score']}/100")

    print("\nReports generated:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    run_evaluation()
