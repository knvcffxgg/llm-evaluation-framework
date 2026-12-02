# Local LLM Evaluation Framework

A locally hosted Large Language Model (LLM) evaluation framework built with Python, Ollama, and semantic embeddings. This project evaluates AI-generated responses using traditional evaluation metrics and an LLM-as-a-Judge approach.

The goal is to measure response quality, identify weaknesses, and provide measurable insights into the reliability of LLM-powered applications without requiring paid API access.

## Project Overview

Large Language Models can produce responses that sound convincing but contain inaccurate, incomplete, or irrelevant information. This project explores how automated evaluation techniques can help identify these issues.

The framework generates responses using a locally hosted model, evaluates them against reference answers, and combines traditional evaluation metrics with an LLM-based quality assessment.

**Key capabilities:**

- Local LLM response generation using Ollama
- Semantic similarity evaluation using vector embeddings
- Keyword coverage and completeness analysis
- Token-level precision, recall, and F1 scoring
- LLM-as-a-Judge response evaluation
- Weighted combined scoring
- Automated PASS/FAIL evaluation
- JSON and CSV benchmark reporting
- Automated unit testing with pytest

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and evaluation logic |
| Ollama | Local LLM inference |
| Qwen 2.5 7B | Response generation and LLM judging |
| Nomic Embed Text | Semantic embedding generation |
| HTTPX | Communication with Ollama APIs |
| Pytest | Automated testing |
| JSON | Test datasets and evaluation reports |
| CSV | Exportable benchmark results |
| Git/GitHub | Version control |

The framework currently operates locally, without requiring paid OpenAI API access.

## System Architecture

The evaluation pipeline follows this workflow:

1. Load test cases from the evaluation dataset.
2. Send prompts to the locally hosted Qwen model.
3. Generate responses using Ollama.
4. Evaluate generated responses using traditional metrics.
5. Generate semantic embeddings using Nomic.
6. Compare generated responses against expected answers.
7. Send the question, expected answer, and generated response to the LLM judge.
8. Combine metric and judge scores.
9. Assign a final evaluation status.
10. Export results to JSON and CSV reports.

```text
                 Evaluation Dataset
                  test_cases.json
                         |
                         v
                 Evaluation Runner
                         |
                         v
                  Ollama / Qwen 2.5
                         |
                         v
                 Generated Response
                         |
             +-----------+-----------+
             |                       |
             v                       v
      Metric Evaluation          LLM Judge
             |                       |
      +------+------+          Quality Assessment
      |      |      |                  |
    Token  Keyword Semantic            |
    Scores Coverage Similarity         |
      |      |      |                  |
      +------+------+------------------+
                         |
                         v
                  Combined Scoring
                         |
                         v
                   PASS / FAIL
                         |
                         v
                 Evaluation Reports
                   JSON / CSV
```

## Evaluation Methodology

The framework combines traditional evaluation metrics with an LLM-based judge.

### 1. Traditional Evaluation Metrics

Each generated response is evaluated using four metrics.

| Metric | Weight | Purpose |
|---|---:|---|
| Semantic Similarity | 40% | Measures similarity between expected and generated responses using embeddings |
| Keyword Coverage | 25% | Measures whether required concepts and keywords appear |
| Token F1 | 15% | Balances token-level precision and recall |
| Completeness | 20% | Measures coverage of important reference-answer terms |

The weighted metric score is normalized to a 0–100 scale.

### 2. LLM-as-a-Judge

A second evaluation step uses an LLM to assess response quality.

The judge evaluates:

- Accuracy
- Relevance
- Clarity
- Completeness
- Hallucination risk

The judge produces numerical scores and written reasoning.

### 3. Combined Scoring

Traditional metrics and LLM judge scores are combined using the following weights:

| Evaluation Component | Weight |
|---|---:|
| Traditional Metrics | 60% |
| LLM Judge | 40% |

The combined score is calculated as:

```text
Combined Score =
(Metric Score × 0.60) +
(Judge Score × 10 × 0.40)
```

The current passing threshold is 75 out of 100.

Responses can receive PASS, FAIL, or REVIEW status depending on the combined score and review flags.

## Current Benchmark Results

**Latest recorded benchmark: December 2, 2026**

Model: `qwen2.5:7b`

Embedding model: `nomic-embed-text`

| Measurement | Result |
|---|---:|
| Total test cases | 5 |
| Average metric score | 58.85 / 100 |
| Average judge score | 7.84 / 10 |
| Average combined score | 66.67 / 100 |
| Average response latency | 4,135.55 ms |
| Total tokens processed | 1,261 |
| Passing tests | 0 |
| Pass rate | 0% |

### Test Case Coverage

The current benchmark includes five evaluation scenarios:

| Test ID | Category | Evaluation Focus |
|---|---|---|
| TC001 | General Knowledge | Artificial intelligence fundamentals |
| TC002 | Technical | Retrieval-Augmented Generation |
| TC003 | Security | Prompt injection |
| TC004 | Technical | Vector databases and semantic search |
| TC005 | Technical | RAG versus fine-tuning |

The benchmark results show that the framework can identify differences between semantic relevance, keyword coverage, and judge-based quality assessments.

The current results also demonstrate that technically accurate responses can receive relatively low traditional metric scores when their wording differs from the reference answer.

## Project Structure

```text
llm-evaluation-framework/
│
├── app/
│   ├── evaluation/
│   │   ├── engine.py
│   │   ├── llm_judge.py
│   │   ├── metrics.py
│   │   ├── runner.py
│   │   └── scoring.py
│   │
│   └── models/
│       ├── ollama_client.py
│       └── openai_client.py
│
├── datasets/
│   └── test_cases.json
│
├── reports/
│   ├── evaluation_report.json
│   └── evaluation_report.csv
│
├── tests/
│   ├── run_llm_judge_demo.py
│   ├── test_evaluation.py
│   └── test_judge_validation.py
│
├── .env
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.14 or compatible Python version
- Ollama
- Git
- Visual Studio Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/knvcffxgg/llm-evaluation-framework.git
cd llm-evaluation-framework
```

### 2. Install dependencies

If a `requirements.txt` file is present:

```bash
pip install -r requirements.txt
```

### 3. Install Ollama models

Pull the Qwen model:

```bash
ollama pull qwen2.5:7b
```

Pull the embedding model:

```bash
ollama pull nomic-embed-text
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_URL=http://localhost:11434
```

The `.env` file should remain local and must not be committed to GitHub.

### 5. Run the evaluation framework

From the project root:

```bash
python -m app.evaluation.runner
```

### 6. Run automated tests

```bash
python -m pytest -q
```

## Output Reports

After running an evaluation, the framework generates two reports in the `reports/` directory.

**JSON report**

`reports/evaluation_report.json`

Contains detailed evaluation results, including generated responses, individual metric scores, judge assessments, combined scores, and performance measurements.

**CSV report**

`reports/evaluation_report.csv`

Provides a tabular representation of evaluation results for analysis in spreadsheet applications.

## Current Limitations

This project is actively being developed. Current limitations include:

- The benchmark currently contains only five test cases.
- The LLM judge uses the same Qwen model as the response generator, so its assessment is not fully independent.
- Hallucination scoring and consistency checks need further refinement.
- Keyword matching can penalize semantically correct answers that use different terminology.
- Semantic similarity alone cannot establish factual correctness.
- Benchmark results can vary with model versions, hardware, and inference settings.

These limitations are part of the ongoing development and evaluation process.

## Future Development Roadmap

Planned improvements include:

- Expand the evaluation dataset with additional technical and security scenarios.
- Improve hallucination detection and judge-score validation.
- Introduce additional evaluation metrics.
- Compare different local LLM models.
- Evaluate retrieval quality and RAG pipeline performance.
- Add automated benchmark comparisons across model versions.
- Improve reporting and performance analytics.
- Explore independent judge models.

## Project Goals

This project demonstrates practical experience with:

- LLM application development
- Local model deployment and inference
- Semantic embeddings and similarity search
- Automated AI evaluation
- Prompt engineering
- Model quality assessment
- Python application architecture
- Testing and benchmark analysis

**Author:** Kevin Olsen

**GitHub:** https://github.com/knvcffxgg

**Repository:** https://github.com/knvcffxgg/llm-evaluation-framework
