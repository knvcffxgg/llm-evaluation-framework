
import os
import time
import math
import httpx

from dotenv import load_dotenv
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

EMBEDDING_MODEL = "nomic-embed-text"

# Consistent generation settings
TEMPERATURE = 0
TOP_P = 0.9
NUM_PREDICT = 400
SEED = 42


def generate_response(prompt: str) -> dict:
    """Generate a concise, technically accurate response using Ollama."""

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    evaluation_prompt = f"""
You are a knowledgeable technical assistant.

Answer the user's question accurately and directly.

Instructions:
- Begin with a clear definition or direct answer.
- Include the essential technical concepts needed to answer correctly.
- Use standard terminology from artificial intelligence and software engineering.
- Keep simple questions to 2-4 sentences.
- For comparison questions, explain the important differences.
- Do not add unrelated background information.
- Do not invent facts, capabilities, or examples.
- Do not confuse related but distinct technical concepts.
- Prioritize correctness and completeness over verbosity.

User question:
{prompt}

Answer:
""".strip()

    start_time = time.perf_counter()

    try:
        response = httpx.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": MODEL,
                "prompt": evaluation_prompt,
                "stream": False,
                "options": {
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "num_predict": NUM_PREDICT,
                    "seed": SEED
                }
            },
            timeout=300.0
        )

        response.raise_for_status()
        data = response.json()

    except httpx.ConnectError as exc:
        raise RuntimeError(
            "Cannot connect to Ollama. Make sure Ollama is running."
        ) from exc

    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"Ollama returned HTTP {exc.response.status_code}: "
            f"{exc.response.text}"
        ) from exc

    latency_ms = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    return {
        "model": data.get("model", MODEL),
        "response": data.get("response", ""),
        "latency_ms": latency_ms,
        "input_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "total_tokens": (
            data.get("prompt_eval_count", 0)
            + data.get("eval_count", 0)
        ),
        "total_duration_ms": round(
            data.get("total_duration", 0) / 1_000_000, 2
        ),
        "temperature": TEMPERATURE,
        "seed": SEED,
        "done_reason": data.get("done_reason"),
        "truncated": data.get("done_reason") == "length"
    }


def generate_embedding(text: str) -> list[float]:
    """Generate a semantic embedding using Ollama."""

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    try:
        response = httpx.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={
                "model": EMBEDDING_MODEL,
                "prompt": text
            },
            timeout=120.0
        )

        response.raise_for_status()
        data = response.json()

        embedding = data.get("embedding")

        if not embedding:
            raise RuntimeError(
                "Ollama returned an empty embedding."
            )

        return embedding

    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"Embedding generation failed: {exc}"
        ) from exc


def cosine_similarity(
    embedding_a: list[float],
    embedding_b: list[float]
) -> float:
    """Calculate cosine similarity between two embeddings."""

    if len(embedding_a) != len(embedding_b):
        raise ValueError("Embedding dimensions must match.")

    dot_product = sum(
        a * b for a, b in zip(embedding_a, embedding_b)
    )

    magnitude_a = math.sqrt(
        sum(a * a for a in embedding_a)
    )

    magnitude_b = math.sqrt(
        sum(b * b for b in embedding_b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)
