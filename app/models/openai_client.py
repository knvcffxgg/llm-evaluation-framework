import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# Load environment variables from project root
BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def get_client():
    """Initialize the OpenAI client."""

    if not API_KEY or API_KEY == "your_actual_api_key":
        raise ValueError(
            "OpenAI API key missing. Check your project .env file."
        )

    return OpenAI(api_key=API_KEY)


def generate_response(prompt: str) -> dict:
    """Generate an AI response and capture performance metrics."""

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_client()

    start_time = time.perf_counter()

    response = client.responses.create(
        model=MODEL,
        input=prompt
    )

    latency_ms = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    usage = response.usage

    return {
        "model": MODEL,
        "response": response.output_text,
        "latency_ms": latency_ms,
        "input_tokens": usage.input_tokens if usage else 0,
        "output_tokens": usage.output_tokens if usage else 0,
        "total_tokens": usage.total_tokens if usage else 0,
        "response_id": response.id
    }
