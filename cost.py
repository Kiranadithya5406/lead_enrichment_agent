"""Token/cost accounting. Prices are USD per 1M tokens; override via env if your model isn't listed."""
from __future__ import annotations

import os

from .models import Usage

# (input, output). Verify against your provider's pricing page; these are estimates.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    env_in, env_out = os.getenv("LLM_PRICE_INPUT_PER_MTOK"), os.getenv("LLM_PRICE_OUTPUT_PER_MTOK")
    if env_in and env_out:
        p_in, p_out = float(env_in), float(env_out)
    else:
        p_in, p_out = PRICES.get(model, (0.0, 0.0))  # unknown/local models (e.g. Ollama) -> 0
    return round((input_tokens * p_in + output_tokens * p_out) / 1_000_000, 6)


def make_usage(model: str, input_tokens: int, output_tokens: int) -> Usage:
    return Usage(
        llm_calls=1,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=estimate_cost(model, input_tokens, output_tokens),
    )
