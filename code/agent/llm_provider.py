"""Provider-agnostic LLM interface, usage tracking, and error hierarchy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class LLMError(Exception):
    """Base error raised by LLM providers."""


class LLMAuthError(LLMError):
    """Raised when an API key or authentication configuration is missing/invalid."""


class LLMRateLimitError(LLMError):
    """Raised when provider quota or rate limits are exceeded after retries."""


class LLMTimeoutError(LLMError):
    """Raised when a provider request times out after retries."""


class LLMInvalidResponseError(LLMError):
    """Raised when the provider returns an empty or unparseable response."""


@dataclass(frozen=True)
class LLMToolSpec:
    """Provider-neutral function-calling tool specification."""

    name: str
    description: str
    parameters_json_schema: dict[str, Any]


@dataclass(frozen=True)
class LLMToolCall:
    """Normalized tool invocation requested by the model."""

    name: str
    arguments: dict[str, Any]
    call_id: str | None = None


@dataclass(frozen=True)
class LLMToolResult:
    """Normalized tool execution output returned to the model."""

    name: str
    response: dict[str, Any]
    call_id: str | None = None


@dataclass
class LLMMessage:
    """Provider-neutral conversation turn."""

    role: str  # system | user | assistant | tool
    text: str | None = None
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    tool_results: list[LLMToolResult] = field(default_factory=list)
    raw_content: Any = None


@dataclass(frozen=True)
class LLMUsage:
    """Token counts and timing metadata for a single model call."""

    model: str
    provider: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    thoughts_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float = 0.0
    estimated_cost_usd: float | None = None


@dataclass
class LLMResponse:
    """Normalized response from a provider generate or inspect_media call."""

    text: str | None
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    usage: LLMUsage | None = None
    raw_content: Any = None
    parsed: Any = None
    finish_reason: str | None = None


# Verified reference pricing per 1M tokens (USD) for cost estimation.
# gemini-3.8-flash introductory API pricing through 2026-12-31: $0.75/1M input,
# $3.75/1M output (including thinking tokens); standard rate from 2027-01-01: $1.50/$7.50.
# Returns None (pricing unknown) for unrecognized models rather than guessing.
DEFAULT_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
}


def estimate_cost_usd(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    pricing_table: dict[str, tuple[float, float]] | None = None,
) -> float | None:
    """Estimate USD cost for a single call when token counts and model rates exist."""
    if input_tokens is None or output_tokens is None:
        return None
    table = pricing_table or DEFAULT_MODEL_PRICING_PER_1M
    normalized = model.lower().removeprefix("models/")
    rates = table.get(normalized)
    if rates is None:
        for prefix, pair in table.items():
            if normalized.startswith(prefix):
                rates = pair
                break
    if rates is None:
        return None
    in_rate, out_rate = rates
    cost = (input_tokens / 1_000_000.0) * in_rate + (
        output_tokens / 1_000_000.0
    ) * out_rate
    return round(cost, 8)


class LLMProvider(ABC):
    """Abstract interface isolating agent logic from specific LLM SDKs."""

    provider_name: str = "abstract"
    model_name: str = ""

    @abstractmethod
    def generate(
        self,
        messages: list[LLMMessage],
        *,
        system_instruction: str | None = None,
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        """Run one model completion turn with optional tools or structured schema."""

    @abstractmethod
    def inspect_media(
        self,
        prompt: str,
        media_paths: list[Path],
        *,
        system_instruction: str | None = None,
        model_override: str | None = None,
    ) -> LLMResponse:
        """Inspect one or more local image/video files with a multimodal prompt."""
