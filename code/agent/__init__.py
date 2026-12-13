"""Phase 2 Gemini-powered tool-using marketing decision agent package."""

from .gemini_provider import (
    GeminiProvider,
    build_gemini_response_schema,
    create_llm_provider,
    strip_unsupported_schema_keywords,
)
from .llm_provider import (
    LLMAuthError,
    LLMError,
    LLMInvalidResponseError,
    LLMMessage,
    LLMProvider,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    LLMToolCall,
    LLMToolResult,
    LLMToolSpec,
    LLMUsage,
    estimate_cost_usd,
)
from .marketing_agent import MarketingDecisionAgent
from .media_inspector import MediaInspector
from .tool_registry import CaseToolRuntime, canonicalize_tool_signature
from .tracer import AgentCaseTrace, AgentTracer, ToolCallTrace
from .validator import PlanValidator, ValidationReport, build_safe_fallback

__all__ = [
    "AgentCaseTrace",
    "AgentTracer",
    "CaseToolRuntime",
    "GeminiProvider",
    "LLMAuthError",
    "LLMError",
    "LLMInvalidResponseError",
    "LLMMessage",
    "LLMProvider",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMTimeoutError",
    "LLMToolCall",
    "LLMToolResult",
    "LLMToolSpec",
    "LLMUsage",
    "MarketingDecisionAgent",
    "MediaInspector",
    "PlanValidator",
    "ToolCallTrace",
    "ValidationReport",
    "build_gemini_response_schema",
    "build_safe_fallback",
    "canonicalize_tool_signature",
    "create_llm_provider",
    "estimate_cost_usd",
    "strip_unsupported_schema_keywords",
]
