"""Google Gemini provider implementation backed by the official google-genai SDK."""

from __future__ import annotations

import mimetypes
import random
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from code.utils.config import AppConfig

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
    LLMToolSpec,
    LLMUsage,
    estimate_cost_usd,
)


_MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}

MAX_INLINE_MEDIA_BYTES = 20 * 1024 * 1024  # 20 MB inline limit for Part.from_bytes


def strip_unsupported_schema_keywords(schema_obj: Any) -> Any:
    """Recursively remove JSON Schema keywords unsupported by Gemini Developer API."""
    if isinstance(schema_obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in schema_obj.items():
            if k in ("additionalProperties", "$schema"):
                continue
            cleaned[k] = strip_unsupported_schema_keywords(v)
        return cleaned
    if isinstance(schema_obj, list):
        return [strip_unsupported_schema_keywords(x) for x in schema_obj]
    return schema_obj


def build_gemini_response_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate a Gemini Developer API compatible JSON schema from a Pydantic model."""
    return strip_unsupported_schema_keywords(model_cls.model_json_schema())


class GeminiProvider(LLMProvider):
    """Google Gemini provider using google-genai with retries, tools, and structured outputs."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gemini-3.8-flash",
        multimodal_model: str = "gemini-3.8-flash",
        temperature: float = 0.0,
        max_output_tokens: int = 8192,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.5,
        client_factory: Callable[[str, float], Any] | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.model_name = model
        self.multimodal_model = multimodal_model
        self.default_temperature = temperature
        self.default_max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._client_factory = client_factory
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if not self._api_key:
            raise LLMAuthError(
                "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in the environment or code/.env to run live Gemini calls."
            )
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory(
                    self._api_key, self.timeout_seconds
                )
            else:
                from google import genai
                from google.genai import types

                http_opts = types.HttpOptions(timeout=int(self.timeout_seconds * 1000))
                self._client = genai.Client(
                    api_key=self._api_key, http_options=http_opts
                )
        return self._client

    def _to_sdk_contents(self, messages: list[LLMMessage]) -> list[Any]:
        from google.genai import types

        contents: list[Any] = []
        for msg in messages:
            if msg.raw_content is not None:
                contents.append(msg.raw_content)
                continue

            parts: list[Any] = []
            if msg.text:
                parts.append(types.Part.from_text(text=msg.text))
            for tc in msg.tool_calls:
                parts.append(
                    types.Part.from_function_call(name=tc.name, args=tc.arguments)
                )
            for tr in msg.tool_results:
                parts.append(
                    types.Part.from_function_response(
                        name=tr.name, response=tr.response
                    )
                )
            role = "model" if msg.role == "assistant" else "user"
            if parts:
                contents.append(types.Content(role=role, parts=parts))
        return contents

    def _to_sdk_tools(self, tools: list[LLMToolSpec] | None) -> list[Any] | None:
        if not tools:
            return None
        from google.genai import types

        decls = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.parameters_json_schema,
            )
            for t in tools
        ]
        return [types.Tool(function_declarations=decls)]

    def _invoke_with_retries(
        self, model: str, contents: Any, config: Any
    ) -> tuple[Any, float]:
        client = self._ensure_client()
        from google.genai import errors

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return resp, latency_ms
            except errors.APIError as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                msg_lower = str(exc).lower()
                if code in (401, 403):
                    raise LLMAuthError(f"Gemini authentication/permission error ({code}).") from exc
                is_rate_limit = code == 429 or "resource_exhausted" in msg_lower or "rate" in msg_lower
                is_transient = is_rate_limit or (isinstance(code, int) and code >= 500)
                if not is_transient or attempt >= self.max_retries:
                    if is_rate_limit:
                        raise LLMRateLimitError(f"Gemini rate limit exceeded: {exc}") from exc
                    raise LLMError(f"Gemini API error ({code}): {exc}") from exc
            except TimeoutError as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise LLMTimeoutError(f"Gemini request timed out: {exc}") from exc
            except Exception as exc:
                last_exc = exc
                msg_lower = str(exc).lower()
                if "timeout" in msg_lower or "timed out" in msg_lower:
                    if attempt >= self.max_retries:
                        raise LLMTimeoutError(f"Gemini request timed out: {exc}") from exc
                else:
                    raise LLMError(f"Unexpected Gemini client error: {exc}") from exc

            sleep_s = self.base_backoff_seconds * (2**attempt) + random.uniform(0.0, 0.4)
            time.sleep(sleep_s)

        raise LLMError(f"Gemini call failed after retries: {last_exc}")

    def _parse_response(
        self, resp: Any, model: str, latency_ms: float
    ) -> LLMResponse:
        usage_meta = getattr(resp, "usage_metadata", None)
        in_tok = getattr(usage_meta, "prompt_token_count", None) if usage_meta else None
        out_tok = (
            getattr(usage_meta, "candidates_token_count", None) if usage_meta else None
        )
        thoughts_tok = (
            getattr(usage_meta, "thoughts_token_count", None) if usage_meta else None
        )
        tot_tok = getattr(usage_meta, "total_token_count", None) if usage_meta else None

        billable_out = (out_tok or 0) + (thoughts_tok or 0) if out_tok is not None else None
        usage = LLMUsage(
            model=model,
            provider=self.provider_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thoughts_tokens=thoughts_tok,
            total_tokens=tot_tok,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(model, in_tok, billable_out),
        )

        raw_content = None
        finish_reason: str | None = None
        candidates = getattr(resp, "candidates", None) or []
        if candidates:
            raw_content = getattr(candidates[0], "content", None)
            fr = getattr(candidates[0], "finish_reason", None)
            finish_reason = str(fr) if fr is not None else None

        tool_calls: list[LLMToolCall] = []
        sdk_calls = getattr(resp, "function_calls", None) or []
        for fc in sdk_calls:
            args = getattr(fc, "args", None) or {}
            if not isinstance(args, dict):
                args = dict(args)
            tool_calls.append(
                LLMToolCall(
                    name=fc.name,
                    arguments=args,
                    call_id=getattr(fc, "id", None),
                )
            )

        text_val: str | None = None
        if raw_content is not None and getattr(raw_content, "parts", None):
            text_chunks = [
                p.text
                for p in raw_content.parts
                if getattr(p, "text", None) and not getattr(p, "thought", False)
            ]
            if text_chunks:
                text_val = "".join(text_chunks)
        elif not tool_calls:
            try:
                text_val = getattr(resp, "text", None)
            except Exception:
                text_val = None

        if not tool_calls and not text_val and getattr(resp, "parsed", None) is None:
            raise LLMInvalidResponseError(
                "Gemini returned neither text, parsed payload, nor function calls."
            )

        return LLMResponse(
            text=text_val,
            tool_calls=tool_calls,
            usage=usage,
            raw_content=raw_content,
            parsed=getattr(resp, "parsed", None),
            finish_reason=finish_reason,
        )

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
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {
            "temperature": (
                self.default_temperature if temperature is None else temperature
            ),
            "max_output_tokens": (
                self.default_max_output_tokens
                if max_output_tokens is None
                else max_output_tokens
            ),
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        sdk_tools = self._to_sdk_tools(tools)
        if sdk_tools:
            cfg_kwargs["tools"] = sdk_tools
        elif response_schema is not None:
            cfg_kwargs["response_mime_type"] = "application/json"
            cfg_kwargs["response_json_schema"] = build_gemini_response_schema(
                response_schema
            )

        config = types.GenerateContentConfig(**cfg_kwargs)
        contents = self._to_sdk_contents(messages)
        resp, latency_ms = self._invoke_with_retries(
            self.model_name, contents, config
        )
        return self._parse_response(resp, self.model_name, latency_ms)

    def inspect_media(
        self,
        prompt: str,
        media_paths: list[Path],
        *,
        system_instruction: str | None = None,
        model_override: str | None = None,
    ) -> LLMResponse:
        from google.genai import types

        parts: list[Any] = [types.Part.from_text(text=prompt)]
        for path in media_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Media file not found: {path}")
            size = path.stat().st_size
            if size > MAX_INLINE_MEDIA_BYTES:
                raise LLMError(
                    f"Media file {path.name} ({size} bytes) exceeds 20 MB inline limit."
                )
            ext = path.suffix.lower()
            mime_type = _MIME_MAP.get(ext) or mimetypes.guess_type(str(path))[0]
            if not mime_type:
                raise LLMError(f"Unsupported media extension: {path.suffix!r}")
            parts.append(
                types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type)
            )

        cfg_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "max_output_tokens": 2048,
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction

        model = model_override or self.multimodal_model
        config = types.GenerateContentConfig(**cfg_kwargs)
        resp, latency_ms = self._invoke_with_retries(
            model, [types.Content(role="user", parts=parts)], config
        )
        return self._parse_response(resp, model, latency_ms)


def create_llm_provider(config: AppConfig) -> LLMProvider:
    """Factory creating the configured LLMProvider from AppConfig."""
    provider = config.llm_provider.lower()
    if provider == "gemini":
        return GeminiProvider(
            api_key=config.get_api_key("gemini"),
            model=config.llm_model,
            multimodal_model=config.llm_multimodal_model,
            temperature=config.llm_temperature,
            max_output_tokens=config.llm_max_tokens,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER={config.llm_provider!r}. Currently implemented: 'gemini'."
    )
