"""Google Gemini SDK client wrapper with .env loading, retries, usage tracking, and caching."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel

from src.utils.config import (
    DEFAULT_GEMINI_MAX_OUTPUT_TOKENS,
    DEFAULT_GEMINI_MAX_RETRIES,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_TEMPERATURE,
    DEFAULT_GEMINI_TIMEOUT_SECONDS,
    GEMINI_CACHE_DIR,
    PROJECT_ROOT,
)


class GeminiConfigError(RuntimeError):
    """Raised when GEMINI_API_KEY or configuration is missing/invalid."""


class GeminiAuthError(RuntimeError):
    """Raised on authentication/permission failures (never retried)."""


class GeminiRateLimitError(RuntimeError):
    """Raised when Gemini API rate limits persist past max_retries."""


class GeminiAPIError(RuntimeError):
    """Raised on non-recoverable or exhausted Gemini API errors."""


@dataclass
class GeminiConfig:
    """Runtime configuration for Gemini API requests."""

    api_key: str
    model: str = DEFAULT_GEMINI_MODEL
    temperature: float = DEFAULT_GEMINI_TEMPERATURE
    max_output_tokens: int = DEFAULT_GEMINI_MAX_OUTPUT_TOKENS
    timeout_seconds: float = DEFAULT_GEMINI_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_GEMINI_MAX_RETRIES
    backoff_base_seconds: float = 1.0
    cache_dir: Path = GEMINI_CACHE_DIR

    def __repr__(self) -> str:
        return (
            f"GeminiConfig(model={self.model!r}, temperature={self.temperature}, "
            f"max_output_tokens={self.max_output_tokens}, api_key='***REDACTED***')"
        )

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "GeminiConfig":
        """Load configuration from environment variables and optional .env file."""
        dotenv_target = env_path or (PROJECT_ROOT / ".env")
        if dotenv_target.exists():
            load_dotenv(dotenv_path=dotenv_target, override=False)

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in environment or .env "
                "to enable Gemini explanations; non-LLM Phase 2 NLP analysis remains available."
            )

        model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        temperature = float(os.environ.get("GEMINI_TEMPERATURE", DEFAULT_GEMINI_TEMPERATURE))
        max_output_tokens = int(
            os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", DEFAULT_GEMINI_MAX_OUTPUT_TOKENS)
        )
        timeout_seconds = float(
            os.environ.get("GEMINI_TIMEOUT_SECONDS", DEFAULT_GEMINI_TIMEOUT_SECONDS)
        )
        return cls(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )


@dataclass
class UsageStats:
    """Tracks Gemini API calls, cache hits, and token usage."""

    requests_made: int = 0
    cache_hits: int = 0
    retries_executed: int = 0
    total_prompt_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests_made": self.requests_made,
            "cache_hits": self.cache_hits,
            "retries_executed": self.retries_executed,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "errors": list(self.errors),
        }


class GeminiClient:
    """Structured-output Google Gemini wrapper using the official google-genai SDK."""

    def __init__(
        self,
        config: GeminiConfig | None = None,
        sdk_client: Any = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.config = config or GeminiConfig.from_env()
        self._sleep = sleep_fn
        self.usage = UsageStats()
        self._sdk_client = sdk_client

    def _get_sdk_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client

        try:
            import google.genai as genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiConfigError(
                "Missing `google-genai` SDK. Install it with `pip install google-genai`."
            ) from exc

        timeout_ms = max(1000, int(self.config.timeout_seconds * 1000))
        self._sdk_client = genai.Client(
            api_key=self.config.api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._sdk_client

    def _cache_path(
        self,
        prompt: str,
        system_instruction: str,
        schema_name: str,
    ) -> Path:
        digest_input = json.dumps(
            {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_output_tokens,
                "schema": schema_name,
                "system_instruction": system_instruction,
                "prompt": prompt,
            },
            sort_keys=True,
        ).encode("utf-8")
        key = hashlib.sha256(digest_input).hexdigest()
        return self.config.cache_dir / f"{key}.json"

    @staticmethod
    def _classify_error(exc: Exception) -> tuple[str, bool]:
        """Return (category, is_retryable) without exposing credentials."""
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        msg = str(exc).lower()

        if code in {401, 403} or "api key" in msg or "permission_denied" in msg or "unauthenticated" in msg:
            return "auth", False
        if code == 404 or ("not found" in msg and "model" in msg):
            return "unavailable_model", False
        if code == 429 or "resource_exhausted" in msg or "rate limit" in msg or "quota" in msg:
            return "rate_limit", True
        if isinstance(code, int) and code >= 500:
            return "server_error", True
        if isinstance(exc, TimeoutError) or "timeout" in msg or "timed out" in msg or "connection" in msg:
            return "transient_network", True
        return "api_error", False

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: type[BaseModel],
        use_cache: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Invoke Gemini structured JSON generation with bounded retries and schema validation."""
        from google.genai import types

        cache_file = self._cache_path(prompt, system_instruction, response_schema.__name__)
        if use_cache and cache_file.exists():
            cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
            validated = response_schema.model_validate(cached_payload).model_dump()
            self.usage.cache_hits += 1
            return validated, {"model": self.config.model, "cached": True, "attempts": 0}

        client = self._get_sdk_client()
        gen_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                self.usage.requests_made += 1
                response = client.models.generate_content(
                    model=self.config.model,
                    contents=prompt,
                    config=gen_config,
                )

                usage_meta = getattr(response, "usage_metadata", None)
                if usage_meta is not None:
                    self.usage.total_prompt_tokens += int(getattr(usage_meta, "prompt_token_count", 0) or 0)
                    self.usage.total_output_tokens += int(
                        getattr(usage_meta, "candidates_token_count", 0) or 0
                    )
                    self.usage.total_tokens += int(getattr(usage_meta, "total_token_count", 0) or 0)

                parsed_obj = getattr(response, "parsed", None)
                if parsed_obj is not None:
                    if isinstance(parsed_obj, BaseModel):
                        validated = response_schema.model_validate(parsed_obj.model_dump()).model_dump()
                    else:
                        validated = response_schema.model_validate(parsed_obj).model_dump()
                else:
                    raw_text = getattr(response, "text", None)
                    if not raw_text or not str(raw_text).strip():
                        raise GeminiAPIError("Gemini returned an empty response payload.")
                    validated = response_schema.model_validate_json(str(raw_text)).model_dump()

                if use_cache:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(json.dumps(validated, indent=2), encoding="utf-8")

                return validated, {
                    "model": self.config.model,
                    "cached": False,
                    "attempts": attempt + 1,
                }

            except Exception as exc:
                last_exc = exc
                category, is_retryable = self._classify_error(exc)
                if not is_retryable:
                    self.usage.errors.append(f"{category}: {type(exc).__name__}")
                    if category == "auth":
                        raise GeminiAuthError(
                            "Gemini authentication failed. Verify GEMINI_API_KEY permissions."
                        ) from exc
                    raise GeminiAPIError(
                        f"Non-retryable Gemini failure ({category}): {type(exc).__name__}"
                    ) from exc

                if attempt < self.config.max_retries:
                    self.usage.retries_executed += 1
                    delay = self.config.backoff_base_seconds * (2**attempt)
                    self._sleep(delay)
                else:
                    self.usage.errors.append(f"{category}: exhausted_retries")
                    if category == "rate_limit":
                        raise GeminiRateLimitError(
                            f"Gemini rate limit persisted after {self.config.max_retries} retries."
                        ) from exc
                    raise GeminiAPIError(
                        f"Gemini transient failure ({category}) persisted after "
                        f"{self.config.max_retries} retries: {type(exc).__name__}"
                    ) from exc

        raise GeminiAPIError(f"Gemini generation failed unexpectedly: {last_exc}")
