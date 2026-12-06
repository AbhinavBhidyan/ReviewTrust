"""Tests for Gemini configuration, error handling, retries, caching, and schema parsing."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.genai.gemini_client import (
    GeminiAPIError,
    GeminiAuthError,
    GeminiClient,
    GeminiConfig,
    GeminiConfigError,
    GeminiRateLimitError,
)
from src.genai.schemas import RiskExplanationOutput


def test_missing_api_key_raises_config_error(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(GeminiConfigError):
        GeminiConfig.from_env(env_path=tmp_path / ".env")


def test_config_redacts_api_key_and_reads_env(monkeypatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=secret-test-key\nGEMINI_MODEL=gemini-3.1-flash-lite\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    cfg = GeminiConfig.from_env(env_path=env_file)
    assert cfg.model == "gemini-3.1-flash-lite"
    assert "secret-test-key" not in repr(cfg)
    assert "***REDACTED***" in repr(cfg)


class _StubModels:
    def __init__(self, handler) -> None:
        self._handler = handler

    def generate_content(self, model, contents, config):
        return self._handler(model, contents, config)


class _StubSDKClient:
    def __init__(self, handler) -> None:
        self.models = _StubModels(handler)


def test_gemini_client_auth_failure_does_not_retry(tmp_path: Path) -> None:
    calls = {"n": 0}

    def _auth_fail(model, contents, config):
        calls["n"] += 1
        err = RuntimeError("API key not valid")
        err.code = 403  # type: ignore[attr-defined]
        raise err

    cfg = GeminiConfig(api_key="bad-key", max_retries=3, cache_dir=tmp_path / "cache")
    client = GeminiClient(config=cfg, sdk_client=_StubSDKClient(_auth_fail), sleep_fn=lambda _: None)

    with pytest.raises(GeminiAuthError):
        client.generate_structured(
            prompt="test",
            system_instruction="sys",
            response_schema=RiskExplanationOutput,
            use_cache=False,
        )
    assert calls["n"] == 1


def test_gemini_client_retries_rate_limit_and_recovers(tmp_path: Path) -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def _flaky_rate_limit(model, contents, config):
        calls["n"] += 1
        if calls["n"] < 3:
            err = RuntimeError("429 RESOURCE_EXHAUSTED")
            err.code = 429  # type: ignore[attr-defined]
            raise err
        return SimpleNamespace(
            parsed=RiskExplanationOutput(
                review_id="R001",
                summary="Review warrants further inspection based on promotional cues.",
                risk_factors=[],
                limitations=["Hotel-trained baseline; retail unverified."],
            ),
            usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=40, total_token_count=140),
        )

    cfg = GeminiConfig(api_key="test", max_retries=3, backoff_base_seconds=0.5, cache_dir=tmp_path / "cache")
    client = GeminiClient(config=cfg, sdk_client=_StubSDKClient(_flaky_rate_limit), sleep_fn=sleeps.append)

    result, meta = client.generate_structured(
        prompt="hello",
        system_instruction="sys",
        response_schema=RiskExplanationOutput,
        use_cache=True,
    )
    assert result["review_id"] == "R001"
    assert meta["attempts"] == 3
    assert sleeps == [0.5, 1.0]
    assert client.usage.retries_executed == 2
    assert client.usage.total_tokens == 140

    # Second identical call hits local cache
    _, meta2 = client.generate_structured(
        prompt="hello",
        system_instruction="sys",
        response_schema=RiskExplanationOutput,
        use_cache=True,
    )
    assert meta2["cached"] is True
    assert client.usage.cache_hits == 1


def test_gemini_client_exhausted_rate_limit_and_malformed_json(tmp_path: Path) -> None:
    def _always_429(model, contents, config):
        err = RuntimeError("rate limit exceeded")
        err.code = 429  # type: ignore[attr-defined]
        raise err

    cfg = GeminiConfig(api_key="test", max_retries=1, cache_dir=tmp_path / "c1")
    client = GeminiClient(config=cfg, sdk_client=_StubSDKClient(_always_429), sleep_fn=lambda _: None)
    with pytest.raises(GeminiRateLimitError):
        client.generate_structured("p", "s", RiskExplanationOutput, use_cache=False)

    def _bad_json(model, contents, config):
        return SimpleNamespace(parsed=None, text="{not valid json", usage_metadata=None)

    cfg2 = GeminiConfig(api_key="test", max_retries=0, cache_dir=tmp_path / "c2")
    client2 = GeminiClient(config=cfg2, sdk_client=_StubSDKClient(_bad_json), sleep_fn=lambda _: None)
    with pytest.raises(GeminiAPIError):
        client2.generate_structured("p", "s", RiskExplanationOutput, use_cache=False)
