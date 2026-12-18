"""LLM provider interface + the OpenRouter chat implementation (Step 11).

The RAG pipeline depends only on the small `LLMProvider` interface below, so
a later provider (e.g. Amazon Bedrock) is one new class, not a rewrite.

Cost discipline: ONE model (from settings), temperature 0, at most 600
output tokens, reasoning switched off, and NO automatic fallback to another
model or retry: any failure becomes a GenerationError the caller must handle.
"""

import logging
# Protocol: describes the methods a class must have ("duck typing" with type hints).
from typing import Literal, Protocol

import httpx

from app.core.config import settings
# Reuse the embedding module's error-message helper and its shared pooled
# HTTP client (Step 13: one kept-alive connection pool per process).
from app.embeddings.openrouter import REQUEST_TIMEOUT_SECONDS, _error_detail, get_shared_http_client
from app.generation.models import LLMResponse

logger = logging.getLogger(__name__)

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Frozen Step 11 generation settings (decided before any real call).
# temperature 0 = always pick the most likely next token: repeatable, factual.
GENERATION_TEMPERATURE = 0.0
# Upper bound on the answer length (tokens the model may WRITE), i.e. cost cap.
MAX_OUTPUT_TOKENS = 600
# Gemini 3.1 Flash Lite "thinks" by default (effort "minimal"); "none" turns
# that off: grounded QA over 5 chunks does not need hidden reasoning tokens.
REASONING_EFFORT = "none"
# Give up instead of hanging if OpenRouter or the network stalls. Equal to the
# shared client's timeout, so reusing that client changes nothing (Step 13).
GENERATION_TIMEOUT_SECONDS = REQUEST_TIMEOUT_SECONDS

# The failure categories callers (and the API) distinguish.
GenerationErrorKind = Literal["timeout", "rate_limited", "unavailable", "provider_error", "invalid_response"]


class GenerationError(Exception):
    """The LLM call failed. `kind` says how; messages never contain the API key."""

    def __init__(self, message: str, kind: GenerationErrorKind) -> None:
        super().__init__(message)
        self.kind = kind


class LLMProvider(Protocol):
    """Anything with a `model` name and this `generate` method can answer questions."""

    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send one system + user message pair, return the model's reply."""
        ...


class OpenRouterLLMProvider:
    """Chat completions through OpenRouter's OpenAI-compatible HTTP API."""

    def __init__(
        self,
        model: str | None = None,
        temperature: float = GENERATION_TEMPERATURE,
        max_tokens: int = MAX_OUTPUT_TOKENS,
        http_client: httpx.Client | None = None,
    ) -> None:
        # None = the configured model (OPENROUTER_GENERATION_MODEL).
        self.model = model or settings.openrouter_generation_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Tests pass an httpx.Client with a fake transport: no network, no cost.
        self._http_client = http_client

    def build_payload(self, system_prompt: str, user_prompt: str) -> dict:
        """The JSON request body (separate so tests can inspect it)."""
        return {
            # Exactly one model: OpenRouter only falls back to other models
            # when a "models" list is sent, which we never do.
            "model": self.model,
            # Chat format: the system message holds our rules, the user message
            # holds the evidence + question.
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "reasoning": {"effort": REASONING_EFFORT},
        }

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Make ONE chat-completion request (no retry, no other model)."""
        api_key = _get_api_key()
        # Injected client (tests) or the process-wide pooled client (kept open
        # between requests, so no new TLS handshake per answer).
        client = self._http_client or get_shared_http_client()
        try:
            response = client.post(
                OPENROUTER_CHAT_URL,
                # Bearer token authentication; the header is never logged.
                headers={"Authorization": f"Bearer {api_key}"},
                json=self.build_payload(system_prompt, user_prompt),
            )
        # TimeoutException is a subclass of HTTPError, so it must come first.
        except httpx.TimeoutException as exc:
            raise GenerationError(f"OpenRouter timed out after {GENERATION_TIMEOUT_SECONDS:.0f} s", "timeout") from exc
        except httpx.HTTPError as exc:
            # Only the error TYPE: the request object holds the auth header.
            raise GenerationError(f"Could not reach OpenRouter ({type(exc).__name__})", "unavailable") from exc

        if response.status_code != 200:
            raise GenerationError(
                f"OpenRouter returned HTTP {response.status_code}: {_error_detail(response)}",
                _kind_for_status(response.status_code),
            )
        result = self._parse(response)
        logger.info(
            "generated with %s: input_tokens=%s output_tokens=%s reasoning_tokens=%s cost=%s finish=%s",
            result.model, result.input_tokens, result.output_tokens,
            result.reasoning_tokens, result.cost, result.finish_reason,
        )
        return result

    def _parse(self, response: httpx.Response) -> LLMResponse:
        """Validate the reply shape; never trust provider JSON blindly."""
        try:
            body = response.json()
        except ValueError as exc:
            raise GenerationError("OpenRouter returned a response that is not JSON", "invalid_response") from exc
        if not isinstance(body, dict):
            raise GenerationError("OpenRouter returned unexpected JSON", "invalid_response")
        # OpenRouter can report failures (e.g. upstream provider errors) inside a 200.
        if "error" in body:
            code = (body.get("error") or {}).get("code")
            kind = _kind_for_status(code) if isinstance(code, int) else "provider_error"
            raise GenerationError(f"OpenRouter returned an error: {_error_detail(response)}", kind)

        # The served model must be the one we asked for (it may carry a dated
        # suffix, e.g. "...-20260507"); anything else would be a silent switch.
        served = body.get("model") or ""
        if not served.startswith(self.model):
            raise GenerationError(f"Requested {self.model} but OpenRouter used '{served}'", "invalid_response")

        # Expected shape: {"choices": [{"message": {"content": "..."}, "finish_reason": "stop"}]}
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise GenerationError("OpenRouter response has no choices", "invalid_response")
        message = choices[0].get("message") or {}
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise GenerationError("OpenRouter response has no answer text", "invalid_response")

        # "or {}" covers both a missing and a null field.
        usage = body.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return LLMResponse(
            text=text.strip(),
            model=served,
            finish_reason=choices[0].get("finish_reason"),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            reasoning_tokens=details.get("reasoning_tokens"),
            cost=usage.get("cost"),
        )


def _get_api_key() -> str:
    """Return the OpenRouter key, or fail clearly if it isn't configured."""
    if settings.openrouter_api_key is None:
        raise GenerationError("OPENROUTER_API_KEY is not set. Add it to backend/.env.", "provider_error")
    # Unwrap the SecretStr only at the moment the key is sent.
    return settings.openrouter_api_key.get_secret_value()


def _kind_for_status(status: int) -> GenerationErrorKind:
    """Map an HTTP status code to our failure category."""
    if status == 408:
        return "timeout"
    if status == 429:
        return "rate_limited"
    # 404 = unknown model; 502/503 = model/provider down.
    if status in (404, 502, 503):
        return "unavailable"
    # 400 bad request, 401 bad key, 402 no credits, 500 ...
    return "provider_error"
