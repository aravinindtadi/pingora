"""LLM client abstraction and the Amazon Bedrock implementation (Claude via the Anthropic SDK).

We call Claude on Bedrock through ``anthropic.AsyncAnthropicBedrock``, which speaks the
Messages API to the ``bedrock-runtime`` endpoint and signs requests with standard AWS
credentials (env vars, profile, or the ECS task role). Requests stay inside your AWS
account and the US geo inference profile keeps processing in US regions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic

from app.config import Settings
from app.logging_config import get_logger

log = get_logger(__name__)

# Preserved thinking: thinking blocks are bound to the conversation prefix that produced
# them. Our history is append-only, but menus change (system prompt) and old turns are
# trimmed from the front, so we ask the API to drop stale blocks instead of failing.
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"

# Older models (e.g. Haiku 4.5) reject adaptive thinking, `effort` and the binding beta, and
# Bedrock only accepts API version 2026-10-21 (the SDK default) for Claude 4.7 and later.
LEGACY_BEDROCK_API_VERSION = "bedrock-2023-05-31"
_MODEL_VERSION_RE = re.compile(r"claude-(?:opus|sonnet|haiku|fable|mythos)-(\d+)")


def supports_adaptive_thinking(model_id: str) -> bool:
    """True for Claude 5.x and later model IDs (Bedrock IDs and inference profiles included)."""
    match = _MODEL_VERSION_RE.search(model_id)
    return match is not None and int(match.group(1)) >= 5


def thinking_params(model_id: str, effort: str) -> dict[str, Any]:
    """Model-dependent request parameters: thinking/effort on 5.x, none plus the old API version otherwise."""
    if supports_adaptive_thinking(model_id):
        return {
            "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            "output_config": {"effort": effort},
            "betas": [THINKING_BINDING_BETA],
        }
    return {"extra_body": {"anthropic_version": LEGACY_BEDROCK_API_VERSION}}


@dataclass
class LLMResponse:
    content: list[dict[str, Any]]  # content blocks as plain dicts, replayable verbatim
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    raw: Any = field(default=None, repr=False)

    @property
    def text(self) -> str:
        return "\n".join(b["text"] for b in self.content if b.get("type") == "text" and b.get("text")).strip()

    @property
    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]


class LLMClient(Protocol):
    async def create(
        self,
        *,
        system: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allow_tools: bool = True,
        model: str | None = None,
    ) -> LLMResponse: ...


def _block_to_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    return block.to_dict(mode="json", exclude_none=True)


class BedrockClaudeClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = anthropic.AsyncAnthropicBedrock(
            aws_region=settings.aws_region,
            aws_profile=settings.aws_profile,
            timeout=settings.bedrock_timeout_seconds,
            max_retries=3,  # SDK retries throttling and 5xx with backoff
        )

    async def create(
        self,
        *,
        system: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allow_tools: bool = True,
        model: str | None = None,
    ) -> LLMResponse:
        s = self._settings
        model_id = model or s.bedrock_model_id
        response = await self._client.beta.messages.create(  # type: ignore[call-overload,misc]
            model=model_id,
            max_tokens=s.bedrock_max_tokens,
            system=system,  # type: ignore[arg-type]
            messages=messages,  # type: ignore[arg-type]
            tools=tools,  # type: ignore[arg-type]
            tool_choice={"type": "auto"} if allow_tools else {"type": "none"},
            **thinking_params(model_id, s.bedrock_effort),
        )
        usage = response.usage
        return LLMResponse(
            content=[_block_to_dict(b) for b in response.content],
            stop_reason=response.stop_reason,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            raw=response,
        )


class LLMUnavailable(Exception):
    """Raised when the model cannot be reached after the SDK's own retries."""


async def safe_create(client: LLMClient, **kwargs: Any) -> LLMResponse:
    try:
        return await client.create(**kwargs)
    except anthropic.RateLimitError as exc:
        log.warning("llm.rate_limited", error=str(exc))
        raise LLMUnavailable("rate limited") from exc
    except anthropic.APIStatusError as exc:
        log.error("llm.api_error", status=exc.status_code, error=str(exc))
        raise LLMUnavailable(f"API error {exc.status_code}") from exc
    except anthropic.APIConnectionError as exc:
        log.error("llm.connection_error", error=str(exc))
        raise LLMUnavailable("connection error") from exc


class BedrockRouter:
    """Sends each call to Nova (Converse) or Claude (Messages API) based on the model ID,
    so BEDROCK_MODEL_ID and per-restaurant overrides can name either family."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._claude: LLMClient | None = None
        self._nova: LLMClient | None = None

    def _client_for(self, model_id: str) -> LLMClient:
        from app.ai.nova import BedrockNovaClient, is_nova_model

        if is_nova_model(model_id):
            if self._nova is None:
                self._nova = BedrockNovaClient(self._settings)
            return self._nova
        if self._claude is None:
            self._claude = BedrockClaudeClient(self._settings)
        return self._claude

    async def create(
        self,
        *,
        system: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allow_tools: bool = True,
        model: str | None = None,
    ) -> LLMResponse:
        model_id = model or self._settings.bedrock_model_id
        return await self._client_for(model_id).create(
            system=system, messages=messages, tools=tools, allow_tools=allow_tools, model=model_id
        )


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "fake":
        from app.ai.fake_llm import EchoLLM

        return EchoLLM()
    return BedrockRouter(settings)
