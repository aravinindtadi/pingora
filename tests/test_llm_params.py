"""Request-shape tests for the Bedrock client: thinking/effort only on models that support them."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2
import pytest

from app.ai.llm import (
    LEGACY_BEDROCK_API_VERSION,
    THINKING_BINDING_BETA,
    BedrockClaudeClient,
    supports_adaptive_thinking,
)
from app.config import get_settings

HAIKU_45 = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
HAIKU_55 = "us.anthropic.claude-haiku-5-5"

FAKE_RESPONSE = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": "test",
    "content": [{"type": "text", "text": "hi"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


async def _captured_body(model_id: str) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.update(json.loads(request.content))
        return httpx2.Response(200, json=FAKE_RESPONSE)

    client = BedrockClaudeClient(get_settings())
    client._client = anthropic.AsyncAnthropicBedrock(
        aws_region="us-east-1",
        aws_access_key="test",
        aws_secret_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    await client.create(system=[], messages=[{"role": "user", "content": "hi"}], tools=[], model=model_id)
    return captured


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        (HAIKU_45, False),
        ("anthropic.claude-haiku-4-5", False),
        ("us.anthropic.claude-sonnet-4-6", False),
        (HAIKU_55, True),
        ("us.anthropic.claude-sonnet-5-5", True),
        ("global.anthropic.claude-opus-5-5", True),
    ],
)
def test_supports_adaptive_thinking(model_id: str, expected: bool) -> None:
    assert supports_adaptive_thinking(model_id) is expected


async def test_haiku_45_request_omits_thinking_and_effort() -> None:
    body = await _captured_body(HAIKU_45)
    assert "thinking" not in body
    assert "output_config" not in body
    assert "anthropic_beta" not in body
    assert body["anthropic_version"] == LEGACY_BEDROCK_API_VERSION


async def test_haiku_55_request_includes_adaptive_thinking() -> None:
    body = await _captured_body(HAIKU_55)
    assert body["thinking"]["type"] == "adaptive"
    assert body["output_config"] == {"effort": get_settings().bedrock_effort}
    assert body["anthropic_beta"] == [THINKING_BINDING_BETA]
    assert body["anthropic_version"] != LEGACY_BEDROCK_API_VERSION
