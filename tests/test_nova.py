"""Nova (Converse) client: request translation, response translation, errors and routing."""

from __future__ import annotations

from typing import Any

import pytest
from botocore.exceptions import ClientError

from app.ai.llm import BedrockClaudeClient, BedrockRouter, LLMUnavailable
from app.ai.nova import BedrockNovaClient, is_nova_model
from app.ai.tools import tool_definitions
from app.config import get_settings

NOVA = "amazon.nova-micro-v1:0"


class FakeConverse:
    def __init__(self, response: dict[str, Any] | Exception) -> None:
        self.response = response
        self.requests: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.requests.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _reply(content: list[dict[str, Any]], stop: str = "end_turn") -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop,
        "usage": {"inputTokens": 10, "outputTokens": 5},
    }


HISTORY: list[dict[str, Any]] = [
    {"role": "user", "content": [{"type": "text", "text": "ctx"}, {"type": "text", "text": "2 burgers"}]},
    {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Let me add those."},
            {"type": "tool_use", "id": "toolu_1", "name": "add_to_cart", "input": {"item": "B01", "quantity": 2}},
        ],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"ok": true}'}]},
]


async def test_request_translates_history_and_tools() -> None:
    fake = FakeConverse(_reply([{"text": "Done!"}]))
    client = BedrockNovaClient(get_settings(), client=fake)
    system = [{"type": "text", "text": "You take orders.", "cache_control": {"type": "ephemeral"}}]
    await client.create(system=system, messages=HISTORY, tools=tool_definitions(), model=NOVA)

    req = fake.requests[0]
    assert req["modelId"] == NOVA
    assert req["system"] == [{"text": "You take orders."}]
    assert req["inferenceConfig"]["maxTokens"] <= 5000
    assert [m["role"] for m in req["messages"]] == ["user", "assistant", "user"]
    assistant = req["messages"][1]["content"]
    assert assistant[0] == {"text": "Let me add those."}  # thinking block dropped
    assert assistant[1]["toolUse"]["toolUseId"] == "toolu_1"
    result = req["messages"][2]["content"][0]["toolResult"]
    assert result == {"toolUseId": "toolu_1", "content": [{"json": {"ok": True}}], "status": "success"}
    for tool in req["toolConfig"]["tools"]:
        schema = tool["toolSpec"]["inputSchema"]["json"]
        assert set(schema) <= {"type", "properties", "required"}
        assert schema["type"] == "object"
        for prop in schema["properties"].values():
            assert "anyOf" not in prop


async def test_response_strips_thinking_and_maps_tool_use() -> None:
    fake = FakeConverse(
        _reply(
            [
                {"text": "<thinking>The user wants a burger.</thinking>"},
                {"toolUse": {"toolUseId": "tooluse_x", "name": "get_menu", "input": {}}},
            ],
            stop="tool_use",
        )
    )
    resp = await BedrockNovaClient(get_settings(), client=fake).create(
        system=[], messages=HISTORY[:1], tools=tool_definitions(), model=NOVA
    )
    assert resp.stop_reason == "tool_use"
    assert resp.text == ""
    assert resp.tool_uses == [{"type": "tool_use", "id": "tooluse_x", "name": "get_menu", "input": {}}]
    assert resp.input_tokens == 10


async def test_no_tools_call_keeps_tool_config_but_drops_tool_calls() -> None:
    fake = FakeConverse(
        _reply(
            [{"text": "Your total is $12.00."}, {"toolUse": {"toolUseId": "t", "name": "get_cart", "input": {}}}],
            "tool_use",
        )
    )
    resp = await BedrockNovaClient(get_settings(), client=fake).create(
        system=[], messages=HISTORY, tools=tool_definitions(), allow_tools=False, model=NOVA
    )
    assert "toolConfig" in fake.requests[0]  # Converse requires it when history has tool blocks
    assert resp.tool_uses == []
    assert resp.stop_reason == "end_turn"
    assert resp.text == "Your total is $12.00."


async def test_unanswered_tool_use_is_dropped_from_history() -> None:
    fake = FakeConverse(_reply([{"text": "ok"}]))
    await BedrockNovaClient(get_settings(), client=fake).create(
        system=[], messages=HISTORY[:2], tools=tool_definitions(), model=NOVA
    )
    msgs = fake.requests[0]["messages"]
    assert all("toolUse" not in b for m in msgs for b in m["content"])


async def test_guardrail_maps_to_refusal() -> None:
    fake = FakeConverse(_reply([{"text": "blocked"}], stop="guardrail_intervened"))
    resp = await BedrockNovaClient(get_settings(), client=fake).create(
        system=[], messages=HISTORY[:1], tools=[], model=NOVA
    )
    assert resp.stop_reason == "refusal"


async def test_bedrock_error_raises_llm_unavailable() -> None:
    err = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no access"}}, "Converse")
    client = BedrockNovaClient(get_settings(), client=FakeConverse(err))
    with pytest.raises(LLMUnavailable):
        await client.create(system=[], messages=HISTORY[:1], tools=[], model=NOVA)


def test_router_picks_client_by_model_id() -> None:
    router = BedrockRouter(get_settings())
    router._nova = BedrockNovaClient(get_settings(), client=FakeConverse(_reply([])))
    assert router._client_for(NOVA) is router._nova
    assert router._client_for("us.amazon.nova-micro-v1:0") is router._nova
    assert isinstance(router._client_for("us.anthropic.claude-haiku-4-5-20251001-v1:0"), BedrockClaudeClient)
    assert is_nova_model(NOVA)
    assert not is_nova_model("us.anthropic.claude-sonnet-5-5")
