"""Amazon Nova (e.g. Nova Micro) on Bedrock through the Converse API.

The rest of the app speaks Anthropic-style content blocks (text, tool_use, tool_result,
thinking). This client translates them to Converse on the way in and back on the way out,
so the orchestrator, tools and stored transcripts don't change when the model does.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.ai.llm import LLMResponse, LLMUnavailable
from app.config import Settings
from app.logging_config import get_logger

log = get_logger(__name__)

# Nova's Converse request schema caps maxTokens at 5K.
NOVA_MAX_OUTPUT_TOKENS = 5000
# Nova writes its tool-calling reasoning inside <thinking> tags in the text; customers must never see it.
_THINKING_TAGS = re.compile(r"<thinking>.*?(</thinking>|$)", re.DOTALL | re.IGNORECASE)
# Converse stop reasons that mean the reply was blocked; the orchestrator answers those with REFUSAL_REPLY.
_BLOCKED = {"guardrail_intervened", "content_filtered"}


def is_nova_model(model_id: str) -> bool:
    return "amazon.nova" in model_id


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Nova accepts only type/properties/required at the top level, and prefers plain types."""
    props: dict[str, Any] = {}
    for name, prop in schema.get("properties", {}).items():
        prop = dict(prop)
        any_of = prop.pop("anyOf", None)
        if any_of:  # Pydantic's Optional[X] -> anyOf [X, null]; keep X
            non_null = [p for p in any_of if p.get("type") != "null"]
            if non_null:
                prop = {**non_null[0], **prop}
        prop.pop("default", None)
        prop.pop("title", None)
        props[name] = prop
    out: dict[str, Any] = {"type": "object", "properties": props}
    if schema.get("required"):
        out["required"] = list(schema["required"])
    return out


def to_converse_tools(tools: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": t["name"],
                    "description": t.get("description") or t["name"],
                    "inputSchema": {"json": _clean_schema(t.get("input_schema", {}))},
                }
            }
            for t in tools
        ],
        "toolChoice": {"auto": {}},
    }


def _tool_result_content(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except ValueError:
            return [{"text": content or "(empty)"}]
        return [{"json": parsed if isinstance(parsed, dict) else {"result": parsed}}]
    if isinstance(content, list):
        texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return [{"text": "\n".join(texts) or "(empty)"}]
    return [{"text": str(content)}]


def _to_converse_block(block: dict[str, Any] | str) -> dict[str, Any] | None:
    if isinstance(block, str):
        return {"text": block} if block.strip() else None
    kind = block.get("type")
    if kind == "text":
        text = block.get("text", "")
        return {"text": text} if text.strip() else None
    if kind == "tool_use":
        return {"toolUse": {"toolUseId": block["id"], "name": block["name"], "input": block.get("input") or {}}}
    if kind == "tool_result":
        return {
            "toolResult": {
                "toolUseId": block["tool_use_id"],
                "content": _tool_result_content(block.get("content", "")),
                "status": "error" if block.get("is_error") else "success",
            }
        }
    return None  # thinking / redacted_thinking blocks from Claude turns mean nothing to Nova


def to_converse_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert, merge same-role neighbours, and drop tool calls/results that lost their pair."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") not in ("user", "assistant"):
            continue
        content = msg["content"] if isinstance(msg["content"], list) else [msg["content"]]
        blocks = [b for b in (_to_converse_block(c) for c in content) if b]
        if not blocks:
            continue
        if out and out[-1]["role"] == msg["role"]:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": msg["role"], "content": blocks})

    for i, msg in enumerate(out):
        if msg["role"] == "assistant":
            nxt = out[i + 1]["content"] if i + 1 < len(out) else []
            answered = {b["toolResult"]["toolUseId"] for b in nxt if "toolResult" in b}
            msg["content"] = [b for b in msg["content"] if "toolUse" not in b or b["toolUse"]["toolUseId"] in answered]
        else:
            prev = out[i - 1]["content"] if i > 0 and out[i - 1]["role"] == "assistant" else []
            asked = {b["toolUse"]["toolUseId"] for b in prev if "toolUse" in b}
            msg["content"] = [
                b for b in msg["content"] if "toolResult" not in b or b["toolResult"]["toolUseId"] in asked
            ]
    out = [m for m in out if m["content"]]
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def _strip_thinking(text: str) -> str:
    return _THINKING_TAGS.sub("", text).strip()


def from_converse_response(raw: dict[str, Any], *, allow_tools: bool) -> LLMResponse:
    blocks: list[dict[str, Any]] = []
    for item in raw.get("output", {}).get("message", {}).get("content", []):
        if "text" in item:
            text = _strip_thinking(item["text"])
            if text:
                blocks.append({"type": "text", "text": text})
        elif "toolUse" in item and allow_tools:
            tu = item["toolUse"]
            blocks.append(
                {"type": "tool_use", "id": tu["toolUseId"], "name": tu["name"], "input": tu.get("input") or {}}
            )

    stop = raw.get("stopReason")
    if stop in _BLOCKED:
        stop = "refusal"
    elif stop == "tool_use" and not any(b["type"] == "tool_use" for b in blocks):
        # Tools were off for this call (Nova has no tool_choice "none"), so a tool call is dropped
        # rather than leaving the transcript on a call that never gets a result.
        stop = "end_turn"

    usage = raw.get("usage", {})
    return LLMResponse(
        content=blocks,
        stop_reason=stop,
        input_tokens=usage.get("inputTokens", 0) or 0,
        output_tokens=usage.get("outputTokens", 0) or 0,
        cache_read_tokens=usage.get("cacheReadInputTokens", 0) or 0,
        raw=raw,
    )


class BedrockNovaClient:
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        if client is None:
            session = boto3.Session(profile_name=settings.aws_profile, region_name=settings.aws_region)
            client = session.client(
                "bedrock-runtime",
                config=Config(
                    read_timeout=settings.bedrock_timeout_seconds,
                    retries={"max_attempts": 4, "mode": "standard"},  # retries throttling and 5xx
                ),
            )
        self._client = client

    def build_request(
        self,
        *,
        system: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
    ) -> dict[str, Any]:
        converse_messages = to_converse_messages(messages)
        request: dict[str, Any] = {
            "modelId": model,
            "system": [{"text": b["text"]} for b in system if b.get("type") == "text" and b.get("text")],
            "messages": converse_messages,
            # AWS recommends greedy decoding for Nova tool calling.
            "inferenceConfig": {
                "maxTokens": min(self._settings.bedrock_max_tokens, NOVA_MAX_OUTPUT_TOKENS),
                "temperature": 0,
            },
            "additionalModelRequestFields": {"inferenceConfig": {"topK": 1}},
        }
        has_tool_blocks = any("toolUse" in b or "toolResult" in b for m in converse_messages for b in m["content"])
        # Converse needs toolConfig whenever the history holds tool blocks, even on a no-tools call.
        if tools or has_tool_blocks:
            request["toolConfig"] = to_converse_tools(tools)
        return request

    async def create(
        self,
        *,
        system: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allow_tools: bool = True,
        model: str | None = None,
    ) -> LLMResponse:
        request = self.build_request(
            system=system, messages=messages, tools=tools, model=model or self._settings.bedrock_model_id
        )
        try:
            raw = await asyncio.to_thread(self._client.converse, **request)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            log.error("llm.api_error", provider="nova", code=code, error=str(exc))
            raise LLMUnavailable(f"Bedrock error {code}") from exc
        except BotoCoreError as exc:
            log.error("llm.connection_error", provider="nova", error=str(exc))
            raise LLMUnavailable("connection error") from exc
        return from_converse_response(raw, allow_tools=allow_tools)
