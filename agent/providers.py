"""Model providers behind one small interface.

The agent loop never talks to a vendor SDK directly. It sends a neutral
conversation and gets back a neutral `LLMResponse`. That keeps the loop
testable and lets you swap models (or route between them) without
touching anything else.

Neutral message shapes:
    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [ToolCall, ...]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": str}
"""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""


class Provider(Protocol):
    name: str

    async def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...


# --------------------------------------------------------------------------- #
# Anthropic (Claude)
# --------------------------------------------------------------------------- #
class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None = None, timeout: float = 60.0):
        from anthropic import AsyncAnthropic

        self.client = AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            timeout=timeout,
            max_retries=2,  # SDK retries 429/5xx with backoff
        )

    @staticmethod
    def _to_vendor(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls", []):
                    blocks.append(
                        {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.args}
                    )
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m["tool_call_id"],
                    "content": m["content"],
                }
                # Claude expects all results for one turn in a single user message.
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    async def complete(self, system, messages, tools, model, max_tokens=1024):
        resp = await self.client.messages.create(
            model=model,
            system=system,
            max_tokens=max_tokens,
            messages=self._to_vendor(messages),
            tools=[
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                for t in tools
            ],
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        return LLMResponse(
            text=text,
            tool_calls=calls,
            usage=Usage(resp.usage.input_tokens, resp.usage.output_tokens),
            model=model,
        )


# --------------------------------------------------------------------------- #
# OpenAI-compatible (OpenAI, vLLM, Ollama, LiteLLM, OpenRouter, ...)
# --------------------------------------------------------------------------- #
class OpenAICompatibleProvider:
    name = "openai"

    def __init__(self, base_url: str | None = None, api_key: str | None = None, timeout: float = 60.0):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "not-needed-for-local"),
            timeout=timeout,
            max_retries=2,
        )

    @staticmethod
    def _to_vendor(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
                        }
                        for tc in m["tool_calls"]
                    ]
                out.append(msg)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": "user", "content": m["content"]})
        return out

    async def complete(self, system, messages, tools, model, max_tokens=1024):
        resp = await self.client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=self._to_vendor(system, messages),
            tools=[{"type": "function", "function": t} for t in tools] or None,
        )
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}  # let the tool layer reject it
            calls.append(ToolCall(tc.id, tc.function.name, args))
        usage = resp.usage
        return LLMResponse(
            text=msg.content or "",
            tool_calls=calls,
            usage=Usage(getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0)),
            model=model,
        )


# --------------------------------------------------------------------------- #
# Scripted provider: deterministic, offline, used by tests and local demos
# --------------------------------------------------------------------------- #
class ScriptedProvider:
    """Plays back a list of responses. No network, no API key."""

    name = "scripted"

    def __init__(self, script: list[LLMResponse] | None = None):
        self.script = list(script or [])
        self.calls: list[dict[str, Any]] = []

    async def complete(self, system, messages, tools, model, max_tokens=1024):
        self.calls.append({"model": model, "messages": list(messages)})
        # Simulated model latency, so load tests behave like real LLM traffic.
        await asyncio.sleep(float(os.environ.get("SCRIPTED_LATENCY_S", "0")))
        if self.script:
            return self.script.pop(0)
        # Default demo behaviour: use the calculator once if the question has digits.
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        already_used_tool = any(m["role"] == "tool" for m in messages)
        if any(ch.isdigit() for ch in last_user) and not already_used_tool:
            expr = "".join(ch for ch in last_user if ch in "0123456789+-*/(). ").strip()
            return LLMResponse("", [ToolCall("call_demo", "calculator", {"expression": expr})], Usage(50, 10), model)
        tool_out = next((m["content"] for m in reversed(messages) if m["role"] == "tool"), None)
        answer = f"The answer is {tool_out}." if tool_out else "Hello! (scripted provider)"
        return LLMResponse(answer, [], Usage(60, 12), model)


def build_provider(kind: str | None = None) -> Provider:
    kind = (kind or os.environ.get("LLM_PROVIDER", "scripted")).lower()
    if kind == "anthropic":
        return AnthropicProvider()
    if kind in ("openai", "vllm", "ollama", "openai-compatible"):
        return OpenAICompatibleProvider()
    return ScriptedProvider()
