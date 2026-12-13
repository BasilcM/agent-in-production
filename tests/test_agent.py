import asyncio

import fakeredis
import pytest
from fastapi.testclient import TestClient

from agent import Agent, Budget, LLMResponse, ScriptedProvider, ToolCall, Usage, registry
from agent.queue import backlog, enqueue, ensure_group, get_task
from agent.router import ModelTiers, route


def run(coro):
    return asyncio.run(coro)


# ----------------------------------------------------------------- the loop
def test_agent_uses_tool_then_answers():
    p = ScriptedProvider([
        LLMResponse("", [ToolCall("c1", "calculator", {"expression": "1200*0.18+40"})], Usage(100, 20)),
        LLMResponse("Total is 256.", [], Usage(150, 10)),
    ])
    res = run(Agent(p, model="m").run("What is 18% GST on 1200 plus 40 shipping?"))
    assert res.status == "done" and res.answer == "Total is 256."
    assert res.steps == 2
    tool_msg = [m for m in res.messages if m["role"] == "tool"][0]
    assert tool_msg["content"] == "256.0"
    assert res.usage.input_tokens == 250


def test_step_budget_stops_infinite_loops():
    looping = [LLMResponse("", [ToolCall(f"c{i}", "current_time", {})], Usage(10, 5)) for i in range(20)]
    res = run(Agent(ScriptedProvider(looping), budget=Budget(max_steps=3), model="m").run("loop"))
    assert res.status == "budget_exceeded" and res.steps == 3


def test_token_budget():
    big = [LLMResponse("", [ToolCall(f"c{i}", "current_time", {})], Usage(30_000, 100)) for i in range(5)]
    res = run(Agent(ScriptedProvider(big), budget=Budget(max_tokens=40_000), model="m").run("x"))
    assert res.status == "budget_exceeded"


def test_parallel_tool_calls():
    p = ScriptedProvider([
        LLMResponse("", [ToolCall("a", "calculator", {"expression": "2+2"}),
                         ToolCall("b", "search_docs", {"query": "refund"})], Usage(10, 5)),
        LLMResponse("done", [], Usage(10, 5)),
    ])
    res = run(Agent(p, model="m").run("q"))
    assert len([m for m in res.messages if m["role"] == "tool"]) == 2


def test_side_effect_tool_needs_approval_then_runs():
    call = [ToolCall("t", "create_support_ticket", {"summary": "broken phone"})]
    res = run(Agent(ScriptedProvider([LLMResponse("", call)]), model="m").run("open a ticket"))
    assert res.status == "needs_approval"
    res2 = run(Agent(ScriptedProvider([LLMResponse("", call), LLMResponse("Opened.", [])]), model="m")
               .run("open a ticket", approved_tools={"create_support_ticket"}))
    assert res2.status == "done"
    assert "TCK-" in [m for m in res2.messages if m["role"] == "tool"][0]["content"]


def test_disallowed_tool_is_refused():
    p = ScriptedProvider([LLMResponse("", [ToolCall("x", "calculator", {"expression": "1+1"})]), LLMResponse("ok", [])])
    res = run(Agent(p, allowed_tools={"search_docs"}, model="m").run("q"))
    assert "not allowed" in [m for m in res.messages if m["role"] == "tool"][0]["content"]


# ----------------------------------------------------------------- tools
def test_tool_errors_are_returned_as_text():
    assert run(registry.run("calculator", {"expression": "__import__('os')"})).startswith("ERROR")
    assert run(registry.run("calculator", {})).startswith("ERROR: bad arguments")
    assert run(registry.run("nope", {})).startswith("ERROR: unknown tool")
    assert run(registry.run("calculator", {"expression": "2**999999"})).startswith("ERROR")


def test_schemas_are_generated_from_type_hints():
    s = {t["name"]: t for t in registry.schemas()}
    assert s["search_docs"]["parameters"]["required"] == ["query"]
    assert s["search_docs"]["parameters"]["properties"]["top_k"]["type"] == "integer"


# ----------------------------------------------------------------- routing
def test_router_escalates():
    tiers = ModelTiers("small", "mid", "big")
    assert route("what is the refund window?", tiers) == "small"
    assert route("compare these two plans", tiers) == "mid"
    assert route("design and compare the architecture, then plan the rollout", tiers) == "big"
    assert route("what is the refund window?", tiers, attempt=1) == "mid"
    assert route("what is the refund window?", tiers, attempt=5) == "big"


# ----------------------------------------------------------------- queue + worker
def test_queue_idempotency_and_worker_roundtrip():
    from worker.main import Worker

    async def go():
        r = fakeredis.FakeAsyncRedis()
        await ensure_group(r)
        t1, created1 = await enqueue(r, "what is 6*7", "u1", idempotency_key="abc")
        t2, created2 = await enqueue(r, "what is 6*7", "u1", idempotency_key="abc")
        assert t1 == t2 and created1 and not created2
        assert await backlog(r) == 1
        w = Worker(r, provider=ScriptedProvider(), consumer="test")
        await w.run(once=True)
        t = await get_task(r, t1)
        assert t["status"] == "done"
        assert "42" in t["result"]["answer"]
        assert await backlog(r) == 0

    run(go())


def test_worker_retries_then_dead_letters():
    from worker import main as wm

    class Boom:
        name = "boom"
        async def complete(self, *a, **k):
            raise RuntimeError("provider down")

    async def go():
        wm.MAX_ATTEMPTS = 2
        r = fakeredis.FakeAsyncRedis()
        await ensure_group(r)
        tid, _ = await enqueue(r, "hello", "u1")
        w = wm.Worker(r, provider=Boom(), consumer="t")
        await w.run(once=True)  # attempt 1 -> requeued
        assert (await get_task(r, tid))["status"] == "queued"
        await w.run(once=True)  # attempt 2 -> dead letter
        assert (await get_task(r, tid))["status"] == "failed"
        assert await r.xlen("agent:dead") == 1

    run(go())


# ----------------------------------------------------------------- API
@pytest.fixture()
def client(monkeypatch):
    from api import main

    main.state.clear()
    main.state["redis"] = fakeredis.FakeAsyncRedis()
    main.state["agent"] = Agent(ScriptedProvider(), model="m")
    with TestClient(main.app) as c:
        yield c


H = {"Authorization": "Bearer dev-key"}


def test_api_auth_chat_and_tasks(client):
    assert client.post("/v1/chat", json={"message": "hi"}).status_code == 401
    r = client.post("/v1/chat", json={"message": "what is 2+3"}, headers=H)
    assert r.status_code == 200 and "5" in r.json()["answer"]
    r = client.post("/v1/tasks", json={"task": "long job"}, headers={**H, "Idempotency-Key": "k1"})
    assert r.status_code == 202
    tid = r.json()["task_id"]
    r2 = client.post("/v1/tasks", json={"task": "long job"}, headers={**H, "Idempotency-Key": "k1"})
    assert r2.status_code == 200 and r2.json()["task_id"] == tid
    assert client.get(f"/v1/tasks/{tid}", headers=H).json()["status"] == "queued"
    assert client.get("/readyz").json()["ready"] is True
    assert b"agent_queue_backlog 1.0" in client.get("/metrics").content


def test_api_rate_limit(client, monkeypatch):
    from api import main

    monkeypatch.setattr(main, "RATE_LIMIT_PER_MIN", 3)
    codes = [client.post("/v1/chat", json={"message": "hi"}, headers=H).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3] == 429
