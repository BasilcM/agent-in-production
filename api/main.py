"""HTTP front door for the agent.

Stateless on purpose: any replica can serve any request, so a load
balancer can spread traffic and an autoscaler can add or remove pods
freely. All state lives in Redis (queue, task status, rate limits).
"""
from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from agent import Agent, Budget, build_provider
from agent.queue import backlog, enqueue, ensure_group, get_task

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))
API_KEYS = {k for k in os.environ.get("API_KEYS", "dev-key").split(",") if k}

REQS = Counter("agent_api_requests_total", "API requests", ["route", "code"])
LATENCY = Histogram("agent_api_latency_seconds", "API latency", ["route"])
QUEUE = Gauge("agent_queue_backlog", "Tasks waiting or in flight")
IN_FLIGHT = Gauge("agent_api_in_flight", "Requests being served by this replica")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["redis"] = state.get("redis") or aioredis.from_url(REDIS_URL)
    state["agent"] = state.get("agent") or Agent(build_provider(), budget=Budget(max_steps=4, max_seconds=25))
    state["draining"] = False
    await ensure_group(state["redis"])
    yield
    # Kubernetes sends SIGTERM, then stops routing traffic. Fail readiness first,
    # let in-flight requests finish, then exit.
    state["draining"] = True
    await asyncio.sleep(float(os.environ.get("DRAIN_SECONDS", "0")))


app = FastAPI(title="Production agent API", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def metrics_mw(request: Request, call_next):
    route = request.url.path if not request.url.path.startswith("/v1/tasks/") else "/v1/tasks/{id}"
    IN_FLIGHT.inc()
    t0 = time.perf_counter()
    try:
        resp = await call_next(request)
    finally:
        IN_FLIGHT.dec()
    LATENCY.labels(route).observe(time.perf_counter() - t0)
    REQS.labels(route, resp.status_code).inc()
    return resp


async def auth(authorization: str = Header(default="")) -> str:
    key = authorization.removeprefix("Bearer ").strip()
    if key not in API_KEYS:
        raise HTTPException(401, "missing or invalid API key")
    return key


async def rate_limit(user: str = Depends(auth)) -> str:
    """Fixed-window limit shared by all replicas (it lives in Redis, not in memory)."""
    r = state["redis"]
    window = int(time.time() // 60)
    key = f"agent:rl:{user}:{window}"
    count = await r.incr(key)
    if count == 1:
        await r.expire(key, 70)
    if count > RATE_LIMIT_PER_MIN:
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(60 - int(time.time()) % 60)})
    return user


class TaskIn(BaseModel):
    task: str = Field(min_length=1, max_length=20_000)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4_000)


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.get("/readyz")
async def readyz(response: Response):
    if state.get("draining"):
        response.status_code = 503
        return {"ready": False, "reason": "draining"}
    try:
        await state["redis"].ping()
    except Exception:
        response.status_code = 503
        return {"ready": False, "reason": "redis unreachable"}
    return {"ready": True}


@app.get("/metrics")
async def metrics():
    QUEUE.set(await backlog(state["redis"]))
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat")
async def chat(body: ChatIn, user: str = Depends(rate_limit)):
    """Synchronous path for short, interactive turns. Hard timeout keeps it bounded."""
    try:
        result = await asyncio.wait_for(state["agent"].run(body.message), timeout=30)
    except asyncio.TimeoutError:
        raise HTTPException(504, "agent took too long; use POST /v1/tasks for long work")
    return {"answer": result.answer, "status": result.status, "steps": result.steps, "model": result.model,
            "usage": {"input_tokens": result.usage.input_tokens, "output_tokens": result.usage.output_tokens}}


@app.post("/v1/tasks", status_code=202)
async def create_task(body: TaskIn, response: Response, user: str = Depends(rate_limit),
                      idempotency_key: str | None = Header(default=None)):
    """Asynchronous path: accept the work, return immediately, let workers do it."""
    task_id, created = await enqueue(state["redis"], body.task, user, idempotency_key)
    response.headers["Location"] = f"/v1/tasks/{task_id}"
    if not created:
        response.status_code = 200
    return {"task_id": task_id, "status_url": f"/v1/tasks/{task_id}", "duplicate": not created}


@app.get("/v1/tasks/{task_id}")
async def task_status(task_id: str, user: str = Depends(auth)):
    t = await get_task(state["redis"], task_id)
    if not t or t.get("user_id") != user:
        raise HTTPException(404, "task not found")
    return {k: t.get(k) for k in ("status", "result", "attempts", "created_at", "finished_at", "model") if k in t}


@app.post("/v1/tasks/{task_id}/approve", status_code=202)
async def approve(task_id: str, tool: str, user: str = Depends(rate_limit)):
    """Human-in-the-loop: re-run a task that paused for approval, with that tool allowed."""
    t = await get_task(state["redis"], task_id)
    if not t or t.get("user_id") != user:
        raise HTTPException(404, "task not found")
    if t.get("status") != "needs_approval":
        raise HTTPException(409, f"task is {t.get('status')}, not waiting for approval")
    new_id, _ = await enqueue(state["redis"], t["task"], user, approved_tools=[tool])
    return {"task_id": new_id, "status_url": f"/v1/tasks/{new_id}"}
