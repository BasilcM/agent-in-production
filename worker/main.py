"""Queue worker: pulls agent tasks from Redis Streams and runs them.

Production behaviours, each a few lines:
- consumer groups: many workers share one stream, each message goes to one worker
- concurrency per pod: agent work is I/O-bound (waiting on the model), so one
  process runs several tasks at once
- at-least-once delivery: a message is ACKed only after its result is saved
- crash recovery: XAUTOCLAIM picks up messages a dead worker never ACKed
- retries with escalation, then a dead-letter stream
- graceful shutdown: on SIGTERM stop taking work, finish what's running
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import socket
import time

import redis.asyncio as aioredis
from prometheus_client import Counter, Histogram, start_http_server

from agent import Agent, Budget, build_provider
from agent.queue import DEAD_LETTER, GROUP, STREAM, ensure_group, get_task, task_key
from agent.router import route

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("worker")

CONCURRENCY = int(os.environ.get("WORKER_CONCURRENCY", "8"))
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", "3"))
CLAIM_IDLE_MS = int(os.environ.get("CLAIM_IDLE_MS", "300000"))  # 5 min: longer than a normal task

DONE = Counter("agent_tasks_total", "Finished tasks", ["status"])
DURATION = Histogram("agent_task_seconds", "Task duration", buckets=(1, 2, 5, 10, 20, 40, 80, 160, 300))
TOKENS = Counter("agent_tokens_total", "Tokens used", ["model", "direction"])


class Worker:
    def __init__(self, r, provider=None, consumer: str | None = None):
        self.r = r
        self.provider = provider or build_provider()
        self.consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self.sem = asyncio.Semaphore(CONCURRENCY)
        self.stopping = asyncio.Event()
        self.running: set[asyncio.Task] = set()

    async def handle(self, msg_id: str, task_id: str) -> None:
        t = await get_task(self.r, task_id)
        if t is None:  # expired or bogus: nothing to do
            await self.r.xack(STREAM, GROUP, msg_id)
            return
        if t["status"] in ("done", "failed", "needs_approval"):  # redelivered after success
            await self.r.xack(STREAM, GROUP, msg_id)
            return
        attempt = int(t.get("attempts", 0))
        await self.r.hset(task_key(task_id), mapping={"status": "running", "attempts": attempt + 1, "worker": self.consumer})
        agent = Agent(self.provider, budget=Budget(max_steps=10, max_seconds=240), model=route(t["task"], attempt=attempt))
        t0 = time.monotonic()
        try:
            res = await agent.run(t["task"], approved_tools=set(t.get("approved_tools") or []))
            status = "done" if res.status == "done" else res.status
            await self.r.hset(task_key(task_id), mapping={
                "status": status, "model": res.model, "finished_at": time.time(),
                "result": json.dumps({"answer": res.answer, "steps": res.steps,
                                      "usage": {"input_tokens": res.usage.input_tokens, "output_tokens": res.usage.output_tokens}}),
                "trace": json.dumps(res.trace),
            })
            TOKENS.labels(res.model, "in").inc(res.usage.input_tokens)
            TOKENS.labels(res.model, "out").inc(res.usage.output_tokens)
            DONE.labels(status).inc()
            await self.r.xack(STREAM, GROUP, msg_id)
        except Exception as e:  # noqa: BLE001
            log.exception("task %s failed on attempt %d", task_id, attempt + 1)
            if attempt + 1 >= MAX_ATTEMPTS:
                await self.r.hset(task_key(task_id), mapping={"status": "failed", "finished_at": time.time(),
                                                              "result": json.dumps({"error": f"{type(e).__name__}: {e}"})})
                await self.r.xadd(DEAD_LETTER, {"task_id": task_id, "error": str(e)[:500]})
                DONE.labels("failed").inc()
            else:
                await self.r.hset(task_key(task_id), "status", "queued")
                await asyncio.sleep(min(2 ** attempt, 30))  # backoff before retrying
                await self.r.xadd(STREAM, {"task_id": task_id})  # retry escalates the model tier
            await self.r.xack(STREAM, GROUP, msg_id)
        finally:
            DURATION.observe(time.monotonic() - t0)

    def _spawn(self, msg_id, fields) -> None:
        task_id = fields.get(b"task_id") or fields.get("task_id")
        task_id = task_id.decode() if isinstance(task_id, bytes) else task_id
        msg_id = msg_id.decode() if isinstance(msg_id, bytes) else msg_id

        async def run():
            try:
                await self.handle(msg_id, task_id)
            finally:
                self.sem.release()

        t = asyncio.create_task(run())
        self.running.add(t)
        t.add_done_callback(self.running.discard)

    async def reclaim(self) -> None:
        """Take over messages that another (crashed) worker never acknowledged."""
        try:
            _, msgs, *_ = await self.r.xautoclaim(STREAM, GROUP, self.consumer, CLAIM_IDLE_MS, "0-0", count=CONCURRENCY)
        except Exception:
            return
        for msg_id, fields in msgs:
            if fields and not self.stopping.is_set():
                await self.sem.acquire()
                self._spawn(msg_id, fields)

    async def run(self, once: bool = False) -> None:
        await ensure_group(self.r)
        last_claim = 0.0
        while not self.stopping.is_set():
            if time.monotonic() - last_claim > 30:
                await self.reclaim()
                last_claim = time.monotonic()
            await self.sem.acquire()  # only read when we have a free slot
            self.sem.release()
            free = self.sem._value  # noqa: SLF001 - number of free slots
            resp = await self.r.xreadgroup(GROUP, self.consumer, {STREAM: ">"}, count=max(free, 1), block=2000)
            for _, entries in resp or []:
                for msg_id, fields in entries:
                    await self.sem.acquire()
                    self._spawn(msg_id, fields)
            if once:  # used by tests: process one batch and return
                await asyncio.gather(*self.running, return_exceptions=True)
                break
        if self.running:
            log.info("draining %d running tasks", len(self.running))
            await asyncio.gather(*self.running, return_exceptions=True)


async def main() -> None:
    start_http_server(int(os.environ.get("METRICS_PORT", "9100")))
    r = aioredis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    w = Worker(r)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, w.stopping.set)
    log.info("worker %s started, concurrency=%d", w.consumer, CONCURRENCY)
    await w.run()
    log.info("worker %s stopped cleanly", w.consumer)


if __name__ == "__main__":
    asyncio.run(main())
