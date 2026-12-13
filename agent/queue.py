"""Task queue on Redis Streams.

Why a queue? Agent tasks take seconds to minutes and their cost is
unpredictable. If the API waited on them, every slow task would hold a
connection and one traffic spike would take the whole service down. With
a queue the API only accepts work, workers drain it at their own pace,
and the queue length becomes the signal you autoscale on.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

STREAM = "agent:tasks"
DEAD_LETTER = "agent:dead"
GROUP = "workers"
TASK_TTL_S = 24 * 3600


def task_key(task_id: str) -> str:
    return f"agent:task:{task_id}"


async def ensure_group(r) -> None:
    try:
        await r.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    except Exception as e:  # BUSYGROUP = already exists
        if "BUSYGROUP" not in str(e):
            raise


async def enqueue(r, task: str, user_id: str, idempotency_key: str | None = None,
                  approved_tools: list[str] | None = None) -> tuple[str, bool]:
    """Returns (task_id, created). Same idempotency key -> same task, no duplicate work."""
    if idempotency_key:
        existing = await r.get(f"agent:idem:{user_id}:{idempotency_key}")
        if existing:
            return (existing.decode() if isinstance(existing, bytes) else existing), False
    task_id = uuid.uuid4().hex
    if idempotency_key:
        ok = await r.set(f"agent:idem:{user_id}:{idempotency_key}", task_id, nx=True, ex=TASK_TTL_S)
        if not ok:  # lost a race with an identical request
            existing = await r.get(f"agent:idem:{user_id}:{idempotency_key}")
            return (existing.decode() if isinstance(existing, bytes) else existing), False
    now = time.time()
    await r.hset(task_key(task_id), mapping={
        "status": "queued", "task": task, "user_id": user_id, "created_at": now, "attempts": 0,
        "approved_tools": json.dumps(approved_tools or []),
    })
    await r.expire(task_key(task_id), TASK_TTL_S)
    await r.xadd(STREAM, {"task_id": task_id}, maxlen=100_000, approximate=True)
    return task_id, True


async def get_task(r, task_id: str) -> dict[str, Any] | None:
    raw = await r.hgetall(task_key(task_id))
    if not raw:
        return None
    d = {(k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v) for k, v in raw.items()}
    for f in ("result", "trace", "approved_tools"):
        if f in d:
            d[f] = json.loads(d[f])
    return d


async def backlog(r) -> int:
    """Messages waiting + messages in flight: the number KEDA scales on."""
    try:
        groups = await r.xinfo_groups(STREAM)
    except Exception:
        return 0
    for g in groups:
        name = g.get("name") or g.get(b"name")
        if (name.decode() if isinstance(name, bytes) else name) == GROUP:
            lag = g.get("lag") or g.get(b"lag") or 0
            pending = g.get("pending") or g.get(b"pending") or 0
            return int(lag or 0) + int(pending or 0)
    return 0
