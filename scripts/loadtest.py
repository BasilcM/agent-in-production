"""Tiny async load generator - no extra dependencies beyond httpx.

python scripts/loadtest.py --url http://localhost:8080 --tasks 400 --concurrency 50
Submits async tasks, then polls until all are finished, and prints
throughput and latency percentiles.
"""
import argparse
import asyncio
import statistics
import time

import httpx


async def main(url: str, n: int, concurrency: int, key: str) -> None:
    headers = {"Authorization": f"Bearer {key}"}
    sem = asyncio.Semaphore(concurrency)
    submit_codes: dict[int, int] = {}
    created: dict[str, float] = {}

    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=30) as c:
        async def submit(i):
            async with sem:
                r = await c.post("/v1/tasks", json={"task": f"what is {i}*3+1"})
                submit_codes[r.status_code] = submit_codes.get(r.status_code, 0) + 1
                if r.status_code == 202:
                    created[r.json()["task_id"]] = time.perf_counter()

        t0 = time.perf_counter()
        await asyncio.gather(*(submit(i) for i in range(n)))
        submit_s = time.perf_counter() - t0
        print(f"submitted {n} tasks in {submit_s:.1f}s  codes={submit_codes}")

        latencies, pending = [], set(created)
        while pending:
            await asyncio.sleep(0.5)
            async def check(tid):
                async with sem:
                    r = await c.get(f"/v1/tasks/{tid}")
                    if r.json().get("status") in ("done", "failed", "budget_exceeded", "needs_approval"):
                        latencies.append(time.perf_counter() - created[tid])
                        pending.discard(tid)
            await asyncio.gather(*(check(t) for t in list(pending)))
        total = time.perf_counter() - t0
        q = statistics.quantiles(latencies, n=100)
        print(f"finished {len(latencies)} tasks in {total:.1f}s -> {len(latencies)/total:.1f} tasks/s")
        print(f"task latency p50={q[49]:.1f}s p95={q[94]:.1f}s max={max(latencies):.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--tasks", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=50)
    p.add_argument("--key", default="dev-key")
    a = p.parse_args()
    asyncio.run(main(a.url, a.tasks, a.concurrency, a.key))
