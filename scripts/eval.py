"""Minimal agent eval: run the same tasks against several models, compare.

python scripts/eval.py --models claude-haiku-5-5,claude-sonnet-5-5 --provider anthropic
python scripts/eval.py --provider scripted            # offline smoke test

Each line of evals/tasks.jsonl:
  {"task": "...", "expect_contains": ["256"], "expect_tool": "calculator"}
Reports success rate, tokens per task and latency percentiles per model.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import Agent, Budget, build_provider  # noqa: E402


def passed(case: dict, res) -> bool:
    if res.status != "done":
        return False
    answer = res.answer.lower()
    if any(s.lower() not in answer for s in case.get("expect_contains", [])):
        return False
    if case.get("expect_tool"):
        used = {m.get("name") for m in res.messages if m["role"] == "tool"}
        if case["expect_tool"] not in used:
            return False
    return True


async def run_model(model: str, cases: list[dict], provider_kind: str, concurrency: int) -> dict:
    provider = build_provider(provider_kind)
    sem = asyncio.Semaphore(concurrency)
    rows = []

    async def one(case):
        async with sem:
            t0 = time.perf_counter()
            res = await Agent(provider, model=model, budget=Budget(max_steps=6)).run(case["task"])
            rows.append({"ok": passed(case, res), "s": time.perf_counter() - t0,
                         "tok": res.usage.input_tokens + res.usage.output_tokens})

    await asyncio.gather(*(one(c) for c in cases))
    lat = sorted(r["s"] for r in rows)
    return {
        "model": model,
        "success": sum(r["ok"] for r in rows) / len(rows),
        "tokens_per_task": statistics.mean(r["tok"] for r in rows),
        "p50_s": lat[len(lat) // 2],
        "p95_s": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
    }


async def main(a):
    cases = [json.loads(l) for l in Path(a.tasks).read_text().splitlines() if l.strip()]
    print(f"{len(cases)} tasks\n")
    print(f"{'model':28} {'success':>8} {'tokens/task':>12} {'p50 s':>7} {'p95 s':>7}")
    for m in a.models.split(","):
        r = await run_model(m, cases, a.provider, a.concurrency)
        print(f"{r['model']:28} {r['success']:>8.0%} {r['tokens_per_task']:>12.0f} {r['p50_s']:>7.2f} {r['p95_s']:>7.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="evals/tasks.jsonl")
    p.add_argument("--models", default="claude-haiku-5-5,claude-sonnet-5-5")
    p.add_argument("--provider", default="scripted")
    p.add_argument("--concurrency", type=int, default=8)
    asyncio.run(main(p.parse_args()))
