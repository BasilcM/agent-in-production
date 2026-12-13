"""Model routing: send each request to the cheapest model that can do it.

Most production traffic is easy. Routing easy work to a small model and
escalating only when needed is usually the single biggest cost lever.
Swap the keyword heuristic for a small classifier once you have data.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

HARD_HINTS = ("plan", "design", "architect", "analy", "compare", "refactor", "debug", "why", "strategy", "trade-off")


@dataclass(frozen=True)
class ModelTiers:
    fast: str = os.environ.get("MODEL_FAST", "claude-haiku-5-5")
    balanced: str = os.environ.get("MODEL_BALANCED", "claude-sonnet-5-5")
    frontier: str = os.environ.get("MODEL_FRONTIER", "claude-opus-5-5")


def difficulty(task: str) -> int:
    """0 = easy, 1 = medium, 2 = hard."""
    text = task.lower()
    hints = sum(h in text for h in HARD_HINTS)
    if hints >= 3 or len(task) > 4_000:
        return 2
    if hints >= 1 or len(task) > 1_500:
        return 1
    return 0


def route(task: str, tiers: ModelTiers | None = None, attempt: int = 0) -> str:
    """Pick a model. Each failed attempt escalates one tier."""
    tiers = tiers or ModelTiers()
    ladder = [tiers.fast, tiers.balanced, tiers.frontier]
    return ladder[min(difficulty(task) + attempt, 2)]
