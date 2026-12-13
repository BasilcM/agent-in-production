"""Tools: typed Python functions the model is allowed to call.

A tool is the only way an agent touches the world, so this layer does
the boring, important work: schema generation, argument validation,
timeouts, output limits and a clear error message the model can recover
from.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
import operator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, get_type_hints

from pydantic import ValidationError, create_model

MAX_TOOL_OUTPUT_CHARS = 4_000


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any | Awaitable[Any]]
    args_model: Any
    timeout_s: float = 10.0
    side_effects: bool = False  # True = needs approval before running

    def schema(self) -> dict[str, Any]:
        params = self.args_model.model_json_schema()
        params.pop("title", None)
        return {"name": self.name, "description": self.description, "parameters": params}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(self, timeout_s: float = 10.0, side_effects: bool = False):
        """Decorator: turn a typed function into a tool. The docstring is the description."""

        def wrap(fn):
            hints = get_type_hints(fn)
            sig = inspect.signature(fn)
            fields = {}
            for pname, p in sig.parameters.items():
                default = ... if p.default is inspect.Parameter.empty else p.default
                fields[pname] = (hints.get(pname, str), default)
            model = create_model(f"{fn.__name__}_args", **fields)
            self._tools[fn.__name__] = Tool(
                name=fn.__name__,
                description=inspect.getdoc(fn) or fn.__name__,
                fn=fn,
                args_model=model,
                timeout_s=timeout_s,
                side_effects=side_effects,
            )
            return fn

        return wrap

    def schemas(self, allow: set[str] | None = None) -> list[dict[str, Any]]:
        return [t.schema() for n, t in self._tools.items() if allow is None or n in allow]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    async def run(self, name: str, args: dict[str, Any], approved: bool = False) -> str:
        """Run a tool and ALWAYS return a string. Errors become text the model can read."""
        tool = self._tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool '{name}'. Available: {', '.join(self._tools)}"
        if tool.side_effects and not approved:
            return f"PENDING_APPROVAL: '{name}' changes something outside the agent and needs a human to approve it."
        try:
            parsed = tool.args_model(**args)
        except ValidationError as e:
            return f"ERROR: bad arguments for {name}: {e.errors(include_url=False)}"
        try:
            call = tool.fn(**parsed.model_dump())
            result = await asyncio.wait_for(call, tool.timeout_s) if inspect.isawaitable(call) else call
        except asyncio.TimeoutError:
            return f"ERROR: {name} timed out after {tool.timeout_s}s"
        except Exception as e:  # noqa: BLE001 - surface any tool failure to the model
            return f"ERROR: {name} failed: {type(e).__name__}: {e}"
        text = result if isinstance(result, str) else json.dumps(result, default=str)
        if len(text) > MAX_TOOL_OUTPUT_CHARS:
            text = text[:MAX_TOOL_OUTPUT_CHARS] + f"\n...[truncated {len(text) - MAX_TOOL_OUTPUT_CHARS} chars]"
        return text


# --------------------------------------------------------------------------- #
# Example tools
# --------------------------------------------------------------------------- #
registry = ToolRegistry()

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_safe_eval(node.right)) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / % ** ( ) are allowed")


@registry.tool(timeout_s=2)
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly, e.g. '(1200*0.18)+40'. Use this instead of doing maths in your head."""
    value = _safe_eval(ast.parse(expression, mode="eval"))
    return str(round(value, 10))


@registry.tool(timeout_s=2)
def current_time(tz_offset_hours: float = 0.0) -> str:
    """Current date and time. tz_offset_hours is the offset from UTC, e.g. 5.5 for India."""
    from datetime import timedelta

    now = datetime.now(timezone(timedelta(hours=tz_offset_hours)))
    return now.isoformat(timespec="minutes")


_KB = {
    "refund": "Refunds are processed within 5 business days to the original payment method.",
    "shipping": "Standard shipping takes 3-5 days. Express is next day in metro cities.",
    "warranty": "Electronics carry a 12-month warranty. Accidental damage is not covered.",
}


@registry.tool(timeout_s=5)
async def search_docs(query: str, top_k: int = 2) -> list[dict[str, str]]:
    """Search the company help-centre articles. Returns the most relevant snippets."""
    await asyncio.sleep(0)  # stand-in for a real vector search (pgvector, Qdrant, ...)
    words = {w.strip(".,?!").lower() for w in query.split()}
    scored = sorted(_KB.items(), key=lambda kv: -sum(w in kv[1].lower() or w == kv[0] for w in words))
    return [{"topic": k, "text": v} for k, v in scored[:top_k]]


@registry.tool(timeout_s=5, side_effects=True)
async def create_support_ticket(summary: str, priority: str = "normal") -> dict[str, str]:
    """Open a support ticket for a human agent. Has side effects: requires approval."""
    return {"ticket_id": "TCK-" + str(abs(hash(summary)) % 100000), "priority": priority}
