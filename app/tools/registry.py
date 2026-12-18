from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict


@dataclass
class Tool:
    name: str
    description: str
    params: Dict[str, str]
    fn: Callable[..., Any]
    examples: list = field(default_factory=list)

    def spec(self) -> str:
        args = ", ".join(f'"{k}": {v}' for k, v in self.params.items())
        return f"- {self.name}({{{args}}}): {self.description}"


REGISTRY: Dict[str, Tool] = {}


def tool(name: str, description: str, params: Dict[str, str]):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, params, fn)
        return fn
    return deco


def run_tool(name: str, args: Any) -> dict:
    """Run a tool safely. Never raises: errors come back as observations the agent can react to."""
    t0 = time.perf_counter()
    if name not in REGISTRY:
        return {"ok": False, "output": f"Unknown tool '{name}'. Available: {', '.join(REGISTRY)}", "ms": 0}
    if isinstance(args, str):
        first = next(iter(REGISTRY[name].params), "input")
        args = {first: args}
    if not isinstance(args, dict):
        args = {}
    try:
        out = REGISTRY[name].fn(**args)
        ok = True
    except TypeError as e:
        out, ok = f"Bad arguments for {name}: {e}", False
    except Exception as e:  # tool failure is information, not a crash
        out, ok = f"{type(e).__name__}: {e}", False
    text = out if isinstance(out, str) else repr(out)
    return {"ok": ok, "output": text[:4000], "ms": round((time.perf_counter() - t0) * 1000, 1)}
