"""Tool registry: every tool the agents can call, with a JSON-schema style description."""
from .registry import REGISTRY, Tool, run_tool  # noqa: F401
from . import calculator, knowledge, sql, report, clock  # noqa: F401  (register tools)
