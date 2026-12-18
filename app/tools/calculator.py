"""Safe arithmetic: parses the expression into an AST and evaluates only numeric operations."""
import ast
import math
import operator as op

from .registry import tool

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow,
        ast.Mod: op.mod, ast.FloorDiv: op.floordiv, ast.USub: op.neg, ast.UAdd: op.pos}
_FUNCS = {k: getattr(math, k) for k in ("sqrt", "log", "log10", "exp", "sin", "cos", "tan", "ceil", "floor")}
_FUNCS.update(abs=abs, round=round, min=min, max=max)
_CONST = {"pi": math.pi, "e": math.e}


def _ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        if isinstance(n.op, ast.Pow) and abs(_ev(n.right)) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_ev(n.operand))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS:
        return _FUNCS[n.func.id](*[_ev(a) for a in n.args])
    if isinstance(n, ast.Name) and n.id in _CONST:
        return _CONST[n.id]
    raise ValueError(f"unsupported expression element: {ast.dump(n)[:60]}")


@tool("calculator", "Evaluate a math expression exactly (+ - * / ** % sqrt log round, pi).",
      {"expression": "string"})
def calculator(expression: str) -> str:
    expr = expression.replace("^", "**").replace("×", "*").replace(",", "")
    val = _ev(ast.parse(expr, mode="eval").body)
    if isinstance(val, float) and val.is_integer():
        val = int(val)
    return f"{expression} = {round(val, 6) if isinstance(val, float) else val}"
