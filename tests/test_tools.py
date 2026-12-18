import pytest

from app.tools import run_tool
from app.tools.calculator import calculator
from app.tools.knowledge import INDEX


def test_calculator_exact():
    assert calculator("125000 * 18 / 100").endswith("= 22500")
    assert calculator("sqrt(144) + 2^3").endswith("= 20")


def test_calculator_blocks_code():
    r = run_tool("calculator", {"expression": "__import__('os').system('dir')"})
    assert not r["ok"]


def test_sql_read_only():
    assert run_tool("sql_query", {"query": "SELECT COUNT(*) FROM orders"})["output"].splitlines()[1] == "600"
    for bad in ("DELETE FROM orders", "SELECT 1; DROP TABLE orders", "UPDATE orders SET amount=0"):
        assert not run_tool("sql_query", {"query": bad})["ok"]


def test_rag_finds_policy():
    hits = INDEX.search("paid leave days per year")
    assert hits and hits[0]["source"] == "employee_handbook.md" and "18 days" in hits[0]["text"]


def test_unknown_tool_is_observation_not_crash():
    assert not run_tool("rm_rf", {})["ok"]
