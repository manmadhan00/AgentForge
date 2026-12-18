import json

from app.agents import Orchestrator
from app.llm import MockLLM, parse_json


def events(task):
    return list(Orchestrator(MockLLM()).run(task))


def test_multi_step_plan_routes_to_specialists():
    ev = events("Which city gives the most revenue and what is 18% GST on 125000? Save a report.")
    plan = next(e for e in ev if e["type"] == "plan")["steps"]
    assert [s["agent"] for s in plan] == ["analyst", "analyst", "writer"]
    calls = [e["tool"] for e in ev if e["type"] == "tool_call"]
    assert calls == ["sql_query", "calculator", "write_report"]
    final = ev[-1]
    assert final["type"] == "final" and "Bengaluru" in final["answer"] and "22500" in final["answer"]


def test_rag_answer_cites_source():
    final = events("What is the leave policy for employees?")[-1]
    assert "18 days" in final["answer"] and "employee_handbook.md" in final["answer"]


class BadToolLLM:
    """Model that keeps calling a tool its role may not use: the loop must stop at the step limit."""
    name = "bad"

    def chat(self, messages):
        if "[PLANNER]" in messages[0]["content"]:
            return json.dumps({"plan": [{"agent": "researcher", "step": "x"}]})
        if "[CRITIC]" in messages[0]["content"]:
            return json.dumps({"final_answer": "done"})
        return json.dumps({"thought": "try sql", "action": "sql_query", "action_input": {"query": "SELECT 1"}})


def test_guardrail_blocks_tools_outside_role():
    ev = list(Orchestrator(BadToolLLM(), max_steps=3).run("anything"))
    assert not any(e["type"] == "tool_call" for e in ev)
    assert any(e["type"] == "observation" and "not available" in e["text"] for e in ev)
    assert ev[-1]["type"] == "final"


def test_parse_json_handles_messy_model_output():
    assert parse_json('Sure! ```json\n{"final_answer": "ok"}\n```')["final_answer"] == "ok"
    assert parse_json("plain text")["final_answer"] == "plain text"
