"""Multi-agent orchestration: Planner -> specialist ReAct agents (Researcher / Analyst / Writer) -> Critic.

Every stage emits structured events so the UI can stream the agent's reasoning, tool calls and results live."""
from __future__ import annotations

import json
import time
from typing import Iterator

from .config import settings
from .llm import LLM, get_llm, parse_json
from .tools import REGISTRY, run_tool

ROLES = {
    "researcher": ("[RESEARCHER] You find facts in the company knowledge base and quote the source.",
                   ["search_docs", "current_datetime"]),
    "analyst": ("[ANALYST] You answer data and number questions with SQL and exact calculations. "
                "Call describe_database first if you are unsure of the columns.",
                ["describe_database", "sql_query", "calculator"]),
    "writer": ("[WRITER] You turn findings into a clear Markdown report and save it.", ["write_report"]),
}

PLANNER = """[PLANNER] You are the planning agent of a multi-agent system.
Break the user's task into 1-4 ordered steps. Each step goes to one agent:
- researcher: company documents / policies / product facts
- analyst: sales database questions and calculations
- writer: save a report (only if the user asks for a report or document)
Reply ONLY with JSON: {"thought": "...", "plan": [{"agent": "researcher|analyst|writer", "step": "..."}]}"""

CRITIC = """[CRITIC] You review the work of the other agents and write the final answer for the user.
Use only facts from the step results. Be concise, use Markdown, keep numbers exact, mention sources.
Reply ONLY with JSON: {"final_answer": "...", "confidence": 0.0-1.0, "review": "what you checked"}"""


def executor_prompt(role: str) -> str:
    intro, tools = ROLES[role]
    specs = "\n".join(REGISTRY[t].spec() for t in tools)
    return f"""{intro}
You work step by step (ReAct). Tools you may use:
{specs}
Each reply must be ONLY one JSON object, either
{{"thought": "...", "action": "<tool name>", "action_input": {{...}}}}
or, when you have the answer for your step,
{{"thought": "...", "final_answer": "..."}}"""


def _ev(kind: str, **data) -> dict:
    return {"type": kind, "t": round(time.time(), 3), **data}


class Orchestrator:
    def __init__(self, llm: LLM | None = None, max_steps: int | None = None):
        self.llm = llm or get_llm()
        self.max_steps = max_steps or settings.max_steps

    def _ask(self, messages: list[dict]) -> dict:
        return parse_json(self.llm.chat(messages))

    def plan(self, task: str) -> list[dict]:
        out = self._ask([{"role": "system", "content": PLANNER}, {"role": "user", "content": f"TASK: {task}"}])
        steps = [s for s in out.get("plan", []) if isinstance(s, dict) and s.get("agent") in ROLES]
        return steps[:4] or [{"agent": "researcher", "step": task}]

    def execute(self, role: str, step: str, task: str, results: list[dict]) -> Iterator[dict]:
        so_far = "\n".join(f"- {r['step']}: {r['answer'][:600]}" for r in results) or "(none yet)"
        msgs = [{"role": "system", "content": executor_prompt(role)},
                {"role": "user", "content": f"TASK: {task}\n\nRESULTS SO FAR:\n{so_far}\n\nYOUR STEP: {step}"}]
        allowed = ROLES[role][1]
        for i in range(self.max_steps):
            out = self._ask(msgs)
            if out.get("thought"):
                yield _ev("thought", agent=role, text=str(out["thought"]))
            if "final_answer" in out and "action" not in out:
                yield _ev("step_answer", agent=role, text=str(out["final_answer"]))
                return
            action, args = out.get("action"), out.get("action_input", {})
            if action not in allowed:
                obs = {"ok": False, "output": f"Tool '{action}' is not available to the {role}. Use one of {allowed}.", "ms": 0}
            else:
                yield _ev("tool_call", agent=role, tool=action, args=args)
                obs = run_tool(action, args)
            yield _ev("observation", agent=role, tool=action, ok=obs["ok"], text=obs["output"], ms=obs["ms"])
            msgs.append({"role": "assistant", "content": json.dumps(out)})
            msgs.append({"role": "user", "content": f"OBSERVATION: {obs['output']}"})
        yield _ev("step_answer", agent=role, text="Stopped after the step limit; best partial result: " + msgs[-1]["content"][:800])

    def run(self, task: str) -> Iterator[dict]:
        t0 = time.time()
        yield _ev("start", task=task, model=self.llm.name)
        try:
            plan = self.plan(task)
            yield _ev("plan", steps=plan)
            results = []
            for n, s in enumerate(plan, 1):
                yield _ev("step_start", n=n, agent=s["agent"], step=s["step"])
                answer = ""
                for e in self.execute(s["agent"], s["step"], task, results):
                    if e["type"] == "step_answer":
                        answer = e["text"]
                    yield e
                results.append({"agent": s["agent"], "step": s["step"], "answer": answer})
            body = "\n".join(f"### {r['agent'].title()}: {r['step']}\n{r['answer']}" for r in results)
            final = self._ask([{"role": "system", "content": CRITIC},
                               {"role": "user", "content": f"TASK: {task}\n\nSTEP RESULTS:\n{body}"}])
            yield _ev("final", answer=str(final.get("final_answer", body)), confidence=final.get("confidence"),
                      review=final.get("review", ""), seconds=round(time.time() - t0, 2))
        except Exception as e:  # surface provider/network problems to the UI instead of dying silently
            yield _ev("error", text=f"{type(e).__name__}: {e}")
