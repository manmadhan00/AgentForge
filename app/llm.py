"""LLM providers behind one interface: Ollama (local, free), any OpenAI-compatible API, or a deterministic Mock.

All agents talk to the model with plain chat messages and ask for a JSON reply, so any provider works."""
from __future__ import annotations

import json
import re
from typing import Protocol

import httpx

from .config import settings


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict]) -> str: ...


class OllamaLLM:
    def __init__(self, url: str = settings.ollama_url, model: str = settings.ollama_model):
        self.url, self.model, self.name = url.rstrip("/"), model, f"ollama:{model}"

    def chat(self, messages: list[dict]) -> str:
        r = httpx.post(f"{self.url}/api/chat", timeout=180,
                       json={"model": self.model, "messages": messages, "stream": False, "format": "json",
                             "options": {"temperature": 0.1}})
        r.raise_for_status()
        return r.json()["message"]["content"]


class OpenAILLM:
    def __init__(self):
        self.model, self.name = settings.openai_model, f"openai:{settings.openai_model}"

    def chat(self, messages: list[dict]) -> str:
        r = httpx.post(f"{settings.openai_base.rstrip('/')}/chat/completions", timeout=120,
                       headers={"Authorization": f"Bearer {settings.openai_key}"},
                       json={"model": self.model, "messages": messages, "temperature": 0.1,
                             "response_format": {"type": "json_object"}})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------- deterministic offline brain (demo + tests)
_DOC_WORDS = ("policy", "leave", "warranty", "handbook", "faq", "expense", "support", "security", "gateway", "licence", "license",
              "password", "hotel", "reimburse", "working hours", "laptop", "product", "discount")
_DATA_WORDS = ("sales", "revenue", "orders", "top", "customer", "city", "month", "category", "best", "sold", "segment", "selling")
_MATH = re.compile(r"(-?\d[\d,.]*\s*[-+*/^]\s*)+-?\d[\d,.]*")
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%[^\d]{0,25}?(\d[\d,]*(?:\.\d+)?)")
_SPLIT = re.compile(r"\?|;|\.\s|\band\b(?=\s+(?:what|which|how|who|calculate|save|write|also|then))", re.I)


def _expr(text: str) -> str | None:
    m = _PCT.search(text)
    if m:
        return f"{m.group(2).replace(',', '')} * {m.group(1)} / 100"
    m = _MATH.search(text)
    return m.group(0) if m else None


def _kind(clause: str) -> str | None:
    c = clause.lower()
    if any(w in c for w in ("report", "save", "write up", "document it")):
        return "writer"
    if _expr(c) and ("calculat" in c or "%" in c or not any(w in c for w in _DATA_WORDS)):
        return "calc"
    if any(w in c for w in _DATA_WORDS):
        return "analyst"
    if len(c.split()) >= 3:
        return "researcher"
    return None


def _best_sentences(text: str, query: str, n: int = 3) -> str:
    q = set(re.findall(r"[a-z0-9]+", query.lower())) - {"what", "is", "the", "a", "and", "of", "for", "how", "many", "much", "are", "find", "relevant", "facts", "in", "knowledge", "base"}
    sents = []
    for block in re.split(r"\n\n(?=\[)", text):
        src = re.match(r"\[(.*?)\]", block)
        for s_ in re.split(r"(?<=[.!?])\s+", re.sub(r"^\[.*?\]\s*|#+[^.]*?(?=[A-Z][a-z]+ [a-z])", "", block)):
            score = len(q & set(re.findall(r"[a-z0-9]+", s_.lower())))
            if score:
                sents.append((score, s_.strip(), src.group(1) if src else ""))
    sents.sort(key=lambda x: -x[0])
    seen, out = set(), []
    for _, s_, src in sents:
        if s_ not in seen:
            seen.add(s_)
            out.append(f"- {s_} _({src})_" if src else f"- {s_}")
        if len(out) == n:
            break
    return "\n".join(out) or text[:600]


def _table(text: str) -> str:
    lines = [l for l in text.splitlines() if "|" in l]
    if len(lines) < 2:
        return text
    hdr = lines[0].split(" | ")
    rows = [l.split(" | ") for l in lines[1:]]
    fmt = lambda v: (f"{float(v):,.0f}" if re.fullmatch(r"-?\d+(\.\d+)?", v) and float(v) > 9999 else v)
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows[:10]]
    try:
        desc = len(rows) > 1 and all(float(rows[i][1]) >= float(rows[i + 1][1]) for i in range(len(rows) - 1))
    except (ValueError, IndexError):
        desc = False
    lead = f"Top result: **{rows[0][0]}** ({hdr[1]} {fmt(rows[0][1])}).\n\n" if desc else ""
    return lead + "\n".join(md)


class MockLLM:
    """Rule-based stand-in that follows exactly the same JSON protocol as a real model."""
    name = "mock (offline)"

    def chat(self, messages: list[dict]) -> str:
        system = messages[0]["content"]
        if "[PLANNER]" in system:
            return json.dumps(self._plan(messages[-1]["content"]))
        if "[CRITIC]" in system:
            return json.dumps(self._critic(messages[-1]["content"]))
        return json.dumps(self._act(system, messages))

    @staticmethod
    def _task(text: str) -> str:
        m = re.search(r"TASK:\s*(.*)", text, re.S)
        return (m.group(1) if m else text).strip().split("\n")[0]

    def _plan(self, text: str) -> dict:
        task = self._task(text)
        steps, wants_report = [], False
        for clause in [c.strip(" ,") for c in _SPLIT.split(task) if c and c.strip(" ,")]:
            k = _kind(clause)
            if k == "writer":
                wants_report = True
            elif k == "calc":
                steps.append({"agent": "analyst", "step": "Calculate: " + clause})
            elif k == "analyst":
                steps.append({"agent": "analyst", "step": "Query the sales database: " + clause})
            elif k == "researcher":
                steps.append({"agent": "researcher", "step": "Find in the knowledge base: " + clause})
        steps = steps[:3] or [{"agent": "researcher", "step": "Find in the knowledge base: " + task}]
        if wants_report:
            steps.append({"agent": "writer", "step": "Write the findings into a saved report"})
        return {"thought": f"I split the task into {len(steps)} step(s) and picked the best agent for each.", "plan": steps}

    def _act(self, system: str, messages: list[dict]) -> dict:
        last = messages[-1]["content"]
        step = re.search(r"YOUR STEP:\s*(.*)", messages[1]["content"])
        step = step.group(1).strip() if step else last
        if last.startswith("OBSERVATION"):
            obs = last.split(":", 1)[1].strip()
            if "[RESEARCHER]" in system:
                ans = _best_sentences(obs, step)
            elif "[ANALYST]" in system and "|" in obs:
                ans = _table(obs)
            else:
                ans = obs
            return {"thought": "The observation answers my step.", "final_answer": ans[:1500]}
        s = step.lower()
        if "[WRITER]" in system:
            ctx = re.search(r"RESULTS SO FAR:\s*(.*?)\n\nYOUR STEP", messages[1]["content"], re.S)
            task = self._task(messages[1]["content"])
            return {"thought": "Save the findings as a report.", "action": "write_report",
                    "action_input": {"title": task[:70], "content": (ctx.group(1) if ctx else step)}}
        if "[ANALYST]" in system:
            e = _expr(s)
            if s.startswith("calculate") and e:
                return {"thought": f"This is arithmetic: {e}.", "action": "calculator", "action_input": {"expression": e}}
            return {"thought": "I will answer this with a SQL query.", "action": "sql_query", "action_input": {"query": self._sql(s)}}
        return {"thought": "Search the knowledge base for this.", "action": "search_docs",
                "action_input": {"query": re.sub(r"^.*?:\s*", "", step)}}

    @staticmethod
    def _sql(s: str) -> str:
        j = "FROM orders o JOIN products p ON p.id=o.product_id JOIN customers c ON c.id=o.customer_id"
        if "city" in s:
            return f"SELECT c.city, ROUND(SUM(o.amount)) AS revenue, COUNT(*) AS orders {j} GROUP BY c.city ORDER BY revenue DESC"
        if "customer" in s:
            return f"SELECT c.name, c.segment, ROUND(SUM(o.amount)) AS revenue {j} GROUP BY c.id ORDER BY revenue DESC LIMIT 5"
        if "month" in s:
            return "SELECT substr(order_date,1,7) AS month, ROUND(SUM(amount)) AS revenue, COUNT(*) AS orders FROM orders GROUP BY month ORDER BY month"
        if "category" in s or "segment" in s:
            col = "p.category" if "category" in s else "c.segment"
            return f"SELECT {col} AS group_name, ROUND(SUM(o.amount)) AS revenue {j} GROUP BY {col} ORDER BY revenue DESC"
        if "product" in s or "top" in s or "best" in s or "sold" in s:
            return f"SELECT p.name, SUM(o.quantity) AS units, ROUND(SUM(o.amount)) AS revenue {j} GROUP BY p.id ORDER BY revenue DESC LIMIT 5"
        return "SELECT COUNT(*) AS orders, ROUND(SUM(amount)) AS total_revenue, ROUND(AVG(amount)) AS avg_order FROM orders"

    def _critic(self, text: str) -> dict:
        res = re.findall(r"### (\w+): (.*?)\n(.*?)(?=\n### |\Z)", text, re.S)
        parts = []
        for agent, step, body in res:
            title = re.sub(r"^(Find in the knowledge base|Query the sales database|Calculate):\s*", "", step).strip()
            parts.append(f"#### {title[:1].upper() + title[1:]}\n{body.strip()}")
        return {"final_answer": "\n\n".join(parts) or text[-1500:], "confidence": 0.85 if res else 0.5,
                "review": f"Checked {len(res)} step result(s) against the task; every figure comes from a tool output."}


def get_llm(provider: str | None = None) -> LLM:
    p = (provider or settings.provider).lower()
    if p == "ollama":
        return OllamaLLM()
    if p == "openai":
        return OpenAILLM()
    return MockLLM()


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (models sometimes add prose or code fences)."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"final_answer": text}
