"""Benchmark the agent crew on a fixed task set.

    python -m eval.run_eval                 # offline mock brain
    python -m eval.run_eval --provider ollama   # your local model

Reports: tool-selection accuracy (right tools, right order), answer accuracy (expected facts present) and latency."""
import argparse
import json
import statistics
import time
from pathlib import Path

from app.agents import Orchestrator
from app.llm import get_llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="mock")
    args = ap.parse_args()
    tasks = json.loads((Path(__file__).parent / "tasks.json").read_text())
    orch = Orchestrator(get_llm(args.provider))
    tool_ok = ans_ok = 0
    times = []
    print(f"{'task':60} tools  answer  sec")
    for t in tasks:
        t0 = time.time()
        ev = list(orch.run(t["task"]))
        times.append(time.time() - t0)
        tools = [e["tool"] for e in ev if e["type"] == "tool_call"]
        final = next((e["answer"] for e in ev if e["type"] == "final"), "")
        ok1 = tools == t["tools"]
        ok2 = all(x.lower() in final.lower() for x in t["expect"])
        tool_ok += ok1
        ans_ok += ok2
        print(f"{t['task'][:58]:60} {'✓' if ok1 else '✗':5}  {'✓' if ok2 else '✗':6}  {times[-1]:.2f}")
    n = len(tasks)
    print(f"\nModel: {orch.llm.name}\nTool-selection accuracy: {tool_ok}/{n} ({100*tool_ok/n:.0f}%)\n"
          f"Answer accuracy: {ans_ok}/{n} ({100*ans_ok/n:.0f}%)\nMedian latency: {statistics.median(times):.2f}s")


if __name__ == "__main__":
    main()
