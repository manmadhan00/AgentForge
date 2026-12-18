"""AgentForge API + web UI. Start with:  uvicorn app.main:app --reload"""
from __future__ import annotations

import json
import re

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import memory
from .agents import Orchestrator
from .config import DOCS, ROOT, WORKSPACE, settings
from .llm import get_llm
from .tools import REGISTRY
from .tools.knowledge import INDEX

app = FastAPI(title="AgentForge", version="1.0.0",
              description="Multi-agent AI workflow platform: planner, tool-using specialists, critic, RAG and SQL.")
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


class RunIn(BaseModel):
    task: str = Field(min_length=3, max_length=2000)
    provider: str | None = Field(default=None, description="mock | ollama | openai")


@app.get("/")
def home():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "provider": settings.provider, "tools": list(REGISTRY), "chunks": len(INDEX.chunks)}


@app.get("/api/tools")
def tools():
    return [{"name": t.name, "description": t.description, "params": t.params} for t in REGISTRY.values()]


@app.post("/api/run")
def run(body: RunIn):
    """Server-Sent Events stream of the whole multi-agent run."""
    orch = Orchestrator(get_llm(body.provider))
    run_id = memory.new_run(body.task, orch.llm.name)

    def stream():
        for i, ev in enumerate(orch.run(body.task)):
            ev["run_id"] = run_id
            memory.add_event(run_id, i, ev)
            yield f"data: {json.dumps(ev)}\n\n"
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/runs")
def runs():
    return memory.list_runs()


@app.get("/api/runs/{run_id}")
def run_detail(run_id: int):
    r = memory.get_run(run_id)
    if not r:
        raise HTTPException(404, "Run not found")
    return r


@app.get("/api/docs")
def docs():
    return [{"name": p.name, "kb": round(p.stat().st_size / 1024, 1)} for p in sorted(DOCS.glob("*")) if p.is_file()]


@app.post("/api/docs")
async def upload(file: UploadFile = File(...)):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", file.filename or "doc.txt")
    if not name.lower().endswith((".md", ".txt", ".pdf")):
        raise HTTPException(400, "Upload .pdf, .md or .txt")
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Max 10 MB")
    (DOCS / name).write_bytes(data)
    return {"ok": True, "name": name, "chunks": INDEX.build()}


@app.get("/api/reports")
def reports():
    return [p.name for p in sorted(WORKSPACE.glob("*.md"), reverse=True)]


@app.get("/api/reports/{name}")
def report(name: str):
    p = WORKSPACE / name
    if p.parent != WORKSPACE or not p.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(p, media_type="text/markdown")
