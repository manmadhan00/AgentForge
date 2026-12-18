"""Run history in SQLite: every task, every event, so past runs can be replayed and audited."""
from __future__ import annotations

import json
import sqlite3
import threading
import time

from .config import DB_PATH

_lock = threading.Lock()


def _con():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, task TEXT, model TEXT, answer TEXT, status TEXT, created REAL, seconds REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS events(run_id INTEGER, seq INTEGER, data TEXT)")
    return con


def new_run(task: str, model: str) -> int:
    with _lock, _con() as con:
        return con.execute("INSERT INTO runs(task,model,status,created) VALUES(?,?,?,?)", (task, model, "running", time.time())).lastrowid


def add_event(run_id: int, seq: int, ev: dict) -> None:
    with _lock, _con() as con:
        con.execute("INSERT INTO events VALUES(?,?,?)", (run_id, seq, json.dumps(ev)))
        if ev["type"] == "final":
            con.execute("UPDATE runs SET answer=?, status='done', seconds=? WHERE id=?", (ev["answer"], ev.get("seconds"), run_id))
        elif ev["type"] == "error":
            con.execute("UPDATE runs SET answer=?, status='error' WHERE id=?", (ev["text"], run_id))


def list_runs(limit: int = 30) -> list[dict]:
    with _lock, _con() as con:
        rows = con.execute("SELECT id,task,model,status,created,seconds FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(zip(("id", "task", "model", "status", "created", "seconds"), r)) for r in rows]


def get_run(run_id: int) -> dict | None:
    with _lock, _con() as con:
        r = con.execute("SELECT id,task,model,status,answer FROM runs WHERE id=?", (run_id,)).fetchone()
        if not r:
            return None
        evs = [json.loads(d) for (d,) in con.execute("SELECT data FROM events WHERE run_id=? ORDER BY seq", (run_id,))]
    return {**dict(zip(("id", "task", "model", "status", "answer"), r)), "events": evs}
