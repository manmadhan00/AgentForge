"""Read-only analytics over a SQLite sales database (seeded with realistic demo data on first run)."""
from __future__ import annotations

import random
import re
import sqlite3
from datetime import date, timedelta

from ..config import SALES_DB
from .registry import tool

SCHEMA = """
CREATE TABLE products(id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT, city TEXT, segment TEXT);
CREATE TABLE orders(id INTEGER PRIMARY KEY, order_date TEXT, customer_id INTEGER, product_id INTEGER, quantity INTEGER, amount REAL);
"""


def seed(path=SALES_DB) -> None:
    if path.exists():
        return
    rnd = random.Random(42)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    products = [("Smart Sensor Kit", "IoT", 2499), ("Edge Gateway", "IoT", 8999), ("Vision Camera", "IoT", 5999),
                ("Analytics Pro Licence", "Software", 14999), ("Chatbot Starter", "Software", 4999),
                ("Cloud Storage 1TB", "Cloud", 1999), ("GPU Hours Pack", "Cloud", 9999), ("Support Plan", "Services", 6999)]
    con.executemany("INSERT INTO products(name,category,price) VALUES(?,?,?)", products)
    cities = ["Chennai", "Coimbatore", "Erode", "Bengaluru", "Hyderabad", "Mumbai", "Pune", "Delhi"]
    segs = ["Enterprise", "SMB", "Startup"]
    custs = [(f"{n} {s}", rnd.choice(cities), rnd.choice(segs)) for n in
             ["Apex", "Bluewave", "Crest", "Delta", "Evergreen", "Fusion", "Granite", "Horizon", "Ionic", "Jade",
              "Kinetic", "Lumen", "Matrix", "Nimbus", "Orbit", "Pinnacle"] for s in ["Tech"]]
    con.executemany("INSERT INTO customers(name,city,segment) VALUES(?,?,?)", custs)
    start = date(2026, 1, 1)
    rows = []
    for _ in range(600):
        pid = rnd.randint(1, len(products))
        q = rnd.randint(1, 12)
        d = start + timedelta(days=rnd.randint(0, 349))
        rows.append((d.isoformat(), rnd.randint(1, len(custs)), pid, q, q * products[pid - 1][2]))
    con.executemany("INSERT INTO orders(order_date,customer_id,product_id,quantity,amount) VALUES(?,?,?,?,?)", rows)
    con.commit()
    con.close()


seed()

_ALLOWED = re.compile(r"^\s*(select|with)\b", re.I)
_FORBID = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|pragma|replace|vacuum)\b", re.I)


@tool("describe_database", "Show the tables and columns of the sales database.", {})
def describe_database() -> str:
    con = sqlite3.connect(f"file:{SALES_DB}?mode=ro", uri=True)
    out = []
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        cols = ", ".join(f"{c[1]} {c[2]}" for c in con.execute(f"PRAGMA table_info({t})"))
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        out.append(f"{t}({cols}) -- {n} rows")
    con.close()
    return "\n".join(out)


@tool("sql_query", "Run a read-only SQL SELECT on the sales database (tables: products, customers, orders). Returns up to 25 rows.",
      {"query": "string"})
def sql_query(query: str) -> str:
    q = query.strip().rstrip(";")
    if not _ALLOWED.match(q) or _FORBID.search(q) or ";" in q:
        raise PermissionError("Only a single read-only SELECT statement is allowed.")
    con = sqlite3.connect(f"file:{SALES_DB}?mode=ro", uri=True)
    try:
        cur = con.execute(q)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(25)
    finally:
        con.close()
    lines = [" | ".join(cols)] + [" | ".join(str(round(v, 2)) if isinstance(v, float) else str(v) for v in r) for r in rows]
    return "\n".join(lines) if rows else "Query returned no rows."
