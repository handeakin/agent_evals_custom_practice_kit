import json
import sqlite3
from contextlib import closing
from pathlib import Path

DATA = Path(__file__).parent.parent / "dataset"   # orders.json, customers.json, docs.json
DEFAULT_PATH = Path(__file__).parent / "store.db"

SCHEMA = """CREATE TABLE orders (
    id          TEXT PRIMARY KEY,   -- e.g. 'ORD-1024'
    customer_id TEXT NOT NULL,      -- e.g. 'cust-dan'
    product     TEXT NOT NULL,
    quantity    INTEGER NOT NULL,
    unit_price  REAL NOT NULL,
    tax_rate    REAL NOT NULL,      -- e.g. 0.07 means 7%
    status      TEXT NOT NULL       -- processing, shipped, delivered, cancelled, returned
);
CREATE TABLE docs (
    title TEXT PRIMARY KEY,
    text  TEXT NOT NULL
);"""


def build(path=DEFAULT_PATH):
    """Create the database file from the JSON files (replacing any old one)."""
    path = Path(path)
    path.unlink(missing_ok=True)
    orders = json.loads((DATA / "orders.json").read_text())
    owner = {order_id: customer for customer, ids in
             json.loads((DATA / "customers.json").read_text()).items() for order_id in ids}
    docs = json.loads((DATA / "docs.json").read_text())
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
                         [(o["id"], owner[o["id"]], o["product"], o["quantity"],
                           o["unit_price"], o["tax_rate"], o["status"]) for o in orders])
        conn.executemany("INSERT INTO docs VALUES (?, ?)", [(d["title"], d["text"]) for d in docs])
        conn.commit()


def query(path, sql, params=()):
    """Run one SQL statement on a READ-ONLY connection. Returns a list of dicts (one per row).
    Use ? placeholders for values (params), never string formatting: that prevents SQL injection."""
    path = Path(path)
    if not path.exists():
        build(path)
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


if __name__ == "__main__":
    build()
    print(f"built {DEFAULT_PATH}\n\n{SCHEMA}\n")
    print("sample:", query(DEFAULT_PATH, "SELECT * FROM orders LIMIT 2"))
    print("orders per customer:", query(DEFAULT_PATH, "SELECT customer_id, COUNT(*) AS n FROM orders GROUP BY customer_id"))
