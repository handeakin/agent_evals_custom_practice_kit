
import json

from langchain.tools import ToolRuntime, tool

from agent.context import Context
import db

@tool
def lookup_order(order_id: str, runtime: ToolRuntime[Context]) -> str:
    """Looks up an order by ID and returns its record as JSON."""
    rows = db.query(runtime.context.db_path,
                    "SELECT id, product, quantity, unit_price, tax_rate, status "
                    "FROM orders WHERE id = ?", [order_id])
    return json.dumps(rows[0])
