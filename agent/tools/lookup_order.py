
import json
import re

from langchain.tools import ToolRuntime, tool

from agent.context import Context
from agent.tools.utils import NotFound
from agent.tools.utils import InvalidInput
import db

@tool
def lookup_order(order_id: str, runtime: ToolRuntime[Context]) -> str:
    """Looks up an order by ID and returns its record as JSON."""
    digits = re.sub(r"\D", "", order_id)
    normalized = f"ORD-{digits}"
    rows = db.query(runtime.context.db_path,
                    "SELECT id, product, quantity, unit_price, tax_rate, status "
                    "FROM orders WHERE id = ?", [normalized])
    order = rows[0] if rows else None
    if not digits:
        raise InvalidInput(f"{order_id!r} is not an order ID. Expected something like ORD-1234.")
    if not order:
        raise NotFound(f"Order {normalized} not found.")
    
    return json.dumps(order)
