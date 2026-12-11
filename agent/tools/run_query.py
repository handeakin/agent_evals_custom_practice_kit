
from langchain.tools import tool, ToolRuntime
from agent.context import Context
import db
import json


@tool
def run_sql(query: str, runtime: ToolRuntime[Context]) -> str:
    """Runs a SQL query."""
    # The connection is READ-ONLY (db.query), so the model can never change data.
    return json.dumps(db.query(runtime.context.db_path, query))