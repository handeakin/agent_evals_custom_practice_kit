
from langchain.tools import ToolRuntime, tool
from agent.context import Context
import db


@tool
def search_docs(query: str, runtime: ToolRuntime[Context]) -> str:
    """Searches the help center documentation."""
    matches = db.query(runtime.context.db_path,
                       "SELECT title, text FROM docs WHERE instr(lower(text), lower(?)) > 0",
                       [query])
    if not matches:
        return "No results found."
    return "\n".join(f"[{doc['title']}] {doc['text']}" for doc in matches)