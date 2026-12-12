import os

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_google_genai import ChatGoogleGenerativeAI

from agent.context import Context
from agent.schema import Answer
from agent.tools.evaluate import evaluate
from agent.tools.lookup_order import lookup_order
from agent.tools.search_docs import search_docs
from agent.tools.utils import tool_contract


MODEL = os.environ.get("GEMINI_MODEL", "gemma-4-26b-a4b-it")
TEMPERATURE = 0.7

# LangGraph's "recursion_limit": the most graph steps one run may take.
# Every model call is one step and every tool run is one step.
# If a run needs more steps, LangGraph raises GraphRecursionError.
MAX_STEPS = 10

PROMPTS = {
    "v0": """You are a helpful customer support assistant for an online electronics store.
Be friendly and thorough in your responses. Use the tools available to you when helpful.""",

    "v1": """You are a support assistant for an electronics store.
            Every fact in your answer must come from a tool result. Never guess.
            If a tool returns ok=false, follow its error "hint":
            - invalid_input: fix your input and try once more.
            - not_found / unavailable: tell the user plainly. Don't invent a value.
            Reply with only the final answer. If you can't find it, say so instead, e.g. "Order ORD-2077 not found".
        """,
}

PROMPT_VERSION = os.environ.get("PROMPT", "v1")
if PROMPT_VERSION not in PROMPTS:
    raise SystemExit(f"Unknown PROMPT={PROMPT_VERSION!r}. Choose one of: {', '.join(PROMPTS)}")
SYSTEM_PROMPT = PROMPTS[PROMPT_VERSION]



TOOLS = [lookup_order, evaluate, search_docs]

def build_agent():
    llm = ChatGoogleGenerativeAI(model=MODEL, temperature=TEMPERATURE)
    # The agent finishes by calling the Answer tool (agent/schema.py): outcome / value / reply.
    return create_agent(llm, TOOLS, system_prompt=SYSTEM_PROMPT, context_schema=Context,
                        middleware=[tool_contract], response_format=ToolStrategy(Answer))


if __name__ == "__main__":
    # Quick manual try:  python -m agent.main "What is the status of order ORD-1024?"
    import sys
    question = " ".join(sys.argv[1:]) or "Total for ORD-1010 with tax?"
    result = build_agent().invoke({"messages": [{"role": "user", "content": question}]},
                                  {"recursion_limit": MAX_STEPS}, context=Context())
    for message in result["messages"]:
        message.pretty_print()
    if result.get("structured_response"):
        print("\nStructured answer:", result["structured_response"])
