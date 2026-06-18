"""
tools.py
--------
Defines the tools the Financial Advisory Agent can call.

WHY TOOLS AT ALL?
LLMs are great at language and reasoning, but bad at:
  1. Precise arithmetic (e.g. compound interest over 30 years)
  2. Knowing "today's" facts (stock prices, news, current rates)

LangChain lets us wrap normal Python functions as "tools". The LLM
(Gemini) is given each tool's name, description, and argument schema.
During a conversation, if Gemini decides a tool is needed, it returns
a structured "function call" instead of plain text. LangChain's agent
executor then runs the actual Python function, feeds the result back
to Gemini, and Gemini continues reasoning with that real data.

This is "agentic function-calling": the LLM orchestrates, but
deterministic code does the actual work.
"""

import math
import time
from langchain.tools import tool
from duckduckgo_search import DDGS
from duckduckgo_search.exceptions import RatelimitException


@tool("financial_calculator")
def financial_calculator(expression: str) -> str:
    """
    Evaluates a mathematical/financial expression and returns the result.

    Use this for ANY numeric calculation: compound interest, ROI,
    percentage change, EMI, future value, present value, etc.

    The input must be a valid Python math expression using only numbers
    and these functions/operators: + - * / ** ( ) sqrt pow log exp

    Examples:
      "1000 * (1 + 0.07) ** 10"   -> future value of $1000 at 7% for 10 years
      "(1500 - 1000) / 1000 * 100" -> percentage return
    """
    # WHY a sandboxed eval?
    # We restrict the eval environment so the LLM (or a malicious prompt)
    # cannot execute arbitrary code (no imports, no builtins, no file/IO access).
    allowed_names = {
        "sqrt": math.sqrt,
        "pow": math.pow,
        "log": math.log,
        "exp": math.exp,
        "pi": math.pi,
        "e": math.e,
    }
    try:
        # Disable builtins entirely; only allow whitelisted math functions
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"Result: {result}"
    except Exception as exc:
        return f"Error evaluating expression '{expression}': {exc}"


@tool("web_search")
def web_search(query: str) -> str:
    """
    Searches the web for current, real-world information.

    Use this for: current stock prices, recent financial news,
    current interest rates, market trends, or any fact that may have
    changed after the model's training cutoff.

    Input should be a concise search query string.
    """
    # WHY DuckDuckGo?
    # Free, no API key required -> zero setup friction for this project.
    # Trade-off: less structured/reliable than paid APIs (Tavily/SerpAPI),
    # and DDG aggressively rate-limits shared/cloud IPs. We retry a couple
    # times with backoff, and fail gracefully (returning a message the
    # agent can relay to the user) rather than crashing the request.
    last_error = None
    for attempt in range(3):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=4))

            if not results:
                return "No search results found."

            formatted = []
            for r in results:
                formatted.append(
                    f"Title: {r.get('title')}\n"
                    f"Snippet: {r.get('body')}\n"
                    f"Source: {r.get('href')}"
                )
            return "\n\n".join(formatted)
        except RatelimitException as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
        except Exception as exc:
            return f"Search error: {exc}"

    return (
        "Search is temporarily rate-limited and unavailable right now. "
        "Please answer using your existing knowledge if possible, and "
        "note to the user that live data could not be retrieved."
    )


# This list is what gets handed to the LangChain agent.
ALL_TOOLS = [financial_calculator, web_search]
