"""
agent.py
--------
Builds the LangChain agentic pipeline:

  Gemini LLM  +  Tools  +  System Prompt  +  Conversation Memory
       |
       v
  AgentExecutor  -- runs the "think -> act -> observe -> repeat" loop

WHY create_tool_calling_agent?
Gemini (like modern OpenAI models) supports native "function calling":
the model itself returns a structured JSON request to call a tool with
specific arguments, rather than us having to parse free-text like
"Action: search\nAction Input: ...". This is more reliable and is the
mechanism behind the resume bullet "deterministically trigger external
search and mathematical calculation APIs based on user intent."

WHY per-session history dict?
Each browser tab / user session should have its own conversation context
(state management across multi-turn conversations). We agreed on
in-memory storage for simplicity -- it resets if the server restarts,
but requires no database setup.
"""

import os
import warnings

# Suppress the FutureWarning from langchain-google-genai about the
# google.generativeai package deprecation. We're pinned to compatible
# versions (langchain 0.3.x + langchain-google-genai 2.0.5) that work
# together; the warning is informational only.
warnings.filterwarnings("ignore", category=FutureWarning, module="langchain_google_genai")

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from tools import ALL_TOOLS
from prompts import SYSTEM_PROMPT


def build_llm() -> ChatGoogleGenerativeAI:
    """
    Constructs the Gemini chat model.

    WHY gemini-1.5-flash?
    Flash is fast and cheap, which matters for an agent that may make
    several round trips (tool calls) per user message. It still supports
    function calling, which is all we need here.
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY environment variable is not set. "
            "Get a key from https://aistudio.google.com/app/apikey "
            "and set it before starting the server."
        )

    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0.2,  # low temperature -> more consistent, less "creative" math/finance answers
    )


def build_agent_executor() -> AgentExecutor:
    """
    Wires the LLM, tools, and prompt together into a runnable agent.

    The ChatPromptTemplate structure:
      - "system": our persona + reasoning + state-management instructions
      - MessagesPlaceholder("chat_history"): prior turns of the conversation
      - "human": the new user message
      - MessagesPlaceholder("agent_scratchpad"): REQUIRED by LangChain --
        this is where intermediate tool calls/results get inserted during
        the agent's think->act->observe loop. Without this placeholder the
        agent cannot do multi-step tool use.
    """
    llm = build_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(llm=llm, tools=ALL_TOOLS, prompt=prompt)

    # WHY AgentExecutor with verbose=True?
    # verbose prints each reasoning/tool step to the server console --
    # extremely useful for demos and debugging ("show me it's agentic").
    # max_iterations caps how many tool-call loops can happen, so a
    # confused agent can't loop forever.
    return AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=True,
        max_iterations=6,
        handle_parsing_errors=True,
    )


class SessionMemory:
    """
    Minimal in-memory store mapping session_id -> list of chat messages.

    WHY a class instead of a global dict directly?
    Encapsulates the "get or create" logic and message-trimming logic
    in one place, and makes it trivial to later swap for a database
    (e.g. SQLite/Redis) without touching the rest of the app.
    """

    def __init__(self, max_messages: int = 20):
        self._store: dict[str, list] = {}
        # WHY trim history?
        # Unbounded history would keep growing the prompt sent to Gemini
        # every turn, increasing latency/cost. 20 messages (~10 turns)
        # is plenty of context for a financial chat demo.
        self.max_messages = max_messages

    def get_history(self, session_id: str) -> list:
        return self._store.get(session_id, [])

    def append(self, session_id: str, user_text: str, ai_text: str) -> None:
        history = self._store.setdefault(session_id, [])
        history.append(HumanMessage(content=user_text))
        history.append(AIMessage(content=ai_text))
        # Keep only the last N messages
        if len(history) > self.max_messages:
            del history[: len(history) - self.max_messages]

    def clear(self, session_id: str) -> None:
        self._store.pop(session_id, None)


# Singletons used by the FastAPI app
memory_store = SessionMemory()
agent_executor = build_agent_executor()
