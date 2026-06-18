"""
main.py
-------
FastAPI application exposing the Financial Advisory Agent.

WHY FASTAPI?
- Async-native: even though LangChain's AgentExecutor.invoke() is a
  blocking/synchronous call, FastAPI lets us offload it to a thread pool
  (run_in_executor) so the server's event loop stays free to handle other
  requests (e.g. multiple users chatting concurrently) -- mirroring the
  "minimize bottlenecks during latency spikes" idea from the Aegis Proxy
  project, applied here to Gemini API latency.
- Automatic interactive docs at /docs for quick testing.
- Easy to serve a small static HTML/JS frontend alongside the API.

ENDPOINTS:
  GET  /            -> serves the chat UI (static/index.html)
  POST /chat        -> main agent endpoint
  POST /reset       -> clears a session's conversation memory
  GET  /health      -> simple liveness check
"""

import asyncio
from dotenv import load_dotenv

# WHY load_dotenv here, first thing?
# This reads GOOGLE_API_KEY (and any other secrets) from a local .env
# file into os.environ BEFORE agent.py is imported -- agent.py reads
# os.environ["GOOGLE_API_KEY"] at import time when it builds the agent.
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import agent_executor, memory_store

app = FastAPI(title="Financial Advisory Agent")

# Serve static frontend files (index.html, etc.)
app.mount("/static", StaticFiles(directory="static"), name="static")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    response: str


class ResetRequest(BaseModel):
    session_id: str


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Main agent endpoint.

    FLOW:
      1. Look up this session's prior conversation history.
      2. Run the agent (LLM + tools) in a background thread, passing the
         new message + history. This is the "agentic" step: Gemini may
         call financial_calculator and/or web_search zero or more times
         before producing a final answer.
      3. Save the new (user, ai) turn into session memory.
      4. Return the agent's final text response.
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty")

    history = memory_store.get_history(req.session_id)

    # WHY run_in_executor?
    # agent_executor.invoke(...) is a synchronous, potentially slow call
    # (it may make 1-3 round trips to Gemini, plus tool calls like web
    # search). Running it in a thread pool keeps the async event loop
    # free to handle other incoming requests concurrently.
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            None,
            lambda: agent_executor.invoke(
                {"input": req.message, "chat_history": history}
            ),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}")

    output_text = result.get("output", "")

    memory_store.append(req.session_id, req.message, output_text)

    return ChatResponse(response=output_text)


@app.post("/reset")
async def reset(req: ResetRequest):
    memory_store.clear(req.session_id)
    return {"status": "cleared", "session_id": req.session_id}
