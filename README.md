 FinAssist — Financial Advisory Agent

An autonomous conversational AI agent that answers financial questions, runs calculations, and searches for current market information.

Built with **FastAPI**, **LangChain**, and **Google Gemini**.

---

## What It Does

- Answers financial questions with step-by-step reasoning
- Uses a **real calculator tool** for exact math (compound interest, ROI, future value, EMI, etc.) — never lets the LLM guess at numbers
- Uses **web search** to retrieve current market news and prices
- **Remembers your conversation** across multiple turns (e.g., you can say "what if I increase that to $600?" and it remembers the previous context)
- Adds appropriate disclaimers — it's a financial *information* assistant, not a licensed advisor
- Asks clarifying questions instead of making assumptions when key info is missing

---

## Architecture

### Files

| File | Purpose |
|---|---|
| `main.py` | FastAPI app — defines `/chat`, `/reset`, `/health` endpoints |
| `agent.py` | Builds the LangChain agent + session memory store |
| `tools.py` | `financial_calculator` and `web_search` tools |
| `prompts.py` | System prompt defining persona, reasoning process, state management |
| `static/index.html` | Chat UI frontend |

---

## Tech Stack

- **FastAPI** — async Python web framework
- **LangChain** — agentic framework (tool calling, agent executor, prompt templates)
- **Google Gemini** (`gemini-2.5-flash`) — the LLM powering reasoning and tool-call decisions
- **DuckDuckGo Search** — free, no-API-key web search tool
- **python-dotenv** — secret management (keeps API key out of code)

---

## Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/financial-advisory-agent.git
cd financial-advisory-agent
```

### 2. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate.bat       # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key
Get a free key at https://aistudio.google.com/app/apikey
```bash
cp .env.example .env
# Open .env and replace the placeholder with your real key
```

### 5. Run
```bash
uvicorn main:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

---

## Example Conversations

**Calculator tool:**
> "If I invest $5,000 at 6% annual return for 15 years, what's the future value?"
→ Agent calls `financial_calculator` with `5000 * (1 + 0.06) ** 15`, returns exact result

**Multi-turn memory:**
> "My monthly savings are $400 and I want to retire in 20 years."
> "What if I increase that to $600?"
→ Agent remembers the 20-year timeframe from the first message

**Web search:**
> "What's the current price of Tesla stock?"
→ Agent calls `web_search`, retrieves live data before answering

---

## Key Design Decisions

**Why restricted `eval()` for the calculator?**
LLMs hallucinate numbers. By making Gemini write the math expression and running it in sandboxed Python, calculations are always exact. The `{"__builtins__": {}}` restriction prevents code injection.

**Why in-memory session storage?**
Simplicity — no database setup required. Each browser tab gets a unique `session_id`. For production, swap `SessionMemory` in `agent.py` for a Redis or SQLite backend.

**Why `run_in_executor` in FastAPI?**
`agent_executor.invoke()` is synchronous and blocks for several seconds (multiple Gemini round trips). Running it in a thread pool keeps FastAPI's async event loop free to handle other users concurrently.

**Why DuckDuckGo?**
Free, no API key required — zero setup friction. Trade-off: rate-limited on shared IPs. For production, swap for Tavily or SerpAPI.

---

## What I'd Improve With More Time

- Persistent conversation history (SQLite or Redis instead of in-memory)
- Tavily search for more reliable live data
- Portfolio tracking tool (user inputs holdings, agent calculates P&L)
- User authentication (each user gets their own persistent history)
- Deployment (Railway / Render / fly.io)
