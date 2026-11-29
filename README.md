# Yogesh portfolio agent

A LangGraph agent behind the chat box on the portfolio site (`E:\yogesh-portfolio`).

- `app/agent.py`: ReAct agent (`create_react_agent`) with an `InMemorySaver` checkpointer, one `thread_id` per visitor.
- `app/tools.py`: `search_portfolio` (FAISS RAG), `match_job_description`, `get_contact_details`. All read-only, public data only.
- `app/main.py`: FastAPI. `POST /chat` streams server-sent events (`tool`, `token`, `extras`, `done`, `error`) and takes a
  `persona` (visitor, recruiter, engineer). `POST /fit` returns a structured job-fit report. CORS, per-IP and daily limits.
- `app/extras.py`: follow-up question chips (structured output) and the spotlight project (taken from the answer's links).
- `app/fit.py`: job-fit scorecard. Matches, gaps and evidence links come from the keyword analysis; the model only writes
  the verdict, summary and talking points.
- `app/mcp_server.py`: the portfolio as an MCP server at `/mcp` (streamable HTTP, stateless, read-only). Tools:
  `get_profile`, `get_experience`, `search_portfolio`, `match_job`, `get_system_design`, `get_contact`.
  Connect: `claude mcp add --transport http yogesh-portfolio https://yogesh-portfolio-agent.onrender.com/mcp`.
- `app/data/`: `knowledge.json` (extracted from the site's `index.html`) and `faiss_index/`.

## Run locally

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8800
```

Serve the site over http (for example `python -m http.server 8780` in the portfolio folder). On localhost the page
talks to `http://127.0.0.1:8800` automatically.

## After you change the site's content

```powershell
node scripts/extract_knowledge.js ..\yogesh-portfolio\index.html
.\.venv\Scripts\python.exe scripts\build_index.py
```

## Deploy (Render, free tier)

1. Push this folder to its own GitHub repo (`.env` is gitignored; `app/data/` is public portfolio data and is committed).
2. New Web Service from the repo; `render.yaml` sets the build and start commands.
3. Set the secret `OPENAI_API_KEY` in Render. Optional: `LANGCHAIN_*` for LangSmith tracing.
4. Put the service URL into `AGENT_API` in the site's `index.html` and push the site.

Limits are env vars: `PER_IP_LIMIT` (15 per 10 min), `DAILY_CAP` (400/day), `MAX_THREADS` (300), `ALLOWED_ORIGINS`.
The free tier sleeps when idle, so the first message can take about a minute. The site falls back to its built-in
keyword answers if the server is unreachable.
