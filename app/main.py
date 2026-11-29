"""FastAPI server: POST /chat streams the agent's answer as server-sent events."""
import json
import os
import re
import time
from collections import defaultdict, deque

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from langchain_core.messages import AIMessageChunk, HumanMessage  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from .agent import agent, touch_thread  # noqa: E402

ALLOWED = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "https://yg7276197271.github.io").split(",") if o.strip()]
PER_IP_LIMIT, WINDOW_S = int(os.getenv("PER_IP_LIMIT", "15")), 600  # messages per 10 minutes
DAILY_CAP = int(os.getenv("DAILY_CAP", "400"))  # total messages per day, protects the OpenAI bill
MAX_CHARS = 4000  # a pasted job description is the longest legitimate input
TOOL_LABELS = {"search_portfolio": "Searching the portfolio", "match_job_description": "Comparing with the job description",
               "get_contact_details": "Looking up contact details"}

app = FastAPI(title="Yogesh portfolio agent")
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED, allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["POST", "GET"], allow_headers=["Content-Type"])

_hits: dict[str, deque] = defaultdict(deque)
_day = {"date": time.strftime("%Y-%m-%d"), "count": 0}


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_CHARS)
    thread_id: str = Field(pattern=r"^[A-Za-z0-9-]{8,64}$")


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")  # hosts like Render put the real client first
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def _check_limits(ip: str) -> None:
    today = time.strftime("%Y-%m-%d")
    if _day["date"] != today:
        _day.update(date=today, count=0)
    if _day["count"] >= DAILY_CAP:
        raise HTTPException(429, "The agent has reached today's limit. Please email Yogesh instead.")
    q, now = _hits[ip], time.time()
    while q and now - q[0] > WINDOW_S:
        q.popleft()
    if len(q) >= PER_IP_LIMIT:
        raise HTTPException(429, "Too many messages in a short time. Please wait a few minutes.")
    q.append(now)
    _day["count"] += 1


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/chat")
async def chat(body: ChatIn, request: Request):
    _check_limits(_client_ip(request))
    touch_thread(body.thread_id)
    config = {
        "configurable": {"thread_id": body.thread_id},
        "metadata": {"thread_id": body.thread_id},  # groups turns into one thread in LangSmith
        "run_name": "portfolio_chat_turn",
        "recursion_limit": 8,
    }

    async def stream():
        try:
            async for chunk, meta in agent.astream({"messages": [HumanMessage(content=body.message)]}, config, stream_mode="messages"):
                if not isinstance(chunk, AIMessageChunk) or meta.get("langgraph_node") != "agent":
                    continue
                for call in chunk.tool_call_chunks:
                    if call.get("name"):
                        yield _sse("tool", {"label": TOOL_LABELS.get(call["name"], "Working")})
                if isinstance(chunk.content, str) and chunk.content:
                    yield _sse("token", {"text": chunk.content})
            yield _sse("done", {})
        except Exception as exc:  # never leak internals to the browser
            print("agent error:", type(exc).__name__, exc)
            yield _sse("error", {"message": "The agent hit a problem. Please try again in a moment."})

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
