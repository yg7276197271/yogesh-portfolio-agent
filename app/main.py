"""FastAPI server: /chat streams the agent's answer as server-sent events, /fit returns a structured job-fit report,
and /mcp exposes the portfolio as an MCP server."""
import asyncio
import json
import os
import re
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from .agent import DEFAULT_PERSONA, PERSONAS, agent, touch_thread  # noqa: E402
from .extras import spotlight_from, suggest_followups  # noqa: E402
from .fit import fit_report  # noqa: E402
from .mcp_server import mcp  # noqa: E402
from .pitch import write_pitch  # noqa: E402

ALLOWED = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "https://yg7276197271.github.io").split(",") if o.strip()]
MAX_CHARS = 4000  # a pasted job description is the longest legitimate input
TOOL_LABELS = {"get_career_overview": "Reading the career overview", "get_lab_overview": "Checking the lab", "get_building_blocks": "Checking the building blocks", "search_portfolio": "Searching the portfolio", "match_job_description": "Comparing with the job description",
               "get_contact_details": "Looking up contact details"}


class Limiter:
    """Sliding-window per-IP limit plus a daily cap, in memory (resets on restart, which is fine for a free tier)."""

    def __init__(self, per_ip: int, daily: int, window_s: int = 600):
        self.per_ip, self.daily, self.window_s = per_ip, daily, window_s
        self.hits: dict[str, deque] = defaultdict(deque)
        self.day, self.count = time.strftime("%Y-%m-%d"), 0

    def check(self, ip: str, message: str) -> None:
        today = time.strftime("%Y-%m-%d")
        if self.day != today:
            self.day, self.count = today, 0
        if self.count >= self.daily:
            raise HTTPException(429, message)
        q, now = self.hits[ip], time.time()
        while q and now - q[0] > self.window_s:
            q.popleft()
        if len(q) >= self.per_ip:
            raise HTTPException(429, "Too many requests in a short time. Please wait a few minutes.")
        q.append(now)
        self.count += 1


chat_limit = Limiter(int(os.getenv("PER_IP_LIMIT", "15")), int(os.getenv("DAILY_CAP", "400")))
fit_limit = Limiter(int(os.getenv("FIT_PER_IP_LIMIT", "6")), int(os.getenv("FIT_DAILY_CAP", "150")))
pitch_limit = Limiter(int(os.getenv("PITCH_PER_IP_LIMIT", "4")), int(os.getenv("PITCH_DAILY_CAP", "100")))  # up to six model calls each
mcp_limit = Limiter(int(os.getenv("MCP_PER_IP_LIMIT", "90")), int(os.getenv("MCP_DAILY_CAP", "2000")))
feedback_limit = Limiter(int(os.getenv("FEEDBACK_PER_IP_LIMIT", "30")), int(os.getenv("FEEDBACK_DAILY_CAP", "1000")))
DAILY_MSG = "The agent has reached today's limit. Please email Yogesh instead."

HISTORY_TURNS = 8      # most recent turns a browser may send to restore a conversation the server has forgotten
HISTORY_CHARS = 3000   # per turn; longer text is cut, never rejected, so a long answer cannot break the chat
_issued_runs: OrderedDict[str, bool] = OrderedDict()  # run ids this server handed out -> already rated?
MAX_ISSUED_RUNS = 2000


def _remember_run(run_id: str) -> None:
    _issued_runs[run_id] = False
    while len(_issued_runs) > MAX_ISSUED_RUNS:
        _issued_runs.popitem(last=False)


def _tracing_enabled() -> bool:
    on = (os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2") or "").lower() == "true"
    return on and bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"))


def _send_feedback(run_id: str, rating: str) -> None:
    from langsmith import Client  # imported lazily: only needed when tracing is on

    Client().create_feedback(run_id, key="visitor_rating", score=1 if rating == "up" else 0)


@asynccontextmanager
async def lifespan(_: FastAPI):
    async with mcp.session_manager.run():  # the MCP transport needs its task group running
        yield


app = FastAPI(title="Yogesh portfolio agent", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED, allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["POST", "GET"], allow_headers=["Content-Type"])


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")  # hosts like Render put the real client first
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


@app.middleware("http")
async def limit_mcp(request: Request, call_next):
    if request.url.path.startswith("/mcp"):
        try:
            mcp_limit.check(_client_ip(request), DAILY_MSG)
        except HTTPException as exc:
            return JSONResponse({"detail": exc.detail}, status_code=429)
    return await call_next(request)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_CHARS)
    thread_id: str = Field(pattern=r"^[A-Za-z0-9-]{8,64}$")
    persona: Literal["visitor", "recruiter", "engineer"] = DEFAULT_PERSONA
    # Earlier turns kept in the visitor's browser. Used only when this server has no memory of the thread
    # (a restart or a free-tier sleep), so the conversation carries on instead of starting over.
    history: list[Turn] = Field(default_factory=list, max_length=40)


class FeedbackIn(BaseModel):
    run_id: str = Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    rating: Literal["up", "down"]


class FitIn(BaseModel):
    job_description: str = Field(min_length=30, max_length=MAX_CHARS)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
def health():
    return {"ok": True, "personas": list(PERSONAS)}


@app.post("/fit")
async def fit(body: FitIn, request: Request):
    fit_limit.check(_client_ip(request), DAILY_MSG)
    try:
        return await fit_report(body.job_description)
    except Exception as exc:
        print("fit error:", type(exc).__name__, exc)
        raise HTTPException(502, "The fit analysis hit a problem. Please try again in a moment.")


async def _restored_turns(config: dict, body: ChatIn) -> list:
    """Messages to put before the new question when the server has lost this conversation but the browser kept it."""
    if not body.history:
        return []
    state = await agent.aget_state(config)
    if state.values.get("messages"):
        return []  # the server still remembers the thread; its own copy is the source of truth
    turns = []
    for turn in body.history[-HISTORY_TURNS:]:
        text = turn.content[:HISTORY_CHARS].strip()
        if text:
            turns.append(HumanMessage(content=text) if turn.role == "user" else AIMessage(content=text))
    return turns


@app.post("/feedback")
async def feedback(body: FeedbackIn, request: Request):
    feedback_limit.check(_client_ip(request), DAILY_MSG)
    if body.run_id not in _issued_runs:
        raise HTTPException(404, "Unknown answer.")  # only answers this server produced can be rated
    if _issued_runs[body.run_id]:
        return {"ok": True}  # one rating per answer
    _issued_runs[body.run_id] = True
    if _tracing_enabled():
        try:
            await asyncio.to_thread(_send_feedback, body.run_id, body.rating)
        except Exception as exc:
            print("feedback error:", type(exc).__name__, exc)
    return {"ok": True}


@app.post("/pitch")
async def pitch(body: FitIn, request: Request):
    pitch_limit.check(_client_ip(request), DAILY_MSG)
    try:
        return await write_pitch(body.job_description)
    except Exception as exc:
        print("pitch error:", type(exc).__name__, exc)
        raise HTTPException(502, "The pitch writer hit a problem. Please try again in a moment.")


@app.post("/chat")
async def chat(body: ChatIn, request: Request):
    chat_limit.check(_client_ip(request), DAILY_MSG)
    touch_thread(body.thread_id)
    run_id = uuid.uuid4()  # also the LangSmith run id, so a rating can be attached to this exact answer
    config = {
        "configurable": {"thread_id": body.thread_id, "persona": body.persona},
        "metadata": {"thread_id": body.thread_id, "persona": body.persona},  # thread grouping in LangSmith
        "tags": ["portfolio", f"persona:{body.persona}"],
        "run_name": "portfolio_chat_turn",
        "run_id": run_id,
        "recursion_limit": 8,
    }

    async def stream():
        answer = ""
        try:
            earlier = await _restored_turns(config, body)
            async for chunk, meta in agent.astream({"messages": [*earlier, HumanMessage(content=body.message)]}, config, stream_mode="messages"):
                if not isinstance(chunk, AIMessageChunk) or meta.get("langgraph_node") != "agent":
                    continue
                for call in chunk.tool_call_chunks:
                    if call.get("name"):
                        yield _sse("tool", {"label": TOOL_LABELS.get(call["name"], "Working")})
                if isinstance(chunk.content, str) and chunk.content:
                    answer += chunk.content
                    yield _sse("token", {"text": chunk.content})
            if answer:
                followups = await suggest_followups(body.message, answer, body.persona)
                yield _sse("extras", {"followups": followups, "spotlight": spotlight_from(answer)})
            _remember_run(str(run_id))
            yield _sse("done", {"run_id": str(run_id)})
        except Exception as exc:  # never leak internals to the browser
            print("agent error:", type(exc).__name__, exc)
            yield _sse("error", {"message": "The agent hit a problem. Please try again in a moment."})

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


app.mount("/", mcp.streamable_http_app())  # last, so /chat, /fit and /health match first; serves /mcp
