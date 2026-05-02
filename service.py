"""
FastAPI wrapper around the Pydantic AI agent.

Endpoints:
  POST /chat/stream  — SSE streaming (default, use this from the frontend)
  POST /chat         — non-streaming fallback (returns full response at once)
  GET  /health       — liveness check
"""
import json
import time
from contextlib import asynccontextmanager

import httpx
import structlog
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from collections import Counter

from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponse, ToolCallPart

load_dotenv()

# Import after load_dotenv so env vars are available
from config import settings  # noqa: E402
from agent import agent, AgentDeps  # noqa: E402
from logger import configure_logging, get_logger  # noqa: E402

configure_logging(service="agent")
log = get_logger("agent.service")

# ── Langfuse ──────────────────────────────────────────────────────────────────
# get_client() reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL
# from env automatically. No-ops if keys are absent.
try:
    from langfuse import get_client
    langfuse = get_client()
except Exception:
    langfuse = None


# ── App ───────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # Flush all buffered traces before the process exits (important on Railway)
    if langfuse:
        langfuse.shutdown()


app = FastAPI(title="Credit Card Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    owner_id: str
    history: list[dict] = []


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_history(raw: list[dict]):
    """Deserialise message history from the JSON format the frontend sends back."""
    if not raw:
        return []
    try:
        return ModelMessagesTypeAdapter.validate_python(raw)
    except Exception:
        return []


def _extract_tool_calls(messages) -> dict:
    """Return tool call metadata from a completed agent run's message list."""
    calls = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    counts = Counter(calls)
    return {
        "tools_called": calls,              # ordered list, includes repeats
        "tool_call_count": len(calls),      # total calls
        "unique_tool_count": len(counts),   # distinct tools
        "tool_call_counts": dict(counts),   # {"get_benefit_status": 2, ...}
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """SSE streaming endpoint.

    Langfuse trace is created before the stream starts so that any nested
    tool-call spans from Pydantic AI are captured under the root trace.
    The trace output is updated once streaming completes.

    Event format:
        data: {"chunk": "<text>"}   — one token at a time
        data: [DONE]                — stream finished
    """
    history = _parse_history(req.history)
    t0 = time.perf_counter()
    log.info(
        "request_start",
        endpoint="/chat/stream",
        owner_id=req.owner_id,
        message=req.message,
        history_turns=len(history),
    )

    # Start the root trace before the generator so nested spans nest under it.
    # Use start_observation() (not start_as_current_observation) because we
    # cannot hold a context manager open across a generator's yields.
    root_obs = None
    if langfuse:
        try:
            root_obs = langfuse.start_observation(
                as_type="span",
                name="agent-run",
                input={"message": req.message, "owner_id": req.owner_id},
            )
        except Exception:
            root_obs = None

    # Bind trace_id to structlog context — appears in every log line for this request
    structlog.contextvars.bind_contextvars(
        trace_id=root_obs.trace_id if root_obs else None
    )

    async def generate():
        full_response: list[str] = []
        error: Exception | None = None
        tool_meta: dict = {}

        try:
            async with httpx.AsyncClient(timeout=60) as client:
                deps = AgentDeps(
                    owner_id=req.owner_id,
                    http_client=client,
                    langfuse_trace_id=root_obs.trace_id if root_obs else None,
                    langfuse_parent_obs_id=root_obs.id if root_obs else None,
                )
                async with agent.run_stream(
                    req.message,
                    deps=deps,
                    message_history=history,
                ) as stream:
                    async for chunk in stream.stream_text(delta=True):
                        full_response.append(chunk)
                        yield f"data: {json.dumps({'chunk': chunk})}\n\n"
                    tool_meta = _extract_tool_calls(stream.all_messages())

        except Exception as exc:
            error = exc

        # Everything below is outside the try/except — no yield inside except
        if error:
            log.error(
                "request_error",
                endpoint="/chat/stream",
                owner_id=req.owner_id,
                error=str(error),
                duration_s=round(time.perf_counter() - t0, 2),
            )
            if root_obs:
                try:
                    root_obs.update(output={"error": str(error)})
                    root_obs.end()
                except Exception:
                    pass
            yield f"data: {json.dumps({'error': str(error)})}\n\n"
        else:
            response_text = "".join(full_response)
            log.info(
                "request_end",
                endpoint="/chat/stream",
                owner_id=req.owner_id,
                duration_s=round(time.perf_counter() - t0, 2),
                response_chars=len(response_text),
                **tool_meta,
            )
            if root_obs:
                try:
                    root_obs.update(
                        output={"response": response_text},
                        metadata=tool_meta,
                    )
                    root_obs.end()
                except Exception:
                    pass

        yield "data: [DONE]\n\n"
        structlog.contextvars.clear_contextvars()

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/chat")
async def chat(req: ChatRequest):
    """Non-streaming fallback — returns the full response at once."""
    history = _parse_history(req.history)
    t0 = time.perf_counter()
    log.info(
        "request_start",
        endpoint="/chat",
        owner_id=req.owner_id,
        message=req.message,
        history_turns=len(history),
    )

    try:
        if langfuse:
            with langfuse.start_as_current_observation(
                as_type="span",
                name="agent-run",
                input={"message": req.message, "owner_id": req.owner_id},
            ) as span:
                structlog.contextvars.bind_contextvars(trace_id=span.trace_id)
                async with httpx.AsyncClient(timeout=60) as client:
                    deps = AgentDeps(
                        owner_id=req.owner_id,
                        http_client=client,
                        langfuse_trace_id=span.trace_id,
                        langfuse_parent_obs_id=span.id,
                    )
                    result = await agent.run(
                        req.message,
                        deps=deps,
                        message_history=history,
                    )
                tool_meta = _extract_tool_calls(result.all_messages())
                span.update(
                    output={"response": result.output},
                    metadata=tool_meta,
                )
            structlog.contextvars.clear_contextvars()
        else:
            async with httpx.AsyncClient(timeout=60) as client:
                deps = AgentDeps(owner_id=req.owner_id, http_client=client)
                result = await agent.run(
                    req.message,
                    deps=deps,
                    message_history=history,
                )
            tool_meta = _extract_tool_calls(result.all_messages())

        log.info(
            "request_end",
            endpoint="/chat",
            owner_id=req.owner_id,
            duration_s=round(time.perf_counter() - t0, 2),
            response_chars=len(result.output),
            **tool_meta,
        )
        return {"response": result.output}

    except Exception as exc:
        log.error(
            "request_error",
            endpoint="/chat",
            owner_id=req.owner_id,
            error=str(exc),
            duration_s=round(time.perf_counter() - t0, 2),
        )
        raise
