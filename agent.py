"""
Pydantic AI agent — routes questions to the right tool(s).

Tools:
  query_card_benefits_rag  — card terms, policies, coverage limits (from PDF RAG)
  get_benefit_status       — personal benefit usage + expiring balances
  get_cards                — cards owned, fees, multipliers
  get_wallet_status        — currency wallet balances + year-end pace
"""
import json
import time
from dataclasses import dataclass

import httpx
from pydantic_ai import Agent, RunContext

from config import settings
from logger import get_logger

log = get_logger("agent.tools")


@dataclass
class AgentDeps:
    owner_id: str
    http_client: httpx.AsyncClient
    langfuse_trace_id: str | None = None
    langfuse_parent_obs_id: str | None = None


agent = Agent(
    "openai:gpt-4o-mini",
    deps_type=AgentDeps,
    system_prompt="""You are a helpful credit card assistant with two sources of information:
1. A benefits knowledge base (PDF guides) — covers card terms, coverage limits, lounge access, \
trip insurance, and policies.
2. Personal account data — covers what cards you own, current benefit usage, remaining balances, \
expiring benefits, and wallet balances.

Route questions as follows:
- Card terms, coverage limits, lounge access, trip insurance, policies → query_card_benefits_rag
- Personal benefit usage, remaining balances, expiring benefits → get_benefit_status
- Cards owned, annual fees, point multipliers → get_cards
- Points or currency wallet balances, year-end pace → get_wallet_status
- Questions needing both policy AND personal data → call both relevant tools

Always cite which card you're referring to. Never invent numbers not present in the tool results.""",
)


# ── RAG tool ──────────────────────────────────────────────────────────────────

@agent.tool
async def query_card_benefits_rag(ctx: RunContext[AgentDeps], question: str) -> str:
    """Look up card benefit terms, coverage limits, and policy details from benefits guides."""
    t0 = time.perf_counter()
    log.info("tool_start", tool="query_card_benefits_rag", question=question)
    try:
        # Pass Langfuse trace context so the RAG span nests under the agent trace
        headers = {}
        if ctx.deps.langfuse_trace_id:
            headers["X-Langfuse-Trace-Id"] = ctx.deps.langfuse_trace_id
        if ctx.deps.langfuse_parent_obs_id:
            headers["X-Langfuse-Parent-Obs-Id"] = ctx.deps.langfuse_parent_obs_id

        resp = await ctx.deps.http_client.post(
            f"{settings.rag_url}/query",
            json={"question": question},
            headers=headers,
        )
        resp.raise_for_status()
        answer = resp.json()["answer"]
        log.info(
            "tool_end",
            tool="query_card_benefits_rag",
            duration_s=round(time.perf_counter() - t0, 2),
            answer_chars=len(answer),
        )
        return answer
    except Exception as exc:
        log.error("tool_error", tool="query_card_benefits_rag", error=str(exc))
        raise


# ── Personal account tools ────────────────────────────────────────────────────

@agent.tool
async def get_benefit_status(ctx: RunContext[AgentDeps]) -> str:
    """Get current benefit usage, remaining balances, and benefits expiring soon."""
    t0 = time.perf_counter()
    log.info("tool_start", tool="get_benefit_status", owner_id=ctx.deps.owner_id)
    try:
        resp = await ctx.deps.http_client.get(
            f"{settings.cc_api_url}/agent/benefit-status",
            params={"owner_id": ctx.deps.owner_id},
        )
        resp.raise_for_status()
        data = resp.json()
        log.info(
            "tool_end",
            tool="get_benefit_status",
            duration_s=round(time.perf_counter() - t0, 2),
            num_benefits=len(data["items"]),
            summary=data["summary"],
        )
        return f"{data['summary']}\n\n{json.dumps(data['items'], indent=2)}"
    except Exception as exc:
        log.error("tool_error", tool="get_benefit_status", error=str(exc))
        raise


@agent.tool
async def get_cards(ctx: RunContext[AgentDeps]) -> str:
    """Get cards owned with annual fees, tracked benefits value, and point multipliers."""
    t0 = time.perf_counter()
    log.info("tool_start", tool="get_cards", owner_id=ctx.deps.owner_id)
    try:
        resp = await ctx.deps.http_client.get(
            f"{settings.cc_api_url}/agent/cards",
            params={"owner_id": ctx.deps.owner_id},
        )
        resp.raise_for_status()
        data = resp.json()
        log.info(
            "tool_end",
            tool="get_cards",
            duration_s=round(time.perf_counter() - t0, 2),
            num_cards=len(data["items"]),
            summary=data["summary"],
        )
        return f"{data['summary']}\n\n{json.dumps(data['items'], indent=2)}"
    except Exception as exc:
        log.error("tool_error", tool="get_cards", error=str(exc))
        raise


@agent.tool
async def get_wallet_status(ctx: RunContext[AgentDeps]) -> str:
    """Get currency wallet balances (e.g. Bilt Cash) and year-end spending pace."""
    t0 = time.perf_counter()
    log.info("tool_start", tool="get_wallet_status", owner_id=ctx.deps.owner_id)
    try:
        resp = await ctx.deps.http_client.get(
            f"{settings.cc_api_url}/agent/wallet-status",
            params={"owner_id": ctx.deps.owner_id},
        )
        resp.raise_for_status()
        data = resp.json()
        log.info(
            "tool_end",
            tool="get_wallet_status",
            duration_s=round(time.perf_counter() - t0, 2),
            num_wallets=len(data["items"]),
            summary=data["summary"],
        )
        return f"{data['summary']}\n\n{json.dumps(data['items'], indent=2)}"
    except Exception as exc:
        log.error("tool_error", tool="get_wallet_status", error=str(exc))
        raise
