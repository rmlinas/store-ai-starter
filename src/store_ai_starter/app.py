"""FastAPI application factory with proposer/reviewer capability separation.

Security model:
- Two distinct capabilities: a proposer key (agent/requester) and a reviewer
  key (human approver). If no reviewer key is configured, all approval
  endpoints return 503 — self-approval is impossible.
- Every endpoint except /health requires a valid key. Reads accept either
  capability; proposing requires the proposer key; approving, rejecting and
  rolling back require the reviewer key (the proposer gets 403).
- All writes are approval-gated: they create a frozen pending action and only
  a consume-once ExecutionTicket from the reviewer can mutate state.
- Interactive docs and the OpenAPI schema are disabled so they cannot bypass
  authentication. CPU-bound embedding work runs in a threadpool.
"""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .agent import AgentError, AgentService
from .approval import ApprovalError, ApprovalGateway
from .catalog import CatalogStore
from .embeddings import EmbeddingError, EmbeddingProvider, HashingEmbeddingProvider
from .llm import DummyLlmProvider, LlmProvider
from .models import Document
from .store import InMemoryVectorStore


class DocumentInput(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=2000)
    text: str = Field(min_length=1, max_length=100_000)
    metadata: dict[str, str] = {}


class AgentPlanInput(BaseModel):
    command: str = Field(min_length=1, max_length=4000)


def _matches(provided: str | None, expected: str) -> bool:
    return provided is not None and hmac.compare_digest(provided.encode(), expected.encode())


def create_app(
    api_key: str,
    reviewer_api_key: str | None = None,
    provider: EmbeddingProvider | None = None,
    llm: LlmProvider | None = None,
    catalog: CatalogStore | None = None,
) -> FastAPI:
    if not api_key:
        raise ValueError("api_key must be a non-empty secret supplied by the caller")
    if reviewer_api_key is not None and not reviewer_api_key:
        raise ValueError("reviewer_api_key must be non-empty when provided")
    if reviewer_api_key == api_key:
        raise ValueError("proposer and reviewer capabilities must be distinct")
    provider = provider or HashingEmbeddingProvider()
    store = InMemoryVectorStore(provider)
    approvals = ApprovalGateway()
    agent = AgentService(llm or DummyLlmProvider(), catalog or CatalogStore(), approvals)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        # Close an LLM provider-owned HTTP client on shutdown; injected
        # clients remain caller-owned (aclose() is a no-op for those).
        aclose = getattr(agent.llm, "aclose", None)
        if callable(aclose):
            await aclose()

    # Interactive docs and the OpenAPI schema are disabled: they would bypass
    # the API-key checks that protect every other endpoint.
    app = FastAPI(
        title="Store AI Starter",
        version="0.3.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    async def require_any_key(x_api_key: str | None = Header(default=None)) -> None:
        if _matches(x_api_key, api_key) or (
            reviewer_api_key is not None and _matches(x_api_key, reviewer_api_key)
        ):
            return
        raise HTTPException(status_code=401, detail="invalid or missing API key")

    async def require_proposer(x_api_key: str | None = Header(default=None)) -> None:
        if _matches(x_api_key, api_key):
            return
        if reviewer_api_key is not None and _matches(x_api_key, reviewer_api_key):
            raise HTTPException(status_code=403, detail="reviewer capability cannot propose")
        raise HTTPException(status_code=401, detail="invalid or missing API key")

    async def require_reviewer(x_api_key: str | None = Header(default=None)) -> None:
        if reviewer_api_key is None:
            raise HTTPException(status_code=503, detail="reviewer capability is not configured")
        if _matches(x_api_key, reviewer_api_key):
            return
        if _matches(x_api_key, api_key):
            raise HTTPException(status_code=403, detail="proposer capability cannot approve or roll back")
        raise HTTPException(status_code=401, detail="invalid or missing API key")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/documents", status_code=202, dependencies=[Depends(require_proposer)])
    async def create_document(payload: DocumentInput) -> dict[str, str]:
        action = approvals.request("create_document", payload.model_dump())
        return {"action_id": action["id"], "status": action["status"], "digest": action["digest"]}

    @app.get("/documents", dependencies=[Depends(require_any_key)])
    async def list_documents() -> list[Document]:
        return store.list()

    @app.get("/search", dependencies=[Depends(require_any_key)])
    async def search(q: str, limit: int = 5) -> list[dict[str, object]]:
        if not q.strip():
            raise HTTPException(status_code=422, detail="query must not be empty")
        if limit <= 0 or limit > 50:
            raise HTTPException(status_code=422, detail="limit must be in 1..50")
        try:
            results = await run_in_threadpool(store.search, q, limit)
        except EmbeddingError as exc:
            raise HTTPException(status_code=502, detail=f"embedding failed: {exc}") from exc
        return [
            {"id": result.document.id, "title": result.document.title, "score": round(result.score, 6)}
            for result in results
        ]

    @app.get("/actions", dependencies=[Depends(require_any_key)])
    async def list_actions() -> list[dict[str, str]]:
        return approvals.list()

    @app.get("/actions/{action_id}", dependencies=[Depends(require_any_key)])
    async def action_preview(action_id: str) -> dict[str, object]:
        try:
            return approvals.preview(action_id)
        except ApprovalError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/agent/plan", dependencies=[Depends(require_proposer)])
    async def agent_plan(payload: AgentPlanInput) -> dict[str, object]:
        try:
            plan = await agent.plan(payload.command)
            preview = agent.request_execution(plan)
        except AgentError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "action_id": preview["id"],
            "status": preview["status"],
            "digest": preview["digest"],
            "plan": preview["payload"],
        }

    @app.get("/agent/audit", dependencies=[Depends(require_any_key)])
    async def agent_audit() -> list[dict[str, object]]:
        return [
            {
                "action": entry.action,
                "batch_id": entry.batch_id,
                "success": entry.success,
                "detail": entry.detail,
            }
            for entry in agent.audit
        ]

    @app.post("/actions/{action_id}/approve", dependencies=[Depends(require_reviewer)])
    async def approve_action(action_id: str) -> dict[str, object]:
        try:
            ticket = approvals.approve(action_id, reviewer="reviewer")
        except ApprovalError as exc:
            status = 404 if "unknown action" in str(exc) else 409
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        try:
            if ticket.kind == "create_document":
                payload = approvals.consume(ticket)
                document = Document(
                    id=payload["id"],
                    title=payload["title"],
                    text=payload["text"],
                    metadata=payload.get("metadata", {}),
                )
                try:
                    await run_in_threadpool(store.add, document)
                except EmbeddingError as exc:
                    approvals.fail(action_id)
                    raise HTTPException(status_code=502, detail=f"embedding failed: {exc}") from exc
                except ValueError as exc:
                    approvals.fail(action_id)
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
                return {"id": action_id, "status": "approved"}
            if ticket.kind == "agent_execute":
                result = agent.execute(ticket)
                return {"id": action_id, "status": "approved", "changes": result["changes"]}
            approvals.fail(action_id)
            raise HTTPException(status_code=409, detail=f"unsupported action kind: {ticket.kind}")
        except AgentError as exc:
            approvals.fail(action_id)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ApprovalError as exc:
            approvals.fail(action_id)
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/actions/{action_id}/reject", dependencies=[Depends(require_reviewer)])
    async def reject_action(action_id: str) -> dict[str, object]:
        try:
            return approvals.reject(action_id, reviewer="reviewer")
        except ApprovalError as exc:
            status = 404 if "unknown action" in str(exc) else 409
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.post("/agent/rollback/{batch_id}", dependencies=[Depends(require_reviewer)])
    async def agent_rollback(batch_id: str) -> dict[str, object]:
        action = approvals.request("agent_rollback", {"batch_id": batch_id}, proposer="reviewer")
        try:
            ticket = approvals.approve(action["id"], reviewer="reviewer")
        except ApprovalError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        try:
            deleted = agent.rollback(ticket)
        except AgentError as exc:
            approvals.fail(action["id"])
            status = 404 if "not found" in str(exc) else 409
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        return {
            "batch_id": batch_id,
            "rolled_back_count": deleted,
            "action_id": action["id"],
            "status": "approved",
        }

    return app
