"""FastAPI A2A server exposing the remote researcher agent."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from researcher_service.agent import run_researcher
from researcher_service.models import (
    A2AMessage,
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    Artifact,
    JSONRPCError,
    JSONRPCErrorResponse,
    JSONRPCRequest,
    JSONRPCResponse,
    MessageSendParams,
    TaskResult,
    TaskStatus,
    TextPart,
)

app = FastAPI(
    title="Researcher A2A Service",
    version="1.0.0",
    description="Standalone FastAPI service exposing the researcher subagent over A2A JSON-RPC 2.0.",
)


def _build_agent_card(request: Request) -> AgentCard:
    public_url = os.getenv("RESEARCHER_PUBLIC_URL", "").strip()
    rpc_url = public_url or str(request.base_url)
    return AgentCard(
        name="Researcher Agent",
        description=(
            "Remote specialist agent that takes a topic, queries local RAG and web search "
            "tools, and returns bulleted research notes with sources."
        ),
        url=rpc_url,
        version="1.0.0",
        capabilities=AgentCapabilities(
            streaming=False,
            pushNotifications=False,
            stateTransitionHistory=False,
        ),
        defaultInputModes=["text/plain"],
        defaultOutputModes=["text/plain"],
        skills=[
            AgentSkill(
                id="topic_research",
                name="Topic Research",
                description=(
                    "Researches a topic using web search and local RAG tools and returns "
                    "concise bullet notes with cited sources."
                ),
                tags=["research", "rag", "search", "citations"],
                examples=[
                    "How the Agent2Agent (A2A) protocol enables multi-agent systems",
                    "Compare MCP and A2A in agent architectures",
                ],
            )
        ],
    )


def _rpc_error(
    req_id: str | int | None, code: int, message: str, status_code: int = 200
) -> JSONResponse:
    payload = JSONRPCErrorResponse(
        id=req_id,
        error=JSONRPCError(code=code, message=message),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "researcher-a2a"}


@app.get("/.well-known/agent.json")
@app.get("/.well-known/agent-card.json", include_in_schema=False)
def get_agent_card(request: Request) -> AgentCard:
    """Serve the A2A Agent Card describing this researcher service."""
    return _build_agent_card(request)


@app.post("/")
async def handle_jsonrpc(request: Request) -> JSONResponse:
    """Handle A2A JSON-RPC 2.0 requests (method: message/send)."""
    try:
        raw_body = await request.json()
    except Exception:
        return _rpc_error(None, -32700, "Parse error: invalid JSON payload.", status_code=400)

    try:
        rpc_req = JSONRPCRequest.model_validate(raw_body)
    except ValidationError as exc:
        req_id = raw_body.get("id") if isinstance(raw_body, dict) else None
        return _rpc_error(req_id, -32600, f"Invalid JSON-RPC request: {exc.errors()[0]['msg']}")

    if rpc_req.method != "message/send":
        return _rpc_error(
            rpc_req.id,
            -32601,
            f"Method not found: '{rpc_req.method}'. Supported method: 'message/send'.",
        )

    try:
        send_params = MessageSendParams.model_validate(rpc_req.params)
    except ValidationError as exc:
        return _rpc_error(
            rpc_req.id,
            -32602,
            f"Invalid params for message/send: {exc.errors()[0]['msg']}",
        )

    topic_chunks = [part.extract_text().strip() for part in send_params.message.parts]
    topic = "\n".join(chunk for chunk in topic_chunks if chunk).strip()
    if not topic:
        return _rpc_error(
            rpc_req.id,
            -32602,
            "Invalid params: message.parts must contain at least one non-empty text part.",
        )

    enable_web = os.getenv("RESEARCHER_ENABLE_WEB", "1").strip() != "0"
    try:
        notes = run_researcher(topic, enable_web=enable_web)
    except Exception as exc:
        return _rpc_error(rpc_req.id, -32603, f"Researcher execution failed: {exc}")

    task_id = f"task-{uuid.uuid4().hex[:12]}"
    context_id = send_params.contextId or f"ctx-{uuid.uuid4().hex[:12]}"
    agent_msg_id = f"msg-{uuid.uuid4().hex[:12]}"
    artifact_id = f"art-{uuid.uuid4().hex[:12]}"
    now_iso = datetime.now(timezone.utc).isoformat()

    agent_message = A2AMessage(
        role="agent",
        messageId=agent_msg_id,
        kind="message",
        parts=[TextPart(kind="text", text=notes)],
    )
    task_result = TaskResult(
        id=task_id,
        contextId=context_id,
        status=TaskStatus(
            state="completed",
            timestamp=now_iso,
            message=agent_message,
        ),
        artifacts=[
            Artifact(
                artifactId=artifact_id,
                name="research-notes",
                description="Bulleted research notes with cited sources.",
                parts=[{"kind": "text", "text": notes}],
            )
        ],
    )
    rpc_response = JSONRPCResponse(id=rpc_req.id, result=task_result)
    return JSONResponse(status_code=200, content=rpc_response.model_dump(exclude_none=True))
