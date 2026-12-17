"""LangGraph supervisor orchestrator calling a remote A2A b and local writer."""

from __future__ import annotations

import logging
import os
import uuid
from enum import Enum
from typing import Any, Callable, TypedDict
from urllib.parse import urljoin

import httpx
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI

from writer import run_writer

load_dotenv()
logger = logging.getLogger(__name__)

MAX_STEPS = 6
DEFAULT_RESEARCHER_URL = os.getenv("RESEARCHER_URL", "http://127.0.0.1:8001")


class ResearcherServiceError(RuntimeError):
    """Raised when the remote A2A researcher service is unreachable or fails."""


class MaxStepsExceededError(RuntimeError):
    """Raised when the supervisor loop exceeds MAX_STEPS."""


class NextStep(str, Enum):
    """Allowed routing steps for the supervisor node."""

    RESEARCHER = "researcher"
    WRITER = "writer"
    FINISH = "finish"


class SupervisorDecision(BaseModel):
    """Structured output returned by the supervisor node."""

    next: NextStep = Field(
        description=(
            "Choose 'researcher' if research notes are missing, 'writer' if notes "
            "exist and the report has not been written yet, or 'finish' when the "
            "report is ready."
        )
    )
    reason: str = Field(description="Brief explanation for selecting this step.")


class TraceEntry(TypedDict):
    step: int
    agent: str
    returned: str
    summary: str


class AgentState(TypedDict):
    request: str
    notes: str
    report: str
    next: str
    trace: list[TraceEntry]


_SUPERVISOR_SYSTEM_PROMPT = """You are a multi-agent workflow supervisor.
Inspect the current workflow state and decide the next step using the allowed enum values:
- researcher: Call when `notes` is empty and research is still needed.
- writer: Call when `notes` is populated and `report` is still empty.
- finish: Call once both `notes` and `report` are populated and the task is complete."""


def _get_llm():
    """Return an OpenRouter-configured ChatOpenAI model, or raise if unconfigured."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required to run the supervisor orchestrator."
        )

    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        api_key=openrouter_key,
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        temperature=0.0,
    )


def _default_decide_next(state: AgentState) -> SupervisorDecision:
    """Choose the next step via structured LLM output."""
    llm = _get_llm()
    structured_llm = llm.with_structured_output(SupervisorDecision)
    decision = structured_llm.invoke(
        [
            SystemMessage(content=_SUPERVISOR_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Request: {state['request']}\n"
                    f"Has notes: {bool(state['notes'].strip())}\n"
                    f"Has report: {bool(state['report'].strip())}\n"
                    f"Steps executed so far: {len(state['trace'])} / {MAX_STEPS}"
                )
            ),
        ]
    )
    if isinstance(decision, SupervisorDecision):
        return decision
    return SupervisorDecision.model_validate(decision)


def fetch_agent_card(client: httpx.Client, researcher_url: str) -> dict[str, Any]:
    """Fetch and validate the remote researcher A2A Agent Card."""
    base = researcher_url.rstrip("/")
    card_url = f"{base}/.well-known/agent.json"
    try:
        resp = client.get(card_url)
        resp.raise_for_status()
        card = resp.json()
    except httpx.ConnectError as exc:
        raise ResearcherServiceError(
            f"Could not connect to researcher service at {base}. "
            "Make sure the researcher service is running in another terminal "
            "(e.g. `uv run python -m researcher_service`)."
        ) from exc
    except httpx.TimeoutException as exc:
        raise ResearcherServiceError(
            f"Timed out fetching researcher agent card from {card_url}."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise ResearcherServiceError(
            f"Researcher agent card endpoint returned HTTP {exc.response.status_code} at {card_url}."
        ) from exc
    except (httpx.RequestError, ValueError) as exc:
        raise ResearcherServiceError(
            f"Invalid response from researcher agent card at {card_url}: {exc}"
        ) from exc

    required_fields = ("name", "description", "url", "version", "skills")
    missing = [field for field in required_fields if not card.get(field)]
    if missing:
        raise ResearcherServiceError(
            f"Agent card at {card_url} is missing required field(s): {', '.join(missing)}."
        )
    return card


def send_a2a_research_task(
    client: httpx.Client, rpc_url: str, topic: str
) -> str:
    """Send a JSON-RPC 2.0 `message/send` task to the remote A2A researcher."""
    payload = {
        "jsonrpc": "2.0",
        "id": f"req-{uuid.uuid4().hex[:8]}",
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "messageId": f"msg-{uuid.uuid4().hex[:12]}",
                "kind": "message",
                "parts": [{"kind": "text", "text": topic}],
            }
        },
    }

    try:
        resp = client.post(rpc_url, json=payload)
        resp.raise_for_status()
        body = resp.json()
    except httpx.ConnectError as exc:
        raise ResearcherServiceError(
            f"Lost connection to researcher service at {rpc_url} while sending task."
        ) from exc
    except httpx.TimeoutException as exc:
        raise ResearcherServiceError(
            f"Timed out waiting for researcher response from {rpc_url}."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise ResearcherServiceError(
            f"Researcher A2A endpoint returned HTTP {exc.response.status_code} at {rpc_url}."
        ) from exc
    except (httpx.RequestError, ValueError) as exc:
        raise ResearcherServiceError(
            f"Failed to parse JSON-RPC response from {rpc_url}: {exc}"
        ) from exc

    if "error" in body and body["error"] is not None:
        err = body["error"]
        raise ResearcherServiceError(
            f"Researcher JSON-RPC error ({err.get('code')}): {err.get('message')}"
        )

    result = body.get("result") or {}
    # Prefer artifact text, fall back to status.message.parts
    texts: list[str] = []
    for artifact in result.get("artifacts", []):
        for part in artifact.get("parts", []):
            text = part.get("text")
            if text:
                texts.append(text)
    if not texts:
        status_msg = (result.get("status") or {}).get("message") or {}
        for part in status_msg.get("parts", []):
            text = part.get("text")
            if text:
                texts.append(text)

    combined = "\n".join(texts).strip()
    if not combined:
        raise ResearcherServiceError(
            "Researcher returned a completed task with no text output."
        )
    return combined


def call_remote_researcher(researcher_url: str, topic: str) -> tuple[dict[str, Any], str]:
    """Discover the remote researcher via its agent card and send a task over HTTP."""
    timeout = httpx.Timeout(connect=3.0, read=30.0, write=5.0, pool=5.0)
    with httpx.Client(timeout=timeout) as client:
        card = fetch_agent_card(client, researcher_url)
        rpc_url = urljoin(researcher_url.rstrip("/") + "/", str(card["url"]))
        notes = send_a2a_research_task(client, rpc_url, topic)
    return card, notes


def _preview(text: str, limit: int = 120) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def build_orchestrator_graph(
    researcher_url: str = DEFAULT_RESEARCHER_URL,
    decide_fn: Callable[[AgentState], SupervisorDecision] | None = None,
    max_steps: int = MAX_STEPS,
):
    """Build and compile the LangGraph supervisor workflow."""
    selector = decide_fn or _default_decide_next

    def supervisor_node(state: AgentState) -> dict[str, Any]:
        if len(state["trace"]) >= max_steps:
            raise MaxStepsExceededError(
                f"Execution stopped: workflow exceeded the maximum of {max_steps} steps."
            )
        decision = selector(state)
        return {"next": decision.next.value}

    def researcher_node(state: AgentState) -> dict[str, Any]:
        card, notes = call_remote_researcher(researcher_url, state["request"])
        step_num = len(state["trace"]) + 1
        bullet_count = sum(
            1 for line in notes.splitlines() if line.strip().startswith("- ")
        )
        entry: TraceEntry = {
            "step": step_num,
            "agent": "researcher",
            "returned": notes,
            "summary": (
                f"Fetched agent card '{card['name']}' (v{card['version']}) and "
                f"received {bullet_count} bullet note(s) over A2A HTTP."
            ),
        }
        return {"notes": notes, "trace": [*state["trace"], entry]}

    def writer_node(state: AgentState) -> dict[str, Any]:
        report = run_writer(state["request"], state["notes"])
        step_num = len(state["trace"]) + 1
        word_count = len(report.split())
        entry: TraceEntry = {
            "step": step_num,
            "agent": "writer",
            "returned": report,
            "summary": f"Generated local Markdown report ({word_count} words with headings).",
        }
        return {"report": report, "trace": [*state["trace"], entry]}

    def finish_node(state: AgentState) -> dict[str, Any]:
        step_num = len(state["trace"]) + 1
        summary_text = (
            f"Workflow finished cleanly with {len(state['report'].split())}-word report."
        )
        entry: TraceEntry = {
            "step": step_num,
            "agent": "finish",
            "returned": "DONE",
            "summary": summary_text,
        }
        return {"trace": [*state["trace"], entry]}

    def route_next(state: AgentState) -> str:
        return state["next"]

    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("finish", finish_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_next,
        {
            NextStep.RESEARCHER.value: "researcher",
            NextStep.WRITER.value: "writer",
            NextStep.FINISH.value: "finish",
        },
    )
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("writer", "supervisor")
    graph.add_edge("finish", END)

    return graph.compile()


def print_trace(trace: list[TraceEntry]) -> None:
    """Print the execution trace in a clear, readable format."""
    print("\n=== Execution Trace ===")
    if not trace:
        print("(no steps executed)")
        return
    for entry in trace:
        print(
            f"[Step {entry['step']}] agent={entry['agent']} | "
            f"summary={entry['summary']}"
        )
        print(f"         returned={_preview(entry['returned'])}")


def run_workflow(
    request: str,
    researcher_url: str = DEFAULT_RESEARCHER_URL,
    decide_fn: Callable[[AgentState], SupervisorDecision] | None = None,
    max_steps: int = MAX_STEPS,
    print_output: bool = True,
) -> AgentState:
    """Run the full supervisor workflow and print the execution trace."""
    app = build_orchestrator_graph(
        researcher_url=researcher_url,
        decide_fn=decide_fn,
        max_steps=max_steps,
    )
    initial_state: AgentState = {
        "request": request,
        "notes": "",
        "report": "",
        "next": "",
        "trace": [],
    }
    final_state = app.invoke(initial_state, config={"recursion_limit": 25})
    if print_output:
        print_trace(final_state["trace"])
    return final_state
