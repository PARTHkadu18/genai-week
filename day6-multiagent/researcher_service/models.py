"""Pydantic schemas for A2A Agent Card and JSON-RPC 2.0 message/send."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentSkill(BaseModel):
    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)


class AgentCapabilities(BaseModel):
    streaming: bool = False
    pushNotifications: bool = False
    stateTransitionHistory: bool = False


class AgentCard(BaseModel):
    name: str
    description: str
    url: str
    version: str
    protocolVersion: str = "0.2.5"
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    defaultInputModes: list[str] = Field(default_factory=lambda: ["text/plain"])
    defaultOutputModes: list[str] = Field(default_factory=lambda: ["text/plain"])
    skills: list[AgentSkill]


class TextPart(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: str | None = None
    type: str | None = None
    text: str | None = None

    def extract_text(self) -> str:
        part_kind = self.kind or self.type
        if part_kind == "text" and self.text is not None:
            return self.text
        return ""


class A2AMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    parts: list[TextPart]
    messageId: str | None = None
    kind: str = "message"


class MessageSendParams(BaseModel):
    model_config = ConfigDict(extra="allow")

    message: A2AMessage
    contextId: str | None = None


class JSONRPCRequest(BaseModel):
    jsonrpc: Literal["2.0"]
    id: str | int
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class TaskStatus(BaseModel):
    state: Literal["submitted", "working", "completed", "failed", "canceled"]
    timestamp: str
    message: A2AMessage


class Artifact(BaseModel):
    artifactId: str
    name: str
    description: str | None = None
    parts: list[dict[str, str]]


class TaskResult(BaseModel):
    id: str
    contextId: str
    kind: Literal["task"] = "task"
    status: TaskStatus
    artifacts: list[Artifact] = Field(default_factory=list)


class JSONRPCResponse(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int
    result: TaskResult


class JSONRPCError(BaseModel):
    code: int
    message: str
    data: Any | None = None


class JSONRPCErrorResponse(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int | None
    error: JSONRPCError
