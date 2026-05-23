"""Core type definitions for AgentFlow workflows.

A Workflow is a DAG of AgentTasks. Each task targets a specialist agent
(e.g. researcher, coder, reviewer) and may depend on outputs from
upstream tasks. The orchestrator topologically schedules them, running
independent tasks in parallel.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"  # waiting on human approval


class AgentTask(BaseModel):
    """One unit of work assigned to a specialist agent."""

    id: str = Field(default_factory=lambda: f"task_{uuid4().hex[:8]}")
    agent: str = Field(description="Specialist name from the agent registry")
    goal: str = Field(description="What the agent should accomplish")
    context: str = Field(default="", description="Background info / shared state")
    depends_on: list[str] = Field(
        default_factory=list,
        description="Task IDs that must complete before this one runs",
    )
    requires_approval: bool = Field(
        default=False,
        description="Pause and ask the user via Telegram before dispatching",
    )
    max_retries: int = Field(default=1, ge=0, le=5)
    timeout_seconds: int = Field(default=300, ge=10, le=1800)

    # populated at runtime
    status: TaskStatus = TaskStatus.PENDING
    result: str | None = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    token_usage: int = 0

    @field_validator("depends_on")
    @classmethod
    def _no_self_dep(cls, v: list[str], info) -> list[str]:
        # cycles checked at workflow level; this just blocks self-reference
        own_id = info.data.get("id")
        if own_id and own_id in v:
            raise ValueError(f"task cannot depend on itself: {own_id}")
        return v


class Workflow(BaseModel):
    """A DAG of agent tasks with shared metadata."""

    id: str = Field(default_factory=lambda: f"wf_{uuid4().hex[:8]}")
    name: str = Field(description="Human-readable workflow name")
    description: str = Field(default="")
    tasks: list[AgentTask] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # session linkage
    chat_id: int | None = Field(default=None, description="Telegram chat that owns this workflow")
    user_id: int | None = Field(default=None, description="Telegram user who launched it")

    def task_map(self) -> dict[str, AgentTask]:
        return {t.id: t for t in self.tasks}

    def validate_dag(self) -> None:
        """Raise ValueError if tasks form a cycle or reference unknown IDs."""
        ids = {t.id for t in self.tasks}
        for t in self.tasks:
            for dep in t.depends_on:
                if dep not in ids:
                    raise ValueError(f"task {t.id} depends on unknown task {dep}")

        # DFS cycle detection (white/gray/black)
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {tid: WHITE for tid in ids}
        adj = {t.id: t.depends_on for t in self.tasks}

        def visit(node: str) -> None:
            color[node] = GRAY
            for nxt in adj[node]:
                if color[nxt] == GRAY:
                    raise ValueError(f"cycle detected involving task {nxt}")
                if color[nxt] == WHITE:
                    visit(nxt)
            color[node] = BLACK

        for tid in ids:
            if color[tid] == WHITE:
                visit(tid)

    def topological_layers(self) -> list[list[AgentTask]]:
        """Return tasks grouped into parallel-executable layers."""
        self.validate_dag()
        remaining = {t.id: set(t.depends_on) for t in self.tasks}
        tmap = self.task_map()
        layers: list[list[AgentTask]] = []

        while remaining:
            ready = [tid for tid, deps in remaining.items() if not deps]
            if not ready:
                raise ValueError("topological sort failed (cycle or stuck)")
            layers.append([tmap[tid] for tid in ready])
            for tid in ready:
                remaining.pop(tid)
                for deps in remaining.values():
                    deps.discard(tid)

        return layers


class WorkflowResult(BaseModel):
    """Final output of a completed workflow."""

    workflow_id: str
    status: TaskStatus
    summary: str = Field(default="", description="Aggregated final answer")
    task_results: dict[str, str] = Field(default_factory=dict)
    total_tokens: int = 0
    duration_seconds: float = 0.0
    error: str | None = None

    def as_telegram_message(self) -> str:
        """Format for delivery to Telegram chat."""
        lines = [
            f"*Workflow {self.workflow_id}* — {self.status.value}",
            "",
            self.summary,
            "",
            f"_tokens: {self.total_tokens:,} | duration: {self.duration_seconds:.1f}s_",
        ]
        if self.error:
            lines.insert(2, f"⚠️ Error: {self.error}\n")
        return "\n".join(lines)


class AgentSpec(BaseModel):
    """Definition of a specialist agent registered with the orchestrator."""

    name: str
    description: str
    system_prompt: str
    default_tools: list[str] = Field(default_factory=lambda: ["terminal", "file"])
    model: str | None = None  # None = use orchestrator default
