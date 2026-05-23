"""Workflow orchestrator — executes a Workflow DAG layer-by-layer.

Each layer of independent tasks runs concurrently via asyncio. Tasks
within a layer share the same upstream context. A pluggable
`AgentDispatcher` interface decouples this module from any specific
agent runtime (Hermes, raw OpenAI, custom subprocess, etc.).
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Protocol

from agentflow.registry import get as get_agent
from agentflow.types import (
    AgentTask,
    TaskStatus,
    Workflow,
    WorkflowResult,
)


class AgentDispatcher(Protocol):
    """Pluggable interface for spawning a single agent task."""

    async def dispatch(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        goal: str,
        context: str,
        tools: list[str],
        timeout_seconds: int,
    ) -> tuple[str, int]:
        """Return (result_text, token_usage). Raise on failure."""
        ...


# Optional callback signature for streaming progress to Telegram
ProgressCallback = Callable[[AgentTask, str], Awaitable[None]]
ApprovalCallback = Callable[[AgentTask], Awaitable[bool]]


class Orchestrator:
    """Runs a Workflow against a registered AgentDispatcher."""

    def __init__(
        self,
        dispatcher: AgentDispatcher,
        *,
        max_parallel: int = 4,
        on_progress: ProgressCallback | None = None,
        on_approval_needed: ApprovalCallback | None = None,
    ) -> None:
        self.dispatcher = dispatcher
        self.semaphore = asyncio.Semaphore(max_parallel)
        self.on_progress = on_progress
        self.on_approval_needed = on_approval_needed

    async def run(self, workflow: Workflow) -> WorkflowResult:
        workflow.validate_dag()
        layers = workflow.topological_layers()
        start = time.monotonic()

        await self._notify(None, f"Starting workflow {workflow.id}: {workflow.name}")

        try:
            for layer_idx, layer in enumerate(layers):
                await self._notify(
                    None,
                    f"Layer {layer_idx + 1}/{len(layers)}: dispatching "
                    f"{len(layer)} task(s) in parallel",
                )
                results = await asyncio.gather(
                    *[self._run_task(t, workflow) for t in layer],
                    return_exceptions=True,
                )

                for task, outcome in zip(layer, results):
                    if isinstance(outcome, Exception):
                        task.status = TaskStatus.FAILED
                        task.error = str(outcome)

                # If any task in this layer failed without retry left, abort
                blocking = [t for t in layer if t.status == TaskStatus.FAILED]
                if blocking:
                    return self._summarize_failure(workflow, blocking, start)

            return self._summarize_success(workflow, start)

        except Exception as e:
            return WorkflowResult(
                workflow_id=workflow.id,
                status=TaskStatus.FAILED,
                error=f"orchestrator error: {e}",
                duration_seconds=time.monotonic() - start,
            )

    # ------------------------------------------------------------------
    # Per-task execution
    # ------------------------------------------------------------------

    async def _run_task(self, task: AgentTask, workflow: Workflow) -> None:
        if task.requires_approval:
            approved = await self._request_approval(task)
            if not approved:
                task.status = TaskStatus.CANCELLED
                task.error = "user denied approval"
                return

        async with self.semaphore:
            task.status = TaskStatus.RUNNING
            task.started_at = datetime.now(timezone.utc)
            await self._notify(task, f"running {task.agent}: {task.goal[:80]}")

            spec = get_agent(task.agent)
            upstream_context = self._collect_upstream(task, workflow)
            full_context = (
                f"{task.context}\n\n{upstream_context}".strip() if task.context else upstream_context
            )

            attempts = 0
            last_error: Exception | None = None
            while attempts <= task.max_retries:
                try:
                    result, tokens = await asyncio.wait_for(
                        self.dispatcher.dispatch(
                            agent_name=task.agent,
                            system_prompt=spec.system_prompt,
                            goal=task.goal,
                            context=full_context,
                            tools=spec.default_tools,
                            timeout_seconds=task.timeout_seconds,
                        ),
                        timeout=task.timeout_seconds + 5,
                    )
                    task.result = result
                    task.token_usage = tokens
                    task.status = TaskStatus.COMPLETED
                    task.completed_at = datetime.now(timezone.utc)
                    await self._notify(task, f"completed {task.agent} ({tokens:,} tokens)")
                    return
                except asyncio.TimeoutError:
                    last_error = TimeoutError(f"task exceeded {task.timeout_seconds}s timeout")
                except Exception as e:
                    last_error = e

                attempts += 1
                if attempts <= task.max_retries:
                    await self._notify(
                        task,
                        f"retry {attempts}/{task.max_retries} for {task.agent}: {last_error}",
                    )

            task.status = TaskStatus.FAILED
            task.error = str(last_error) if last_error else "unknown failure"
            task.completed_at = datetime.now(timezone.utc)

    def _collect_upstream(self, task: AgentTask, workflow: Workflow) -> str:
        """Build context string from completed dependencies."""
        if not task.depends_on:
            return ""
        tmap = workflow.task_map()
        chunks = []
        for dep_id in task.depends_on:
            dep = tmap.get(dep_id)
            if dep and dep.result:
                chunks.append(f"--- output from {dep.agent} ({dep_id}) ---\n{dep.result}")
        return "\n\n".join(chunks)

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------

    async def _notify(self, task: AgentTask | None, message: str) -> None:
        if self.on_progress is None:
            return
        try:
            # Use a placeholder task for workflow-level events
            await self.on_progress(task or AgentTask(agent="_system", goal=""), message)
        except Exception:
            pass  # never let progress hooks break the run

    async def _request_approval(self, task: AgentTask) -> bool:
        if self.on_approval_needed is None:
            return True  # default: auto-approve when no handler wired
        return await self.on_approval_needed(task)

    # ------------------------------------------------------------------
    # Result aggregation
    # ------------------------------------------------------------------

    def _summarize_success(self, workflow: Workflow, start: float) -> WorkflowResult:
        # Final task's output is treated as the canonical answer
        final = workflow.tasks[-1] if workflow.tasks else None
        summary = final.result if final and final.result else "(no output)"
        return WorkflowResult(
            workflow_id=workflow.id,
            status=TaskStatus.COMPLETED,
            summary=summary,
            task_results={t.id: t.result or "" for t in workflow.tasks if t.result},
            total_tokens=sum(t.token_usage for t in workflow.tasks),
            duration_seconds=time.monotonic() - start,
        )

    def _summarize_failure(
        self,
        workflow: Workflow,
        failed: list[AgentTask],
        start: float,
    ) -> WorkflowResult:
        error_lines = [f"{t.agent} ({t.id}): {t.error}" for t in failed]
        return WorkflowResult(
            workflow_id=workflow.id,
            status=TaskStatus.FAILED,
            summary="Workflow halted due to task failures.",
            error="\n".join(error_lines),
            task_results={t.id: t.result or "" for t in workflow.tasks if t.result},
            total_tokens=sum(t.token_usage for t in workflow.tasks),
            duration_seconds=time.monotonic() - start,
        )
