"""Tests for the orchestrator using the deterministic mock dispatcher."""

import asyncio

import pytest

from agentflow.dispatchers import MockDispatcher
from agentflow.orchestrator import Orchestrator
from agentflow.types import AgentTask, TaskStatus, Workflow


@pytest.mark.asyncio
async def test_runs_simple_workflow_to_completion() -> None:
    wf = Workflow(
        name="simple",
        tasks=[
            AgentTask(id="a", agent="researcher", goal="find x"),
            AgentTask(id="b", agent="summarizer", goal="sum it", depends_on=["a"]),
        ],
    )
    dispatcher = MockDispatcher()
    orch = Orchestrator(dispatcher)
    result = await orch.run(wf)

    assert result.status == TaskStatus.COMPLETED
    assert "summarizer" in result.summary
    assert result.total_tokens == 2 * 1234
    assert len(dispatcher.calls) == 2


@pytest.mark.asyncio
async def test_parallel_layer_runs_concurrently() -> None:
    wf = Workflow(
        name="fanout",
        tasks=[
            AgentTask(id="r1", agent="researcher", goal="x"),
            AgentTask(id="r2", agent="researcher", goal="y"),
            AgentTask(id="r3", agent="researcher", goal="z"),
            AgentTask(id="s", agent="summarizer", goal="sum", depends_on=["r1", "r2", "r3"]),
        ],
    )
    dispatcher = MockDispatcher(delay=0.2)  # would be 0.8s sequential, ~0.4s parallel
    orch = Orchestrator(dispatcher, max_parallel=4)
    start = asyncio.get_running_loop().time()
    result = await orch.run(wf)
    elapsed = asyncio.get_running_loop().time() - start

    assert result.status == TaskStatus.COMPLETED
    # 3 researchers in parallel (0.2s) + 1 summarizer (0.2s) = ~0.4s, generous margin
    assert elapsed < 0.7, f"expected parallel exec, took {elapsed:.2f}s"


@pytest.mark.asyncio
async def test_failure_halts_workflow() -> None:
    wf = Workflow(
        name="will-fail",
        tasks=[
            AgentTask(id="a", agent="researcher", goal="ok"),
            AgentTask(id="b", agent="auditor", goal="will fail", depends_on=["a"]),
            AgentTask(id="c", agent="summarizer", goal="never runs", depends_on=["b"]),
        ],
    )
    dispatcher = MockDispatcher(fail_agents={"auditor"})
    orch = Orchestrator(dispatcher)
    result = await orch.run(wf)

    assert result.status == TaskStatus.FAILED
    assert "auditor" in (result.error or "")
    # third task should never have been attempted
    agents_called = [c["agent"] for c in dispatcher.calls]
    assert "summarizer" not in agents_called


@pytest.mark.asyncio
async def test_upstream_context_passed_downstream() -> None:
    wf = Workflow(
        name="context-flow",
        tasks=[
            AgentTask(id="a", agent="researcher", goal="produce facts"),
            AgentTask(id="b", agent="summarizer", goal="use facts", depends_on=["a"]),
        ],
    )
    dispatcher = MockDispatcher()
    orch = Orchestrator(dispatcher)
    result = await orch.run(wf)

    assert result.status == TaskStatus.COMPLETED
    summarizer_call = next(c for c in dispatcher.calls if c["agent"] == "summarizer")
    assert summarizer_call["context_len"] > 0


@pytest.mark.asyncio
async def test_progress_callback_fires() -> None:
    events: list[tuple[str, str]] = []

    async def progress(task, message: str) -> None:
        events.append((task.agent, message))

    wf = Workflow(
        name="hooked",
        tasks=[AgentTask(id="a", agent="researcher", goal="x")],
    )
    orch = Orchestrator(MockDispatcher(), on_progress=progress)
    await orch.run(wf)

    assert any(agent == "_system" for agent, _ in events)
    assert any(agent == "researcher" for agent, _ in events)


@pytest.mark.asyncio
async def test_approval_callback_can_deny() -> None:
    async def deny(task) -> bool:
        return False

    wf = Workflow(
        name="needs-approval",
        tasks=[
            AgentTask(id="a", agent="auditor", goal="risky", requires_approval=True),
        ],
    )
    dispatcher = MockDispatcher()
    orch = Orchestrator(dispatcher, on_approval_needed=deny)
    result = await orch.run(wf)

    # workflow technically "completed" because the cancelled task didn't fail
    # but the dispatcher should not have been called
    assert dispatcher.calls == []
    assert wf.tasks[0].status == TaskStatus.CANCELLED
