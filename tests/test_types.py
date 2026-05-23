"""Tests for workflow types and DAG validation."""

import pytest

from agentflow.types import AgentTask, TaskStatus, Workflow, WorkflowResult


def test_simple_workflow_validates() -> None:
    wf = Workflow(
        name="simple",
        tasks=[
            AgentTask(id="a", agent="researcher", goal="research"),
            AgentTask(id="b", agent="summarizer", goal="summarize", depends_on=["a"]),
        ],
    )
    wf.validate_dag()
    layers = wf.topological_layers()
    assert len(layers) == 2
    assert [t.id for t in layers[0]] == ["a"]
    assert [t.id for t in layers[1]] == ["b"]


def test_parallel_layer_groups_independent_tasks() -> None:
    wf = Workflow(
        name="fanout",
        tasks=[
            AgentTask(id="r1", agent="researcher", goal="r1"),
            AgentTask(id="r2", agent="researcher", goal="r2"),
            AgentTask(id="r3", agent="researcher", goal="r3"),
            AgentTask(id="s", agent="summarizer", goal="sum", depends_on=["r1", "r2", "r3"]),
        ],
    )
    layers = wf.topological_layers()
    assert len(layers) == 2
    assert {t.id for t in layers[0]} == {"r1", "r2", "r3"}
    assert layers[1][0].id == "s"


def test_unknown_dependency_rejected() -> None:
    wf = Workflow(
        name="bad",
        tasks=[
            AgentTask(id="a", agent="researcher", goal="x", depends_on=["ghost"]),
        ],
    )
    with pytest.raises(ValueError, match="unknown task ghost"):
        wf.validate_dag()


def test_cycle_detected() -> None:
    wf = Workflow(
        name="cyclic",
        tasks=[
            AgentTask(id="a", agent="researcher", goal="x", depends_on=["b"]),
            AgentTask(id="b", agent="researcher", goal="y", depends_on=["a"]),
        ],
    )
    with pytest.raises(ValueError, match="cycle"):
        wf.validate_dag()


def test_self_dependency_blocked_at_construction() -> None:
    with pytest.raises(ValueError, match="cannot depend on itself"):
        AgentTask(id="me", agent="researcher", goal="x", depends_on=["me"])


def test_workflow_result_telegram_message() -> None:
    result = WorkflowResult(
        workflow_id="wf_abc",
        status=TaskStatus.COMPLETED,
        summary="Done.",
        total_tokens=12345,
        duration_seconds=4.2,
    )
    msg = result.as_telegram_message()
    assert "wf_abc" in msg
    assert "completed" in msg
    assert "12,345" in msg


def test_diamond_dependency() -> None:
    """a → {b, c} → d (classic diamond)."""
    wf = Workflow(
        name="diamond",
        tasks=[
            AgentTask(id="a", agent="planner", goal="plan"),
            AgentTask(id="b", agent="researcher", goal="r", depends_on=["a"]),
            AgentTask(id="c", agent="researcher", goal="r2", depends_on=["a"]),
            AgentTask(id="d", agent="summarizer", goal="sum", depends_on=["b", "c"]),
        ],
    )
    layers = wf.topological_layers()
    assert len(layers) == 3
    assert layers[0][0].id == "a"
    assert {t.id for t in layers[1]} == {"b", "c"}
    assert layers[2][0].id == "d"
