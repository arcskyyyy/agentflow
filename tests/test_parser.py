"""Tests for YAML and dict workflow parsing."""

import pytest

from agentflow.parser import parse_dict, parse_yaml, to_yaml
from agentflow.types import Workflow


def test_parse_yaml_simple() -> None:
    yaml_text = """
name: test
tasks:
  - id: a
    agent: researcher
    goal: find stuff
  - id: b
    agent: summarizer
    goal: sum it
    depends_on: [a]
""".strip()
    wf = parse_yaml(yaml_text)
    assert wf.name == "test"
    assert len(wf.tasks) == 2
    assert wf.tasks[1].depends_on == ["a"]


def test_parse_dict_validates_agent_exists() -> None:
    with pytest.raises(ValueError, match="unknown agent"):
        parse_dict({
            "name": "bad",
            "tasks": [{"id": "x", "agent": "fictional_agent_xyz", "goal": "nope"}],
        })


def test_parse_requires_name() -> None:
    with pytest.raises(ValueError, match="missing required field: name"):
        parse_dict({"tasks": [{"id": "a", "agent": "researcher", "goal": "x"}]})


def test_parse_rejects_empty_tasks() -> None:
    with pytest.raises(ValueError, match="at least one task"):
        parse_dict({"name": "empty", "tasks": []})


def test_roundtrip_yaml() -> None:
    original = parse_yaml("""
name: rt
description: roundtrip
tasks:
  - id: a
    agent: researcher
    goal: x
  - id: b
    agent: summarizer
    goal: y
    depends_on: [a]
""")
    yaml_again = to_yaml(original)
    reparsed = parse_yaml(yaml_again)
    assert reparsed.name == original.name
    assert len(reparsed.tasks) == len(original.tasks)
    assert reparsed.tasks[1].depends_on == ["a"]


def test_example_files_parse() -> None:
    """Every YAML in examples/ must parse cleanly."""
    from pathlib import Path
    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    yaml_files = list(examples_dir.glob("*.yaml"))
    assert yaml_files, "examples directory has no YAML files"
    for path in yaml_files:
        wf = parse_yaml(path.read_text())
        wf.validate_dag()
        wf.topological_layers()
