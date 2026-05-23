"""Workflow parser — turns natural-language requests into typed Workflow DAGs.

Two input modes:
1. YAML — declarative, used for templates and CLI tests
2. Natural language — uses an LLM to produce a YAML plan, then parses it

The LLM mode is wrapped in `parse_natural_language()` which calls an
OpenAI-compatible endpoint with a constrained system prompt.
"""

from __future__ import annotations

import json
from typing import Any

import yaml

from agentflow.registry import list_names
from agentflow.types import AgentTask, Workflow


# ---------------------------------------------------------------------------
# YAML / dict parsing
# ---------------------------------------------------------------------------

def parse_yaml(source: str) -> Workflow:
    """Parse a YAML workflow definition into a validated Workflow."""
    data = yaml.safe_load(source)
    if not isinstance(data, dict):
        raise ValueError(f"workflow YAML must be a mapping, got {type(data).__name__}")
    return parse_dict(data)


def parse_dict(data: dict[str, Any]) -> Workflow:
    if "name" not in data:
        raise ValueError("workflow missing required field: name")

    raw_tasks = data.get("tasks", [])
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("workflow must declare at least one task")

    available = set(list_names())
    tasks: list[AgentTask] = []
    for i, raw in enumerate(raw_tasks):
        if not isinstance(raw, dict):
            raise ValueError(f"task #{i} must be a mapping")
        if "agent" not in raw:
            raise ValueError(f"task #{i} missing 'agent' field")
        if raw["agent"] not in available:
            raise ValueError(
                f"task #{i} references unknown agent {raw['agent']!r}; "
                f"available: {sorted(available)}"
            )
        if "goal" not in raw:
            raise ValueError(f"task #{i} missing 'goal' field")
        tasks.append(AgentTask(**raw))

    wf = Workflow(
        name=data["name"],
        description=data.get("description", ""),
        tasks=tasks,
    )
    wf.validate_dag()
    return wf


# ---------------------------------------------------------------------------
# Natural-language parsing via LLM
# ---------------------------------------------------------------------------

PARSER_SYSTEM_PROMPT = """\
You are a workflow planner for AgentFlow. Given a user's natural-language request,
produce a YAML workflow definition that decomposes the work across specialist agents.

Available agents:
{agent_list}

Output schema:
```yaml
name: <short workflow name>
description: <one-line description>
tasks:
  - id: t1
    agent: <one of the agents above>
    goal: <what this agent should accomplish>
    context: <optional background>
    depends_on: []
  - id: t2
    agent: <agent>
    goal: <goal>
    depends_on: [t1]
```

Rules:
- Use 2-6 tasks. Prefer parallel fan-out where independent.
- The final task should usually be `summarizer` to aggregate outputs.
- Every dependent task must reference real upstream task IDs.
- Output ONLY the YAML block, no prose, no fences.
"""


def build_parser_prompt() -> str:
    from agentflow.registry import all_specs
    lines = []
    for spec in all_specs():
        lines.append(f"  - {spec.name}: {spec.description}")
    return PARSER_SYSTEM_PROMPT.format(agent_list="\n".join(lines))


async def parse_natural_language(
    request: str,
    *,
    llm_client,
    model: str = "gpt-4",
) -> Workflow:
    """Use an LLM to convert plain-English request into a Workflow.

    `llm_client` is an OpenAI-compatible AsyncClient. Caller injects to
    keep this module decoupled from any specific provider SDK.
    """
    response = await llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": build_parser_prompt()},
            {"role": "user", "content": request},
        ],
        temperature=0.2,
    )
    text = response.choices[0].message.content or ""
    text = text.strip()

    # Strip code fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
        text = text.strip()

    return parse_yaml(text)


def to_yaml(workflow: Workflow) -> str:
    """Serialize a Workflow back to YAML for inspection or storage."""
    data = {
        "name": workflow.name,
        "description": workflow.description,
        "tasks": [
            {
                "id": t.id,
                "agent": t.agent,
                "goal": t.goal,
                **({"context": t.context} if t.context else {}),
                **({"depends_on": t.depends_on} if t.depends_on else {}),
                **({"requires_approval": True} if t.requires_approval else {}),
            }
            for t in workflow.tasks
        ],
    }
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
