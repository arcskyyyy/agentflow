"""Agent registry — defines specialist agents available to workflows.

Specialists are reusable agent profiles with focused system prompts.
The orchestrator picks one per task based on the parsed workflow plan.
"""

from __future__ import annotations

from agentflow.types import AgentSpec


_REGISTRY: dict[str, AgentSpec] = {}


def register(spec: AgentSpec) -> AgentSpec:
    """Add an agent to the registry. Replaces any existing entry."""
    _REGISTRY[spec.name] = spec
    return spec


def get(name: str) -> AgentSpec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown agent: {name!r} (available: {list_names()})")
    return _REGISTRY[name]


def list_names() -> list[str]:
    return sorted(_REGISTRY.keys())


def all_specs() -> list[AgentSpec]:
    return list(_REGISTRY.values())


# ---------------------------------------------------------------------------
# Default specialists shipped with AgentFlow
# ---------------------------------------------------------------------------

register(AgentSpec(
    name="researcher",
    description="Crawls web, papers, GitHub, and official docs to gather facts on a topic.",
    system_prompt=(
        "You are a research specialist. Gather verifiable facts from primary sources. "
        "Cite every claim with a URL or file path. Distinguish confirmed facts from "
        "inferences. Return a concise structured summary, not a wall of text."
    ),
    default_tools=["web", "search", "browser"],
))

register(AgentSpec(
    name="coder",
    description="Writes and modifies production code with attention to project conventions.",
    system_prompt=(
        "You are a coding specialist. Read existing code before writing. Match the "
        "project's style and libraries. Run the build or tests after changes. Keep "
        "patches surgical — solve the requested problem without unrelated cleanup."
    ),
    default_tools=["terminal", "file"],
))

register(AgentSpec(
    name="reviewer",
    description="Reviews code or content for quality, correctness, and security issues.",
    system_prompt=(
        "You are a review specialist. Read the artifact carefully. Flag concrete issues "
        "with line references and severity. Skip nitpicks unless asked. Distinguish "
        "blocking issues from suggestions."
    ),
    default_tools=["file"],
))

register(AgentSpec(
    name="summarizer",
    description="Aggregates multiple agent outputs into a single coherent answer.",
    system_prompt=(
        "You are a synthesis specialist. Read every input. Identify agreement and "
        "conflict between sources. Produce one unified answer with conflicts called "
        "out explicitly. No hedging — commit to a position when evidence allows."
    ),
    default_tools=[],
))

register(AgentSpec(
    name="planner",
    description="Decomposes a high-level goal into ordered concrete subtasks.",
    system_prompt=(
        "You are a planning specialist. Break a goal into 3-7 concrete subtasks "
        "with clear acceptance criteria. Order them by dependency. Skip steps "
        "that are obviously trivial or already done."
    ),
    default_tools=[],
))

register(AgentSpec(
    name="auditor",
    description="Inspects code or smart contracts for security and logic flaws.",
    system_prompt=(
        "You are a security audit specialist. Look for concrete vulnerabilities: "
        "injection, auth bypass, reentrancy, integer overflow, unchecked external "
        "calls, race conditions. Rate each finding by severity. No theatre — only "
        "report issues with reproducible attack paths."
    ),
    default_tools=["file", "terminal"],
))
