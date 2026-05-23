# AgentFlow

**Telegram-native multi-agent workflow orchestrator.**

Compose, dispatch, and monitor multi-agent AI workflows directly from a Telegram chat. Built on top of Hermes Agent's delegation primitives, AgentFlow turns natural-language commands into orchestrated agent pipelines with long-chain reasoning, parallel execution, and human-in-the-loop checkpoints.

## What It Solves

Building agentic workflows usually means writing Python orchestration code, managing async coroutines, wiring up retry logic, and stitching together LLM calls by hand. AgentFlow flips that around: you describe the workflow in plain language inside Telegram, and the orchestrator spawns specialist agents, routes their outputs, aggregates results, and streams progress back to the chat.

Core pain point: **agentic workflow composition is too low-level**. The moment you want to chain three specialized agents with conditional branches and parallel fan-out, you drop into Python. AgentFlow lets you stay in chat and still get production-grade multi-agent orchestration.

## Architecture

```
Telegram Chat
    ↓
Workflow Parser (LLM)  →  DAG plan
    ↓
Orchestrator
    ├── spawn(agent_a)  ─┐
    ├── spawn(agent_b)  ─┼─→ Aggregator → Telegram reply
    └── spawn(agent_c)  ─┘
```

- **Workflow Parser** turns natural-language requests into a typed DAG of agent tasks
- **Orchestrator** dispatches tasks via Hermes `delegate_task`, respects dependencies
- **Specialist Agents** are reusable agent profiles (researcher, coder, reviewer, summarizer)
- **Aggregator** stitches partial outputs into final response, handles conflicts via debate

## Key Features

- **Natural-language workflow definition** — no Python required for common patterns
- **Long-chain reasoning** — agents debate intermediate findings before final synthesis
- **Multi-agent parallelism** — fan-out tasks run concurrently with shared context
- **Telegram-native UX** — progress streams to chat, approvals via inline buttons
- **Stateful sessions** — workflows can pause and resume across Telegram messages
- **Pluggable agent registry** — register custom specialists with one decorator

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/arcskyyyy/agentflow.git
cd agentflow
pip install -e ".[dev]"
```

Verify:
```bash
agentflow agents          # lists 6 registered specialists
pytest -q                 # runs the 19-test suite
```

## Quickstart

### 1. List available specialist agents

```bash
agentflow agents
```

Output:
```
researcher  — gathers facts from web, papers, GitHub
coder       — writes/modifies production code
reviewer    — reviews artifacts for quality and correctness
summarizer  — aggregates multiple outputs into one answer
planner     — decomposes a goal into ordered subtasks
auditor     — security audits for code or smart contracts
```

### 2. Run a workflow from YAML (offline, no API key)

```bash
agentflow run examples/research_debate.yaml --mock
```

Three researchers run in parallel, then a summarizer synthesizes — finishes in ~0.4s with the mock dispatcher. Use this to validate a workflow shape before paying for tokens.

### 3. Run with a real LLM

Set your provider credentials, then run without `--mock`:

```bash
export OPENAI_API_KEY="sk-..."
# Optional: point at any OpenAI-compatible endpoint
export OPENAI_BASE_URL="https://openrouter.ai/api/v1"

agentflow run examples/smart_contract_audit.yaml \
    --dispatch-model gpt-4o-mini \
    --max-parallel 4
```

### 4. Plan from natural language

```bash
agentflow plan "audit my Solidity vault contract for reentrancy and oracle issues"
```

The planner LLM produces a YAML DAG you can review, edit, and run.

### 5. One-shot natural-language run

```bash
agentflow run --request audit my Solidity vault for reentrancy
```

Combines planning + execution in one call.

## Writing a Workflow

A workflow is a DAG of tasks. Each task names a specialist agent and may declare upstream dependencies. Independent tasks run in parallel; dependents wait for their predecessors.

```yaml
name: research-debate
description: Three researchers gather facts in parallel, then synthesize.
tasks:
  - id: r1
    agent: researcher
    goal: Find latest open-source LLM benchmarks (2025).
  - id: r2
    agent: researcher
    goal: Find latest closed-source LLM benchmarks (2025).
  - id: r3
    agent: researcher
    goal: Find production cost-per-million-token figures.
  - id: synth
    agent: summarizer
    goal: Compare open vs closed LLMs on benchmarks AND cost. Recommend.
    depends_on: [r1, r2, r3]
```

Optional per-task fields:

| Field | Default | Purpose |
|-------|---------|---------|
| `context` | `""` | Static background prepended to the prompt |
| `depends_on` | `[]` | Upstream task IDs whose outputs are stitched into context |
| `requires_approval` | `false` | Pause and ask the user before dispatching |
| `max_retries` | `1` | Retry budget for transient failures |
| `timeout_seconds` | `300` | Hard timeout per task |

See `examples/` for full workflows: `smart_contract_audit.yaml`, `codebase_refactor.yaml`, `research_debate.yaml`.

## Telegram Bot

```python
import asyncio
from openai import AsyncOpenAI
from agentflow.dispatchers import OpenAIDispatcher
from agentflow.orchestrator import Orchestrator
from agentflow.telegram_bot import TelegramBot

client = AsyncOpenAI()  # reads OPENAI_API_KEY

def make_orchestrator(progress_cb, approval_cb):
    return Orchestrator(
        OpenAIDispatcher(client),
        on_progress=progress_cb,
        on_approval_needed=approval_cb,
    )

bot = TelegramBot(
    bot_token="<your-telegram-bot-token>",
    orchestrator_factory=make_orchestrator,
    llm_client=client,
    allowed_user_ids={123456789},  # your Telegram user ID
)

asyncio.run(bot.build_app().run_polling())
```

In Telegram:
- `/agents` — list registered specialists
- `/plan <task>` — plan without running
- `/run <task>` — plan and execute, stream progress
- Any plain message — treated as `/run`
- `/cancel` — abort the active workflow

## Adding Custom Specialists

```python
from agentflow.registry import register
from agentflow.types import AgentSpec

register(AgentSpec(
    name="translator",
    description="Translates content between languages, preserving technical terms.",
    system_prompt="You are a translation specialist. Preserve technical terminology in English.",
    default_tools=["web"],
))
```

Once registered, the specialist becomes available to YAML workflows and the natural-language planner.

## Token Footprint


Typical multi-agent run:
- Workflow parser: ~2K tokens
- 3 specialist agents (avg): ~50K tokens each
- Debate / aggregation: ~30K tokens
- **Per-workflow: 150K – 300K tokens**

At 5–10 workflows/day, daily usage lands at **1M – 3M tokens**, scaling linearly with team adoption.

## Status

Early-stage proof of concept. Working features:
- Telegram bot interface (long-poll mode)
- Workflow DSL parser (YAML + natural language)
- Sequential and parallel agent dispatch
- Result aggregation with debate fallback
- Session persistence

## Roadmap

- [ ] Inline approval buttons for high-stakes agents
- [ ] Workflow templates library (audit, research, code-review)
- [ ] Cost telemetry per workflow
- [ ] Multi-tenant support for team Telegram groups

## License

MIT
