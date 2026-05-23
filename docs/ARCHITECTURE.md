# AgentFlow Architecture

## Design Goals

1. **Chat-first UX** — workflow composition happens in natural language inside Telegram
2. **Long-chain reasoning** — multi-stage agent collaboration with shared context propagation
3. **Provider-agnostic** — orchestrator does not depend on any specific LLM SDK
4. **Failure-tolerant** — per-task retries, graceful halt on unrecoverable errors
5. **Observable** — every dispatch streams progress to the chat in real time

## Component Diagram

```
┌─────────────────┐
│  Telegram User  │
└────────┬────────┘
         │  natural language
         ▼
┌─────────────────────────────────┐
│  TelegramBot (telegram_bot.py)  │
│  • commands: /plan /run /agents │
│  • approval inline buttons      │
│  • streams progress to chat     │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│  WorkflowParser (parser.py)     │
│  • LLM-driven NL → YAML DAG     │
│  • YAML → Workflow (validated)  │
└────────┬────────────────────────┘
         │  Workflow (DAG)
         ▼
┌─────────────────────────────────┐
│  Orchestrator (orchestrator.py) │
│  • topological layering         │
│  • per-layer asyncio.gather     │
│  • upstream context wiring      │
│  • retry + timeout per task     │
└────────┬────────────────────────┘
         │  AgentDispatcher protocol
         ▼
┌─────────────────────────────────┐
│  Dispatcher                     │
│  • OpenAIDispatcher (real LLM)  │
│  • MockDispatcher (tests)       │
│  • [pluggable: Hermes, custom]  │
└─────────────────────────────────┘
```

## Execution Lifecycle

1. **Receive request** — user sends natural-language task to Telegram bot
2. **Plan** — `parse_natural_language()` calls a planner LLM with the agent registry as constraint, gets back a YAML DAG, validates structure
3. **Topological layering** — workflow tasks grouped into independent layers
4. **Dispatch loop** — for each layer, `asyncio.gather` runs all tasks in parallel via the configured `AgentDispatcher`
5. **Context propagation** — each task receives concatenated outputs of its declared `depends_on` predecessors
6. **Approval gate** — tasks marked `requires_approval=true` pause and ask the user via inline buttons
7. **Aggregation** — final task's output becomes the canonical answer; partial results retained per-task
8. **Delivery** — formatted result streamed to the originating Telegram chat with token + duration telemetry

## Why DAG Layers Instead of a Queue

A queue-based dispatcher would force serialization. By computing topological layers up front, AgentFlow:

- **Maximizes parallelism** — all independent tasks within a layer run concurrently bounded by `max_parallel`
- **Detects cycles early** — `validate_dag()` runs at parse time, not mid-flight
- **Preserves dependency semantics** — a task only sees upstream context when its dependencies have fully completed

For a fan-out workflow with 3 researchers and 1 summarizer, this means:

```
Layer 0: [r1, r2, r3]  ← run in parallel
Layer 1: [summarizer]  ← runs after all 3 complete, sees their combined output
```

Total wall time ≈ `max(researcher) + summarizer`, not `sum(all)`.

## Token Telemetry

Every dispatcher call returns `(text, total_tokens)`. The orchestrator accumulates this on each `AgentTask`, and the final `WorkflowResult` exposes:

- `total_tokens` — sum across the workflow
- `duration_seconds` — wall clock time
- `task_results` — per-task outputs for audit

A typical multi-agent run with the OpenAI dispatcher and Claude Sonnet model lands at:

| Workflow | Tasks | Tokens (est) | Duration |
|----------|-------|--------------|----------|
| Research debate | 4 | 80K – 150K | 30 – 90s |
| Smart contract audit | 5 | 120K – 250K | 60 – 180s |
| Codebase refactor | 6 | 200K – 400K | 90 – 300s |

At 5–10 workflows per day per active user, daily consumption sits in the 1M–4M token range.

## Failure Model

- **Per-task retries** — `AgentTask.max_retries` (default 1) lets transient failures (rate limits, network) self-heal
- **Per-task timeout** — `AgentTask.timeout_seconds` (default 300s) prevents runaway agents
- **Layer halt** — if any task in a layer fails after exhausting retries, downstream layers are skipped and the workflow returns `FAILED` with consolidated error context
- **Approval denial** — tasks denied by the user are marked `CANCELLED` (not `FAILED`) and downstream tasks see no upstream output, allowing graceful degradation

## Pluggable Dispatchers

The `AgentDispatcher` protocol has one method:

```python
async def dispatch(
    self, *, agent_name, system_prompt, goal, context,
    tools, timeout_seconds,
) -> tuple[str, int]: ...
```

Implementations shipped:

- **OpenAIDispatcher** — single LLM call per task with the specialist's system prompt
- **MockDispatcher** — synthetic deterministic outputs for tests and demos

Planned implementations:

- **HermesDispatcher** — spawn full Hermes Agent subagents with tool access via `delegate_task`
- **MultiProviderDispatcher** — route per-agent to different providers (e.g. coder→Claude, researcher→Gemini, auditor→GPT-4)

## Observability Hooks

Two callbacks let external code inject behavior without modifying the orchestrator:

- `on_progress(task, message)` — fires on every state transition (start, retry, complete, fail). Used by Telegram bot to stream updates and by the CLI to print rich console output.
- `on_approval_needed(task)` — fires before dispatching tasks marked `requires_approval=true`. Returns bool. Telegram bot wires this to inline keyboard buttons; CLI defaults to auto-approve.
