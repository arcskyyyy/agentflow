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
