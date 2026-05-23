"""Concrete dispatchers that implement AgentDispatcher.

Two reference implementations:
1. OpenAIDispatcher  — calls an OpenAI-compatible chat completions API
2. MockDispatcher    — for tests / dry runs, returns synthetic responses
"""

from __future__ import annotations

import asyncio
from typing import Any


class OpenAIDispatcher:
    """Dispatches one task as a single LLM call.

    For real production use this would spawn a sub-agent with full tool
    access. For the demo, a focused single-shot call is enough to
    showcase the orchestration layer.
    """

    def __init__(self, client: Any, default_model: str = "gpt-4o-mini") -> None:
        self.client = client
        self.default_model = default_model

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
        user_prompt = goal
        if context:
            user_prompt = f"Background context:\n{context}\n\nGoal: {goal}"

        response = await asyncio.wait_for(
            self.client.chat.completions.create(
                model=self.default_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
            ),
            timeout=timeout_seconds,
        )
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        tokens = getattr(usage, "total_tokens", 0) if usage else 0
        return text, tokens


class MockDispatcher:
    """Deterministic dispatcher for tests — no network calls."""

    def __init__(self, *, delay: float = 0.05, fail_agents: set[str] | None = None) -> None:
        self.delay = delay
        self.fail_agents = fail_agents or set()
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append({
            "agent": agent_name,
            "goal": goal,
            "context_len": len(context),
        })
        await asyncio.sleep(self.delay)
        if agent_name in self.fail_agents:
            raise RuntimeError(f"mock failure for agent {agent_name}")
        result = f"[mock {agent_name}] {goal[:60]}"
        if context:
            result += f" (saw {len(context)} chars of upstream context)"
        return result, 1234
