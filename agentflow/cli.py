"""AgentFlow CLI — run workflows from YAML or natural language without Telegram.

Useful for testing, scripting, and producing workflow recordings for
documentation. Usage:

    agentflow run examples/research.yaml
    agentflow plan "audit my smart contract for reentrancy"
    agentflow agents

Set OPENAI_API_KEY (or use --mock for offline runs).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agentflow.dispatchers import MockDispatcher, OpenAIDispatcher
from agentflow.orchestrator import Orchestrator
from agentflow.parser import parse_natural_language, parse_yaml, to_yaml
from agentflow.registry import all_specs
from agentflow.types import AgentTask, Workflow


console = Console()


# --------------------------------------------------------------------------
# Subcommand handlers
# --------------------------------------------------------------------------

async def cmd_run(args: argparse.Namespace) -> int:
    workflow = await _load_workflow(args)
    if workflow is None:
        return 1

    console.print(Panel.fit(
        f"[bold cyan]{workflow.name}[/bold cyan]\n{workflow.description}",
        title="Workflow",
    ))
    _print_dag(workflow)

    dispatcher = _build_dispatcher(args)
    orch = Orchestrator(
        dispatcher,
        max_parallel=args.max_parallel,
        on_progress=_progress_to_console,
    )
    result = await orch.run(workflow)

    console.print()
    console.print(Panel(
        result.summary or "(no summary)",
        title=f"Result — {result.status.value}",
        border_style="green" if result.status.value == "completed" else "red",
    ))
    console.print(
        f"[dim]tokens={result.total_tokens:,} duration={result.duration_seconds:.1f}s[/dim]"
    )
    if result.error:
        console.print(f"[red]{result.error}[/red]")
        return 1
    return 0


async def cmd_plan(args: argparse.Namespace) -> int:
    if not args.request:
        console.print("[red]plan: missing request text[/red]")
        return 1

    if args.mock:
        console.print("[yellow]--mock requested but plan needs an LLM. Use --request-yaml or set OPENAI_API_KEY.[/yellow]")
        return 1

    client = _build_openai_client()
    if client is None:
        return 1

    workflow = await parse_natural_language(
        " ".join(args.request),
        llm_client=client,
        model=args.parser_model,
    )
    console.print(Panel(to_yaml(workflow), title=workflow.name))
    return 0


def cmd_agents(args: argparse.Namespace) -> int:
    table = Table(title="Registered specialist agents", show_lines=False)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Description")
    table.add_column("Default tools", style="dim")
    for spec in all_specs():
        table.add_row(spec.name, spec.description, ", ".join(spec.default_tools) or "—")
    console.print(table)
    return 0


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

async def _load_workflow(args: argparse.Namespace) -> Workflow | None:
    if args.yaml_path:
        path = Path(args.yaml_path).expanduser()
        if not path.exists():
            console.print(f"[red]file not found: {path}[/red]")
            return None
        return parse_yaml(path.read_text())

    if args.request:
        if args.mock:
            console.print("[red]natural-language planning needs an LLM; pass a YAML file with --mock[/red]")
            return None
        client = _build_openai_client()
        if client is None:
            return None
        return await parse_natural_language(
            " ".join(args.request),
            llm_client=client,
            model=args.parser_model,
        )

    console.print("[red]run: provide either a YAML path or a natural-language request[/red]")
    return None


def _build_dispatcher(args: argparse.Namespace):
    if args.mock:
        return MockDispatcher(delay=0.05)
    client = _build_openai_client()
    if client is None:
        sys.exit(1)
    return OpenAIDispatcher(client, default_model=args.dispatch_model)


def _build_openai_client():
    try:
        from openai import AsyncOpenAI
    except ImportError:
        console.print("[red]openai package not installed. Run: pip install openai[/red]")
        return None
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key:
        console.print("[red]OPENAI_API_KEY not set. Use --mock for offline runs.[/red]")
        return None
    kwargs: dict = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return AsyncOpenAI(**kwargs)


def _print_dag(workflow: Workflow) -> None:
    table = Table(title="Tasks", show_lines=False)
    table.add_column("ID", style="cyan")
    table.add_column("Agent", style="magenta")
    table.add_column("Goal")
    table.add_column("Depends on", style="dim")
    for t in workflow.tasks:
        table.add_row(t.id, t.agent, t.goal, ", ".join(t.depends_on) or "—")
    console.print(table)


async def _progress_to_console(task: AgentTask, message: str) -> None:
    if task.agent == "_system":
        console.print(f"[bold blue]›[/bold blue] {message}")
    else:
        console.print(f"  [dim]→[/dim] [magenta]{task.agent}[/magenta] {message}")


# --------------------------------------------------------------------------
# Argparse wiring
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agentflow", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Execute a workflow")
    run.add_argument("yaml_path", nargs="?", help="Path to a YAML workflow file")
    run.add_argument("--request", "-r", nargs=argparse.REMAINDER, default=[],
                     help="Natural-language request (ignored if YAML path given)")
    run.add_argument("--mock", action="store_true", help="Use deterministic mock dispatcher")
    run.add_argument("--max-parallel", type=int, default=4)
    run.add_argument("--dispatch-model", default="gpt-4o-mini")
    run.add_argument("--parser-model", default="gpt-4o-mini")
    run.set_defaults(func=cmd_run)

    plan = sub.add_parser("plan", help="Plan a workflow without running it")
    plan.add_argument("request", nargs="+")
    plan.add_argument("--mock", action="store_true")
    plan.add_argument("--parser-model", default="gpt-4o-mini")
    plan.set_defaults(func=cmd_plan)

    agents = sub.add_parser("agents", help="List registered specialist agents")
    agents.set_defaults(func=cmd_agents)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    func = args.func
    if asyncio.iscoroutinefunction(func):
        return asyncio.run(func(args))
    return func(args)


if __name__ == "__main__":
    sys.exit(main())
