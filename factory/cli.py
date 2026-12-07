"""AgentFactory CLI — rich pipeline runner with per-run logging and summary table.

Usage:
    python factory.py run --task "Build a REST API"
    python factory.py run --task "Build a REST API" --from-stage develop
    python factory.py status
    python factory.py reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table

from factory.logger import RunLogger, new_run_id
from factory.orchestrator import Orchestrator, PipelineError
from factory.state import STAGES, PipelineState

console = Console()

STATUS_STYLE = {
    "pending": "dim",
    "running": "bold yellow",
    "done": "bold green",
    "failed": "bold red",
}


def _print_status_table(summary: dict[str, str], title: str = "Pipeline Summary") -> None:
    table = Table(title=title, box=box.ROUNDED, show_lines=True)
    table.add_column("Stage", style="cyan", width=16)
    table.add_column("Status", width=10)
    for stage, status in summary.items():
        style = STATUS_STYLE.get(status, "")
        table.add_row(stage, f"[{style}]{status}[/{style}]")
    console.print(table)


def _print_final_table(rows: list[dict]) -> None:
    table = Table(title="Final Run Summary", box=box.ROUNDED, show_lines=True)
    table.add_column("Stage", style="cyan", width=16)
    table.add_column("Status", width=10)
    table.add_column("Time", width=8)
    table.add_column("Retries", width=8)
    table.add_column("Tests", width=10)
    for row in rows:
        status = row.get("status", "—")
        style = STATUS_STYLE.get(status, "")
        table.add_row(
            row.get("stage", ""),
            f"[{style}]{status}[/{style}]",
            str(row.get("elapsed_s", "—")),
            str(row.get("retries", "—")),
            str(row.get("test_pass_rate", "—")),
        )
    console.print(table)


# Tight step budgets — each agent does exactly what it needs, nothing more
_NORMAL_STEPS: dict[str, int] = {
    "requirements": 4,
    "design": 5,
    "develop": 25,
    "test": 8,
    "debug": 15,
    "review": 6,
    "document": 10,
}

# --fast: absolute minimum
_FAST_STEPS: dict[str, int] = {
    "requirements": 3,
    "design": 3,
    "develop": 15,
    "test": 5,
    "debug": 8,
    "review": 4,
    "document": 6,
}


def _build_agent_configs(args: argparse.Namespace, workspace: Path) -> dict[str, dict]:
    """Shared config keys injected into every agent."""
    fast = getattr(args, "fast", False)
    steps_map = _FAST_STEPS if fast else _NORMAL_STEPS
    base = {
        "workspace": str(workspace),
        "project": getattr(args, "project", "project"),
        "task": getattr(args, "task", "Build software"),
        "model": getattr(args, "model", "qwen3:8b"),
        "host": getattr(args, "host", "http://localhost:11434"),
    }
    return {stage: {**base, "max_steps": steps_map[stage]} for stage in STAGES}


def cmd_run(args: argparse.Namespace) -> int:
    workspace = Path(getattr(args, "workspace", ".")).resolve()
    state_path = Path(args.state_file)
    state = PipelineState(state_path)
    state.reset(from_stage=getattr(args, "from_stage", None))

    run_id = new_run_id()
    log_dir = workspace / getattr(args, "log_dir", "logs")
    logger = RunLogger(log_dir=log_dir, run_id=run_id)

    console.rule("[bold blue]AgentFactory[/bold blue]")
    console.print(f"[dim]run_id:[/dim] {run_id}  [dim]logs:[/dim] {logger.log_dir}")
    if getattr(args, "from_stage", None):
        console.print(f"[yellow]Resuming from stage:[/yellow] [bold]{args.from_stage}[/bold]")

    def on_start(stage: str) -> None:
        console.print(f"\n[bold cyan]▶ Starting:[/bold cyan] {stage}")

    def on_done(stage: str, artifact: str) -> None:
        console.print(f"[bold green]✔ Done:[/bold green] {stage} — {artifact}")

    def on_fail(stage: str, error: str, retries: int) -> None:
        console.print(f"[bold red]✘ Failed:[/bold red] {stage} (retry {retries}) — {error}")

    agent_configs = _build_agent_configs(args, workspace)
    orch = Orchestrator(
        state,
        agent_configs=agent_configs,
        on_stage_start=on_start,
        on_stage_done=on_done,
        on_stage_fail=on_fail,
        logger=logger,
    )

    try:
        orch.run()
        console.print()
        _print_final_table(orch.final_summary())
        all_done = all(v == "done" for v in state.summary().values())
        if all_done:
            console.print("\n[bold green]Pipeline completed successfully.[/bold green]")
        return 0
    except PipelineError as exc:
        console.print(f"\n[bold red]Pipeline aborted:[/bold red] {exc}")
        _print_final_table(orch.final_summary())
        return 1


def cmd_status(args: argparse.Namespace) -> int:
    state = PipelineState(Path(args.state_file))
    _print_status_table(state.summary())
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    state = PipelineState(Path(args.state_file))
    state.reset()
    console.print("[yellow]State reset.[/yellow]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="factory",
        description="AgentFactory — multi-agent software pipeline",
    )
    parser.add_argument("--state-file", default="state.json", metavar="FILE")

    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run the pipeline")
    run_p.add_argument("--task", default="Build software", help="High-level task description")
    run_p.add_argument("--project", default="project", help="Project name (output/<project>/)")
    run_p.add_argument("--workspace", default=".", help="Workspace root directory")
    run_p.add_argument("--model", default="qwen3:8b", help="Ollama model name")
    run_p.add_argument("--host", default="http://localhost:11434", help="Ollama host URL")
    run_p.add_argument("--log-dir", default="logs", dest="log_dir", help="Log directory")
    run_p.add_argument(
        "--from-stage",
        choices=STAGES,
        default=None,
        metavar="STAGE",
        help=f"Resume from stage. Choices: {', '.join(STAGES)}",
    )
    run_p.add_argument(
        "--fast",
        action="store_true",
        default=False,
        help="Reduce per-stage max_steps for a quicker (less thorough) run",
    )

    sub.add_parser("status", help="Show current pipeline status")
    sub.add_parser("reset", help="Reset pipeline state")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    handlers = {"run": cmd_run, "status": cmd_status, "reset": cmd_reset}
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(0)

    sys.exit(handler(args))


if __name__ == "__main__":
    main()
