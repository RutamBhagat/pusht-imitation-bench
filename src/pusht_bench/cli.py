"""Command-line interface for pusht-imitation-bench."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from pusht_bench.baselines.bc_mlp import train_bc_mlp
from pusht_bench.eval_harness import DEFAULT_MAX_EPISODE_STEPS, evaluate_policy
from pusht_bench.report import CORE_BENCHMARK_IDS, generate_report, render_markdown_tables
from pusht_bench.schemas import (
    DelayMode,
    ExecutionMode,
    PerturbationConfig,
    RngMode,
    RtcSchedule,
    TrainRecipe,
)

app = typer.Typer(
    name="pusht-bench",
    help="Closed-loop PushT imitation learning benchmark CLI.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main() -> None:
    """Closed-loop PushT imitation learning benchmark CLI."""


@app.command()
def version() -> None:
    """Print the installed package version."""
    from pusht_bench import __version__

    typer.echo(__version__)


@app.command()
def train(
    recipe_path: Annotated[Path, typer.Argument(help="Path to a validated YAML training recipe.")],
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print the lerobot-train command without running it."),
    ] = False,
) -> None:
    """Validate a YAML training recipe and invoke lerobot-train with explicit CLI flags."""
    recipe = TrainRecipe.from_yaml(recipe_path)
    lerobot_train_bin = Path(sys.executable).parent / "lerobot-train"
    executable = str(lerobot_train_bin) if lerobot_train_bin.is_file() else "lerobot-train"
    cmd = recipe.to_lerobot_cli_args(executable=executable)

    console.print(f"[bold cyan]Recipe:[/bold cyan] {recipe.run_name} ({recipe.policy_type})")
    console.print(f"[dim]{shlex.join(cmd)}[/dim]")

    if dry_run:
        return

    env = os.environ.copy()
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    subprocess.run(cmd, env=env, check=True)


@app.command("train-bc-mlp")
def train_bc_mlp_cmd(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory to write BC-MLP checkpoint."),
    ] = Path("outputs/bc_mlp"),
    dataset_repo_id: Annotated[
        str,
        typer.Option("--dataset-repo-id", help="Hugging Face dataset repo ID."),
    ] = "lerobot/pusht",
    epochs: Annotated[int, typer.Option("--epochs", min=1)] = 20,
    batch_size: Annotated[int, typer.Option("--batch-size", min=1)] = 128,
    lr: Annotated[float, typer.Option("--lr")] = 3e-4,
    weight_decay: Annotated[float, typer.Option("--weight-decay")] = 1e-4,
    seed: Annotated[int, typer.Option("--seed")] = 1000,
    device: Annotated[str, typer.Option("--device")] = "cuda",
    num_workers: Annotated[int, typer.Option("--num-workers", min=0)] = 4,
) -> None:
    """Train the standalone ResNet18 + SpatialSoftmax single-step BC-MLP baseline."""
    summary = train_bc_mlp(
        output_dir=output_dir,
        dataset_repo_id=dataset_repo_id,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        device=device,
        num_workers=num_workers,
    )
    console.print(
        f"[bold green]Saved BC-MLP checkpoint to[/bold green] {summary['output_dir']} "
        f"(final_mse_loss={summary['final_mse_loss']:.5f}, train_s={summary['train_s']:.1f}s)"
    )


@app.command("eval")
def eval_cmd(
    checkpoint_path: Annotated[
        Path,
        typer.Argument(help="Path to LeRobot v0.7 or BC-MLP checkpoint directory."),
    ],
    run_id: Annotated[
        str,
        typer.Option("--run-id", help="Unique run identifier for results JSON and GIFs."),
    ],
    policy_name: Annotated[
        str | None,
        typer.Option("--policy-name", help="Human-readable policy label."),
    ] = None,
    n_episodes: Annotated[int, typer.Option("--n-episodes", min=1)] = 50,
    start_seed: Annotated[int, typer.Option("--start-seed")] = 0,
    device: Annotated[str, typer.Option("--device")] = "cuda",
    rng_mode: Annotated[
        RngMode,
        typer.Option("--rng-mode", help="RNG seeding mode: per-episode (default) or global."),
    ] = "per-episode",
    noise_scheduler: Annotated[
        str | None,
        typer.Option("--noise-scheduler", help="Diffusion scheduler override: ddpm or ddim."),
    ] = None,
    num_inference_steps: Annotated[
        int | None,
        typer.Option("--num-inference-steps", min=1, help="Diffusion inference steps override."),
    ] = None,
    n_action_steps: Annotated[
        int | None,
        typer.Option("--n-action-steps", min=1, help="Action chunk execution length override."),
    ] = None,
    temporal_ensemble_coeff: Annotated[
        float | None,
        typer.Option("--temporal-ensemble-coeff", help="ACT temporal ensembling coeff override."),
    ] = None,
    execution_mode: Annotated[
        ExecutionMode,
        typer.Option(
            "--execution-mode",
            help="Chunk execution mode: sync, async_naive, async_repaint, or async_rtc.",
        ),
    ] = "sync",
    inference_delay: Annotated[
        int,
        typer.Option(
            "--inference-delay",
            min=0,
            help="Simulated inference delay d in environment steps (0=none).",
        ),
    ] = 0,
    rtc_guidance_weight: Annotated[
        float | None,
        typer.Option(
            "--rtc-guidance-weight",
            min=0.0,
            help="Max PiGDM guidance weight beta for async_rtc (default 2.5).",
        ),
    ] = None,
    rtc_schedule: Annotated[
        RtcSchedule | None,
        typer.Option(
            "--rtc-schedule",
            help="Prefix weight decay schedule for async_rtc: exp, linear, or zeros.",
        ),
    ] = None,
    obs_delay: Annotated[
        int,
        typer.Option("--obs-delay", min=0, help="Observation delay in environment steps (0=none)."),
    ] = 0,
    delay_mode: Annotated[
        DelayMode,
        typer.Option(
            "--delay-mode",
            help="Delay modality: both (image+agent_pos) or vision (image only).",
        ),
    ] = "both",
    noise_std: Annotated[
        float,
        typer.Option("--noise-std", min=0.0, help="Gaussian pixel noise std in [0, 255] units."),
    ] = 0.0,
    occlusion_px: Annotated[
        int,
        typer.Option("--occlusion-px", min=0, help="Side length of random black occlusion square."),
    ] = 0,
    max_episode_steps: Annotated[
        int,
        typer.Option("--max-episode-steps", min=1),
    ] = DEFAULT_MAX_EPISODE_STEPS,
    output_json: Annotated[
        Path | None,
        typer.Option("--output-json", help="Output JSON path (defaults to results/<run_id>.json)."),
    ] = None,
    save_gifs: Annotated[
        bool,
        typer.Option("--save-gifs/--no-save-gifs", help="Save best/median/worst rollout GIFs."),
    ] = True,
    gif_dir: Annotated[
        Path | None,
        typer.Option("--gif-dir", help="Directory for rollout GIFs."),
    ] = None,
) -> None:
    """Evaluate a checkpoint on fixed PushT seeds and write a validated JSON result."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    resolved_json = output_json if output_json is not None else Path("results") / f"{run_id}.json"
    seeds = list(range(start_seed, start_seed + n_episodes))
    perturbation = PerturbationConfig(
        obs_delay=obs_delay,
        delay_mode=delay_mode,
        noise_std=noise_std,
        occlusion_px=occlusion_px,
    )

    result = evaluate_policy(
        checkpoint_path=checkpoint_path,
        run_id=run_id,
        policy_name=policy_name,
        seeds=seeds,
        device=device,
        rng_mode=rng_mode,
        noise_scheduler=noise_scheduler,
        num_inference_steps=num_inference_steps,
        n_action_steps=n_action_steps,
        temporal_ensemble_coeff=temporal_ensemble_coeff,
        execution_mode=execution_mode,
        inference_delay=inference_delay,
        rtc_guidance_weight=rtc_guidance_weight,
        rtc_schedule=rtc_schedule,
        max_episode_steps=max_episode_steps,
        perturbation=perturbation,
        output_json=resolved_json,
        save_gifs=save_gifs,
        gif_dir=gif_dir,
    )

    table = Table(title=f"PushT Eval Summary — {result.run_id}")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    ci_low, ci_high = result.success_ci95
    table.add_row("Policy Type", result.policy_type)
    if result.execution_mode != "sync" or result.inference_delay > 0:
        rtc_desc = f"{result.execution_mode}, d={result.inference_delay}"
        if result.rtc_guidance_weight is not None:
            rtc_desc += f", beta={result.rtc_guidance_weight}"
        if result.rtc_schedule is not None:
            rtc_desc += f", sched={result.rtc_schedule}"
        table.add_row("Execution Mode", rtc_desc)
    if perturbation.is_active:
        table.add_row(
            "Perturbation",
            f"delay={perturbation.obs_delay} ({perturbation.delay_mode}), "
            f"noise_std={perturbation.noise_std}, occlusion_px={perturbation.occlusion_px}",
        )
    table.add_row(
        "Success Rate (95% Wilson CI)",
        f"{result.success_rate * 100:.1f}% [{ci_low * 100:.1f}%, {ci_high * 100:.1f}%]",
    )
    table.add_row("Avg Max Reward", f"{result.avg_max_reward:.4f}")
    table.add_row("Avg Max Coverage", f"{result.avg_max_coverage * 100:.1f}%")
    table.add_row("Near-Miss Rate (>=0.85)", f"{result.near_miss_rate * 100:.1f}%")
    table.add_row(
        "Chunk-Query Latency (p50 / p95)",
        f"{result.forward_latency_p50_ms:.2f} ms / {result.forward_latency_p95_ms:.2f} ms",
    )
    table.add_row("Amortized Step Latency", f"{result.amortized_step_latency_ms:.2f} ms/step")
    if result.mean_boundary_jump is not None and result.p95_boundary_jump is not None:
        table.add_row(
            "Boundary Jump (mean / p95)",
            f"{result.mean_boundary_jump:.2f} px / {result.p95_boundary_jump:.2f} px",
        )
    table.add_row("Result JSON", str(resolved_json))
    console.print(table)


@app.command("report")
def report_cmd(
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", help="Directory containing validated EvalResult JSONs."),
    ] = Path("results"),
    assets_dir: Annotated[
        Path,
        typer.Option("--assets-dir", help="Directory to write publication PNG figures."),
    ] = Path("assets"),
    summary_json: Annotated[
        Path | None,
        typer.Option(
            "--summary-json",
            help="Path for report_summary.json (defaults to <results-dir>/report_summary.json).",
        ),
    ] = None,
    markdown_out: Annotated[
        Path | None,
        typer.Option("--markdown-out", help="Optional path to write Markdown summary tables."),
    ] = None,
    n_bootstrap: Annotated[
        int,
        typer.Option("--n-bootstrap", min=100, help="Number of paired bootstrap resamples."),
    ] = 10_000,
    print_markdown: Annotated[
        bool,
        typer.Option("--print-markdown", help="Print Markdown summary tables to stdout."),
    ] = False,
) -> None:
    """Compute matched-seed summary tables, paired stats, and publication figures from results/."""
    report = generate_report(
        results_dir=results_dir,
        assets_dir=assets_dir,
        summary_json_out=summary_json,
        markdown_out=markdown_out,
        n_bootstrap=n_bootstrap,
    )

    if print_markdown:
        typer.echo(render_markdown_tables(report))
        return

    table = Table(title=f"PushT Benchmark Core Summary (N={len(report.seeds)} Matched Seeds)")
    table.add_column("Policy", style="bold")
    table.add_column("Success [95% CI]", justify="right")
    table.add_column("Avg Reward", justify="right")
    table.add_column("Near-Miss", justify="right")
    table.add_column("Chunk p50 / p95", justify="right")
    table.add_column("Amortized", justify="right")
    for rid in CORE_BENCHMARK_IDS:
        if rid not in report.runs:
            continue
        r = report.runs[rid]
        ci_str = f"[{r.success_ci_low * 100:.1f}%, {r.success_ci_high * 100:.1f}%]"
        table.add_row(
            r.label,
            f"{r.success_rate * 100:.1f}% {ci_str}",
            f"{r.avg_max_reward:.4f}",
            f"{r.near_miss_rate * 100:.1f}%",
            f"{r.forward_latency_p50_ms:.2f} / {r.forward_latency_p95_ms:.2f} ms",
            f"{r.amortized_step_latency_ms:.2f} ms",
        )
    console.print(table)
    console.print(
        f"[bold green]Generated {len(report.figure_paths)} figures[/bold green] in {assets_dir} "
        f"and wrote {report.summary_json_path}"
    )


if __name__ == "__main__":
    app()
