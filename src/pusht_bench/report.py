"""Automated statistical reporting and publication-grade figure generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from pusht_bench.schemas import EvalResult, validate_matched_seeds
from pusht_bench.stats import (
    NEAR_MISS_REWARD_THRESHOLD,
    PUSHT_SUCCESS_THRESHOLD,
    hierarchical_bootstrap_summary,
    hierarchical_diff_bootstrap_ci,
    mcnemar_exact,
    paired_bootstrap_ci,
)

# Ordered benchmark groups referencing committed results/<run_id>.json stems.
CORE_BENCHMARK_IDS: tuple[str, ...] = (
    "bc_mlp_clean",
    "act_c100_default_clean",
    "act_c20_a8_noaug_clean",
    "act_c20_a8_photoaug_clean",
    "diffusion_ddpm100_clean",
    "diffusion_ddim100_clean",
    "diffusion_ddim20_clean",
    "diffusion_ddim10_clean",
)

ACT_SWEEP_IDS: tuple[str, ...] = (
    "act_c20_sweep_a20",
    "act_c20_sweep_a8",
    "act_c20_sweep_a1",
    "act_c20_sweep_a1_te001",
)

STRESS_ACT_IDS: tuple[str, ...] = (
    "act_c20_a8_noaug_clean",
    "stress_act_delay1_both",
    "stress_act_delay2_both",
    "stress_act_delay3_both",
    "stress_act_delay2_vision",
    "stress_act_noise15",
    "stress_act_occlusion24",
)

STRESS_DIFFUSION_IDS: tuple[str, ...] = (
    "diffusion_ddim20_clean",
    "stress_diffusion_delay1_both",
    "stress_diffusion_delay2_both",
    "stress_diffusion_delay3_both",
    "stress_diffusion_delay2_vision",
    "stress_diffusion_noise15",
    "stress_diffusion_occlusion24",
)

RTC_BENCHMARK_IDS: tuple[str, ...] = (
    "rtc_sync_d0",
    "rtc_sync_d1",
    "rtc_sync_d2",
    "rtc_sync_d3",
    "rtc_async_naive_d1",
    "rtc_async_naive_d2",
    "rtc_async_naive_d3",
    "rtc_async_repaint_d1",
    "rtc_async_repaint_d2",
    "rtc_async_repaint_d3",
    "rtc_async_pigdm_d1",
    "rtc_async_pigdm_d2",
    "rtc_async_pigdm_d3",
)

# Multi-seed training replication groups:
# (group_id, display_label, policy_family, condition, ((training_seed, run_id), ...))
MULTISEED_GROUPS: tuple[
    tuple[str, str, str, str, tuple[tuple[int, str], ...]],
    ...,
] = (
    (
        "act_clean",
        "ACT (c=20, a=8) — Clean",
        "act",
        "clean",
        (
            (1000, "act_c20_a8_noaug_clean"),
            (1001, "multiseed_act_s1001_clean"),
            (1002, "multiseed_act_s1002_clean"),
        ),
    ),
    (
        "diffusion_ddpm100_clean",
        "Diffusion EMA (DDPM-100) — Clean",
        "diffusion",
        "clean_ddpm100",
        (
            (1000, "diffusion_ddpm100_clean"),
            (1001, "multiseed_diffusion_s1001_ddpm100_clean"),
            (1002, "multiseed_diffusion_s1002_ddpm100_clean"),
        ),
    ),
    (
        "diffusion_ddim20_clean",
        "Diffusion EMA (DDIM-20) — Clean",
        "diffusion",
        "clean",
        (
            (1000, "diffusion_ddim20_clean"),
            (1001, "multiseed_diffusion_s1001_ddim20_clean"),
            (1002, "multiseed_diffusion_s1002_ddim20_clean"),
        ),
    ),
    (
        "diffusion_ddim10_clean",
        "Diffusion EMA (DDIM-10) — Clean",
        "diffusion",
        "clean_ddim10",
        (
            (1000, "diffusion_ddim10_clean"),
            (1001, "multiseed_diffusion_s1001_ddim10_clean"),
            (1002, "multiseed_diffusion_s1002_ddim10_clean"),
        ),
    ),
    (
        "act_delay3",
        "ACT (c=20, a=8) — Delay k=3",
        "act",
        "delay3",
        (
            (1000, "stress_act_delay3_both"),
            (1001, "multiseed_act_s1001_delay3_both"),
            (1002, "multiseed_act_s1002_delay3_both"),
        ),
    ),
    (
        "diffusion_ddim20_delay3",
        "Diffusion EMA (DDIM-20) — Delay k=3",
        "diffusion",
        "delay3",
        (
            (1000, "stress_diffusion_delay3_both"),
            (1001, "multiseed_diffusion_s1001_delay3_both"),
            (1002, "multiseed_diffusion_s1002_delay3_both"),
        ),
    ),
    (
        "act_noise15",
        "ACT (c=20, a=8) — Noise σ=15",
        "act",
        "noise15",
        (
            (1000, "stress_act_noise15"),
            (1001, "multiseed_act_s1001_noise15"),
            (1002, "multiseed_act_s1002_noise15"),
        ),
    ),
    (
        "diffusion_ddim20_noise15",
        "Diffusion EMA (DDIM-20) — Noise σ=15",
        "diffusion",
        "noise15",
        (
            (1000, "stress_diffusion_noise15"),
            (1001, "multiseed_diffusion_s1001_noise15"),
            (1002, "multiseed_diffusion_s1002_noise15"),
        ),
    ),
)

# Multi-seed hierarchical difference specs: (label, group_a, group_b, paired_training_seeds)
MULTISEED_DIFF_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    (
        "Clean: Diffusion (DDPM-100) vs ACT (c=20, a=8)",
        "diffusion_ddpm100_clean",
        "act_clean",
        False,
    ),
    (
        "Clean: Diffusion (DDIM-20) vs ACT (c=20, a=8)",
        "diffusion_ddim20_clean",
        "act_clean",
        False,
    ),
    (
        "Sampler Parity: Diffusion DDIM-20 vs DDPM-100",
        "diffusion_ddim20_clean",
        "diffusion_ddpm100_clean",
        True,
    ),
    (
        "Sampler Speedup: Diffusion DDIM-10 vs DDPM-100",
        "diffusion_ddim10_clean",
        "diffusion_ddpm100_clean",
        True,
    ),
    (
        "Delay k=3: Diffusion (DDIM-20) vs ACT (c=20, a=8)",
        "diffusion_ddim20_delay3",
        "act_delay3",
        False,
    ),
    (
        "Noise σ=15: Diffusion (DDIM-20) vs ACT (c=20, a=8)",
        "diffusion_ddim20_noise15",
        "act_noise15",
        False,
    ),
    (
        "Degradation (Delay k=3 vs Clean): Diffusion (DDIM-20)",
        "diffusion_ddim20_delay3",
        "diffusion_ddim20_clean",
        True,
    ),
    (
        "Degradation (Delay k=3 vs Clean): ACT (c=20, a=8)",
        "act_delay3",
        "act_clean",
        True,
    ),
    (
        "Degradation (Noise σ=15 vs Clean): Diffusion (DDIM-20)",
        "diffusion_ddim20_noise15",
        "diffusion_ddim20_clean",
        True,
    ),
    (
        "Degradation (Noise σ=15 vs Clean): ACT (c=20, a=8)",
        "act_noise15",
        "act_clean",
        True,
    ),
)

DISPLAY_LABELS: dict[str, str] = {
    "bc_mlp_clean": "BC-MLP (SpatialSoftmax)",
    "act_c100_default_clean": "ACT (c=100, a=100)",
    "act_c20_a8_noaug_clean": "ACT (c=20, a=8, no aug)",
    "act_c20_a8_photoaug_clean": "ACT (c=20, a=8, photo aug)",
    "act_c20_sweep_a20": "ACT c=20 (a=20)",
    "act_c20_sweep_a8": "ACT c=20 (a=8)",
    "act_c20_sweep_a1": "ACT c=20 (a=1)",
    "act_c20_sweep_a1_te001": "ACT c=20 (a=1, TE=0.01)",
    "diffusion_ddpm100_clean": "Diffusion EMA (DDPM-100)",
    "diffusion_ddim100_clean": "Diffusion EMA (DDIM-100)",
    "diffusion_ddim20_clean": "Diffusion EMA (DDIM-20)",
    "diffusion_ddim10_clean": "Diffusion EMA (DDIM-10)",
    "stress_act_delay1_both": "ACT (delay=1, both)",
    "stress_act_delay2_both": "ACT (delay=2, both)",
    "stress_act_delay3_both": "ACT (delay=3, both)",
    "stress_act_delay2_vision": "ACT (delay=2, vision)",
    "stress_act_noise15": "ACT (noise σ=15)",
    "stress_act_occlusion24": "ACT (occlusion 24×24)",
    "stress_diffusion_delay1_both": "Diffusion DDIM-20 (delay=1, both)",
    "stress_diffusion_delay2_both": "Diffusion DDIM-20 (delay=2, both)",
    "stress_diffusion_delay3_both": "Diffusion DDIM-20 (delay=3, both)",
    "stress_diffusion_delay2_vision": "Diffusion DDIM-20 (delay=2, vision)",
    "stress_diffusion_noise15": "Diffusion DDIM-20 (noise σ=15)",
    "stress_diffusion_occlusion24": "Diffusion DDIM-20 (occlusion 24×24)",
    "rtc_sync_d0": "Sync Delayed (d=0, clean)",
    "rtc_sync_d1": "Sync Delayed (d=1)",
    "rtc_sync_d2": "Sync Delayed (d=2)",
    "rtc_sync_d3": "Sync Delayed (d=3)",
    "rtc_async_naive_d1": "Async Naive (d=1)",
    "rtc_async_naive_d2": "Async Naive (d=2)",
    "rtc_async_naive_d3": "Async Naive (d=3)",
    "rtc_async_repaint_d1": "Async RePaint (d=1)",
    "rtc_async_repaint_d2": "Async RePaint (d=2)",
    "rtc_async_repaint_d3": "Async RePaint (d=3)",
    "rtc_async_pigdm_d1": "Async PiGDM RTC (d=1, β=1.0)",
    "rtc_async_pigdm_d2": "Async PiGDM RTC (d=2, β=1.0)",
    "rtc_async_pigdm_d3": "Async PiGDM RTC (d=3, β=1.0)",
    "multiseed_act_s1001_clean": "ACT (c=20, a=8, seed=1001)",
    "multiseed_act_s1002_clean": "ACT (c=20, a=8, seed=1002)",
    "multiseed_act_s1001_delay3_both": "ACT (delay=3, seed=1001)",
    "multiseed_act_s1002_delay3_both": "ACT (delay=3, seed=1002)",
    "multiseed_act_s1001_noise15": "ACT (noise σ=15, seed=1001)",
    "multiseed_act_s1002_noise15": "ACT (noise σ=15, seed=1002)",
    "multiseed_diffusion_s1001_ddpm100_clean": "Diffusion EMA (DDPM-100, seed=1001)",
    "multiseed_diffusion_s1002_ddpm100_clean": "Diffusion EMA (DDPM-100, seed=1002)",
    "multiseed_diffusion_s1001_ddim20_clean": "Diffusion EMA (DDIM-20, seed=1001)",
    "multiseed_diffusion_s1002_ddim20_clean": "Diffusion EMA (DDIM-20, seed=1002)",
    "multiseed_diffusion_s1001_ddim10_clean": "Diffusion EMA (DDIM-10, seed=1001)",
    "multiseed_diffusion_s1002_ddim10_clean": "Diffusion EMA (DDIM-10, seed=1002)",
    "multiseed_diffusion_s1001_delay3_both": "Diffusion DDIM-20 (delay=3, seed=1001)",
    "multiseed_diffusion_s1002_delay3_both": "Diffusion DDIM-20 (delay=3, seed=1002)",
    "multiseed_diffusion_s1001_noise15": "Diffusion DDIM-20 (noise σ=15, seed=1001)",
    "multiseed_diffusion_s1002_noise15": "Diffusion DDIM-20 (noise σ=15, seed=1002)",
}

# Okabe-Ito colorblind-safe palette.
COLOR_BC = "#64748B"
COLOR_ACT_LIGHT = "#93C5FD"
COLOR_ACT = "#0072B2"
COLOR_ACT_DARK = "#1E3A8A"
COLOR_DIFF_LIGHT = "#F59E0B"
COLOR_DIFF = "#D55E00"
COLOR_DIFF_TEAL = "#009E73"
COLOR_DIFF_PURPLE = "#CC79A7"

PAIRED_TEST_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "Core: Diffusion (DDIM-20) vs ACT (c=20, a=8)",
        "diffusion_ddim20_clean",
        "act_c20_a8_noaug_clean",
        "core",
    ),
    (
        "Core: Diffusion (DDIM-20) vs BC-MLP",
        "diffusion_ddim20_clean",
        "bc_mlp_clean",
        "core",
    ),
    (
        "Core: ACT (c=20, a=8) vs BC-MLP",
        "act_c20_a8_noaug_clean",
        "bc_mlp_clean",
        "core",
    ),
    (
        "ACT Horizon: c=20, a=8 vs c=100, a=100",
        "act_c20_a8_noaug_clean",
        "act_c100_default_clean",
        "core",
    ),
    (
        "ACT Aug: Photo-aug vs No-aug (c=20, a=8)",
        "act_c20_a8_photoaug_clean",
        "act_c20_a8_noaug_clean",
        "core",
    ),
    (
        "ACT Sweep: a=8 vs a=20 (open-loop)",
        "act_c20_sweep_a8",
        "act_c20_sweep_a20",
        "act_sweep",
    ),
    (
        "ACT Sweep: a=8 vs a=1 (per-step)",
        "act_c20_sweep_a8",
        "act_c20_sweep_a1",
        "act_sweep",
    ),
    (
        "ACT Sweep: a=1+TE vs a=1 (per-step)",
        "act_c20_sweep_a1_te001",
        "act_c20_sweep_a1",
        "act_sweep",
    ),
    (
        "Diffusion Sampler: DDIM-20 vs DDPM-100",
        "diffusion_ddim20_clean",
        "diffusion_ddpm100_clean",
        "core",
    ),
    (
        "Diffusion Sampler: DDIM-10 vs DDPM-100",
        "diffusion_ddim10_clean",
        "diffusion_ddpm100_clean",
        "core",
    ),
    (
        "Diffusion Sampler: DDIM-100 vs DDPM-100",
        "diffusion_ddim100_clean",
        "diffusion_ddpm100_clean",
        "core",
    ),
    (
        "Stress: Diffusion delay=3 vs Clean",
        "stress_diffusion_delay3_both",
        "diffusion_ddim20_clean",
        "stress",
    ),
    (
        "Stress: ACT delay=3 vs Clean",
        "stress_act_delay3_both",
        "act_c20_a8_noaug_clean",
        "stress",
    ),
    (
        "Stress: Diffusion vs ACT at delay=3 (both)",
        "stress_diffusion_delay3_both",
        "stress_act_delay3_both",
        "stress",
    ),
    (
        "Stress: ACT delay=2 (vision) vs delay=2 (both)",
        "stress_act_delay2_vision",
        "stress_act_delay2_both",
        "stress",
    ),
    (
        "Stress: Diffusion delay=2 (vision) vs delay=2 (both)",
        "stress_diffusion_delay2_vision",
        "stress_diffusion_delay2_both",
        "stress",
    ),
    (
        "Stress: Diffusion noise σ=15 vs Clean",
        "stress_diffusion_noise15",
        "diffusion_ddim20_clean",
        "stress",
    ),
    (
        "Stress: ACT noise σ=15 vs Clean",
        "stress_act_noise15",
        "act_c20_a8_noaug_clean",
        "stress",
    ),
    (
        "Stress: Diffusion vs ACT at noise σ=15",
        "stress_diffusion_noise15",
        "stress_act_noise15",
        "stress",
    ),
    (
        "Stress: Diffusion vs ACT at occlusion 24×24",
        "stress_diffusion_occlusion24",
        "stress_act_occlusion24",
        "stress",
    ),
    (
        "RTC: PiGDM vs Sync (d=1)",
        "rtc_async_pigdm_d1",
        "rtc_sync_d1",
        "rtc",
    ),
    (
        "RTC: PiGDM vs Sync (d=2)",
        "rtc_async_pigdm_d2",
        "rtc_sync_d2",
        "rtc",
    ),
    (
        "RTC: PiGDM vs Sync (d=3)",
        "rtc_async_pigdm_d3",
        "rtc_sync_d3",
        "rtc",
    ),
    (
        "RTC: Async Naive vs Sync (d=3)",
        "rtc_async_naive_d3",
        "rtc_sync_d3",
        "rtc",
    ),
    (
        "RTC: Hard RePaint vs Sync (d=3)",
        "rtc_async_repaint_d3",
        "rtc_sync_d3",
        "rtc",
    ),
    (
        "RTC: PiGDM vs Async Naive (d=3)",
        "rtc_async_pigdm_d3",
        "rtc_async_naive_d3",
        "rtc",
    ),
    (
        "RTC: PiGDM vs Hard RePaint (d=3)",
        "rtc_async_pigdm_d3",
        "rtc_async_repaint_d3",
        "rtc",
    ),
)


@dataclass(frozen=True)
class RunSummaryRow:
    """Single-run aggregate metrics derived strictly from EvalResult JSON."""

    run_id: str
    label: str
    policy_type: str
    n_episodes: int
    n_success: int
    success_rate: float
    success_ci_low: float
    success_ci_high: float
    avg_max_reward: float
    avg_max_coverage: float
    near_miss_rate: float
    forward_latency_p50_ms: float
    forward_latency_p95_ms: float
    amortized_step_latency_ms: float
    scheduler_type: str | None
    num_inference_steps: int | None
    n_action_steps: int | None
    temporal_ensemble_coeff: float | None
    obs_delay: int
    delay_mode: str
    noise_std: float
    occlusion_px: int
    execution_mode: str = "sync"
    inference_delay: int = 0
    rtc_guidance_weight: float | None = None
    rtc_schedule: str | None = None
    mean_boundary_jump: float | None = None
    p95_boundary_jump: float | None = None


@dataclass(frozen=True)
class PairedComparison:
    """Matched-seed paired statistical comparison (A - B)."""

    name: str
    group: str
    run_a: str
    run_b: str
    n_seeds: int
    success_rate_a: float
    success_rate_b: float
    success_diff_pp: float
    mcnemar_both_success: int
    mcnemar_a_only: int
    mcnemar_b_only: int
    mcnemar_both_fail: int
    mcnemar_p_value: float
    reward_a: float
    reward_b: float
    reward_diff: float
    reward_diff_ci_low: float
    reward_diff_ci_high: float
    bootstrap_resamples: int


@dataclass(frozen=True)
class MultiSeedGroupSummary:
    """Multi-seed (K training seeds x N eval seeds) hierarchical summary for one condition."""

    group_id: str
    label: str
    policy_family: str
    condition: str
    training_seeds: tuple[int, ...]
    run_ids: tuple[str, ...]
    n_seeds: int
    n_eval_per_seed: int
    n_total_rollouts: int
    per_seed_success_rates: tuple[float, ...]
    success_mean: float
    success_sd: float
    success_ci_low: float
    success_ci_high: float
    per_seed_avg_rewards: tuple[float, ...]
    reward_mean: float
    reward_sd: float
    reward_ci_low: float
    reward_ci_high: float
    reward_iqm: float
    reward_iqm_ci_low: float
    reward_iqm_ci_high: float
    per_seed_near_miss_rates: tuple[float, ...]
    near_miss_mean: float
    near_miss_sd: float
    bootstrap_resamples: int


@dataclass(frozen=True)
class MultiSeedComparison:
    """Hierarchical bootstrap comparison (A - B) across K training seeds x N eval seeds."""

    name: str
    group_a: str
    group_b: str
    paired_training_seeds: bool
    n_seeds_a: int
    n_seeds_b: int
    n_eval_per_seed: int
    success_diff_pp: float
    success_diff_ci_low_pp: float
    success_diff_ci_high_pp: float
    success_prob_a_gt_b: float
    reward_diff: float
    reward_diff_ci_low: float
    reward_diff_ci_high: float
    reward_iqm_diff: float
    reward_iqm_diff_ci_low: float
    reward_iqm_diff_ci_high: float
    reward_prob_a_gt_b: float
    bootstrap_resamples: int


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete computed report payload and generated figure paths."""

    n_runs: int
    seeds: list[int]
    runs: dict[str, RunSummaryRow]
    paired_comparisons: list[PairedComparison]
    figure_paths: dict[str, str]
    summary_json_path: str | None = None
    multiseed_groups: dict[str, MultiSeedGroupSummary] = field(default_factory=dict)
    multiseed_comparisons: list[MultiSeedComparison] = field(default_factory=list)


def load_eval_results(results_dir: Path) -> dict[str, EvalResult]:
    """Load and validate all EvalResult JSON files in results_dir."""
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    results: dict[str, EvalResult] = {}
    for json_path in sorted(results_dir.glob("*.json")):
        if json_path.name == "report_summary.json":
            continue
        parsed = EvalResult.model_validate_json(json_path.read_text(encoding="utf-8"))
        results[parsed.run_id] = parsed

    if not results:
        raise ValueError(f"No evaluation result JSONs found in {results_dir}")

    validate_matched_seeds(list(results.values()))
    return results


def summarize_run(result: EvalResult) -> RunSummaryRow:
    """Extract a structured summary row strictly from a validated EvalResult."""
    n_success = sum(1 for ep in result.episodes if ep.success)
    ci_low, ci_high = result.success_ci95
    return RunSummaryRow(
        run_id=result.run_id,
        label=DISPLAY_LABELS.get(result.run_id, result.policy_name),
        policy_type=result.policy_type,
        n_episodes=result.n_episodes,
        n_success=n_success,
        success_rate=result.success_rate,
        success_ci_low=ci_low,
        success_ci_high=ci_high,
        avg_max_reward=result.avg_max_reward,
        avg_max_coverage=result.avg_max_coverage,
        near_miss_rate=result.near_miss_rate,
        forward_latency_p50_ms=result.forward_latency_p50_ms,
        forward_latency_p95_ms=result.forward_latency_p95_ms,
        amortized_step_latency_ms=result.amortized_step_latency_ms,
        scheduler_type=result.scheduler_type,
        num_inference_steps=result.num_inference_steps,
        n_action_steps=result.n_action_steps,
        temporal_ensemble_coeff=result.temporal_ensemble_coeff,
        obs_delay=result.perturbation.obs_delay,
        delay_mode=result.perturbation.delay_mode,
        noise_std=result.perturbation.noise_std,
        occlusion_px=result.perturbation.occlusion_px,
        execution_mode=result.execution_mode,
        inference_delay=result.inference_delay,
        rtc_guidance_weight=result.rtc_guidance_weight,
        rtc_schedule=result.rtc_schedule,
        mean_boundary_jump=result.mean_boundary_jump,
        p95_boundary_jump=result.p95_boundary_jump,
    )


def compute_paired_comparison(
    name: str,
    group: str,
    res_a: EvalResult,
    res_b: EvalResult,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> PairedComparison:
    """Compute McNemar exact test and paired bootstrap CI for A vs B on matched seeds."""
    seeds = validate_matched_seeds([res_a, res_b])
    succ_a = [ep.success for ep in res_a.episodes]
    succ_b = [ep.success for ep in res_b.episodes]
    rew_a = [ep.max_reward for ep in res_a.episodes]
    rew_b = [ep.max_reward for ep in res_b.episodes]

    mc = mcnemar_exact(succ_a, succ_b)
    boot = paired_bootstrap_ci(rew_a, rew_b, n_resamples=n_resamples, seed=seed)

    return PairedComparison(
        name=name,
        group=group,
        run_a=res_a.run_id,
        run_b=res_b.run_id,
        n_seeds=len(seeds),
        success_rate_a=res_a.success_rate,
        success_rate_b=res_b.success_rate,
        success_diff_pp=(res_a.success_rate - res_b.success_rate) * 100.0,
        mcnemar_both_success=mc.both_success,
        mcnemar_a_only=mc.a_only,
        mcnemar_b_only=mc.b_only,
        mcnemar_both_fail=mc.both_fail,
        mcnemar_p_value=mc.p_value,
        reward_a=res_a.avg_max_reward,
        reward_b=res_b.avg_max_reward,
        reward_diff=boot.mean_diff,
        reward_diff_ci_low=boot.ci_low,
        reward_diff_ci_high=boot.ci_high,
        bootstrap_resamples=n_resamples,
    )


def summarize_multiseed_group(
    group_id: str,
    label: str,
    policy_family: str,
    condition: str,
    seed_run_pairs: tuple[tuple[int, str], ...],
    results: dict[str, EvalResult],
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> MultiSeedGroupSummary:
    """Compute K x N hierarchical multi-seed summary metrics for one policy/condition."""
    ordered_results = [results[rid] for _, rid in seed_run_pairs]
    validate_matched_seeds(ordered_results)

    succ_matrix = np.array(
        [[1.0 if ep.success else 0.0 for ep in res.episodes] for res in ordered_results],
        dtype=np.float64,
    )
    rew_matrix = np.array(
        [[ep.max_reward for ep in res.episodes] for res in ordered_results],
        dtype=np.float64,
    )
    nm_rates = tuple(float(res.near_miss_rate) for res in ordered_results)

    succ_agg = hierarchical_bootstrap_summary(succ_matrix, n_resamples=n_resamples, seed=seed)
    rew_agg = hierarchical_bootstrap_summary(rew_matrix, n_resamples=n_resamples, seed=seed + 1000)

    nm_arr = np.asarray(nm_rates, dtype=np.float64)
    nm_sd = float(np.std(nm_arr, ddof=1)) if len(nm_arr) > 1 else 0.0

    return MultiSeedGroupSummary(
        group_id=group_id,
        label=label,
        policy_family=policy_family,
        condition=condition,
        training_seeds=tuple(ts for ts, _ in seed_run_pairs),
        run_ids=tuple(rid for _, rid in seed_run_pairs),
        n_seeds=succ_agg.n_seeds,
        n_eval_per_seed=succ_agg.n_eval_per_seed,
        n_total_rollouts=succ_agg.n_total_rollouts,
        per_seed_success_rates=succ_agg.per_seed_means,
        success_mean=succ_agg.seed_mean,
        success_sd=succ_agg.seed_sd,
        success_ci_low=succ_agg.ci_low,
        success_ci_high=succ_agg.ci_high,
        per_seed_avg_rewards=rew_agg.per_seed_means,
        reward_mean=rew_agg.seed_mean,
        reward_sd=rew_agg.seed_sd,
        reward_ci_low=rew_agg.ci_low,
        reward_ci_high=rew_agg.ci_high,
        reward_iqm=rew_agg.iqm,
        reward_iqm_ci_low=rew_agg.iqm_ci_low,
        reward_iqm_ci_high=rew_agg.iqm_ci_high,
        per_seed_near_miss_rates=nm_rates,
        near_miss_mean=float(nm_arr.mean()),
        near_miss_sd=nm_sd,
        bootstrap_resamples=n_resamples,
    )


def compute_multiseed_comparison(
    name: str,
    group_a: str,
    group_b: str,
    run_ids_a: tuple[str, ...],
    run_ids_b: tuple[str, ...],
    results: dict[str, EvalResult],
    *,
    paired_training_seeds: bool,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> MultiSeedComparison:
    """Compute hierarchical bootstrap difference (A - B) over K x N multi-seed rollouts."""
    res_a = [results[rid] for rid in run_ids_a]
    res_b = [results[rid] for rid in run_ids_b]
    seeds = validate_matched_seeds(res_a + res_b)

    succ_a = np.array([[1.0 if ep.success else 0.0 for ep in r.episodes] for r in res_a])
    succ_b = np.array([[1.0 if ep.success else 0.0 for ep in r.episodes] for r in res_b])
    rew_a = np.array([[ep.max_reward for ep in r.episodes] for r in res_a])
    rew_b = np.array([[ep.max_reward for ep in r.episodes] for r in res_b])

    succ_diff = hierarchical_diff_bootstrap_ci(
        succ_a,
        succ_b,
        paired_training_seeds=paired_training_seeds,
        n_resamples=n_resamples,
        seed=seed,
    )
    rew_diff = hierarchical_diff_bootstrap_ci(
        rew_a,
        rew_b,
        paired_training_seeds=paired_training_seeds,
        n_resamples=n_resamples,
        seed=seed + 2000,
    )

    return MultiSeedComparison(
        name=name,
        group_a=group_a,
        group_b=group_b,
        paired_training_seeds=paired_training_seeds,
        n_seeds_a=len(res_a),
        n_seeds_b=len(res_b),
        n_eval_per_seed=len(seeds),
        success_diff_pp=succ_diff.mean_diff * 100.0,
        success_diff_ci_low_pp=succ_diff.ci_low * 100.0,
        success_diff_ci_high_pp=succ_diff.ci_high * 100.0,
        success_prob_a_gt_b=succ_diff.prob_a_gt_b,
        reward_diff=rew_diff.mean_diff,
        reward_diff_ci_low=rew_diff.ci_low,
        reward_diff_ci_high=rew_diff.ci_high,
        reward_iqm_diff=rew_diff.iqm_diff,
        reward_iqm_diff_ci_low=rew_diff.iqm_ci_low,
        reward_iqm_diff_ci_high=rew_diff.iqm_ci_high,
        reward_prob_a_gt_b=rew_diff.prob_a_gt_b,
        bootstrap_resamples=n_resamples,
    )


def _format_p_value(p: float) -> str:
    if p < 1e-4:
        return f"p={p:.1e}"
    if p < 0.001:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def _p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
        }
    )


def _mean_bootstrap_ci(
    values: list[float], *, n_resamples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def _draw_sig_bracket(
    ax: Any,
    x1: float,
    x2: float,
    y: float,
    h: float,
    text: str,
    *,
    color: str = "#1F2937",
) -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.15, c=color)
    ax.text(
        (x1 + x2) / 2.0,
        y + h + 0.8,
        text,
        ha="center",
        va="bottom",
        fontsize=8.3,
        color=color,
        fontweight="bold" if "n.s." not in text else "normal",
    )


def plot_benchmark_comparison(
    results: dict[str, EvalResult],
    out_path: Path,
) -> None:
    """Plot Success Rate (95% Wilson CIs + McNemar brackets) & Avg Max Reward."""
    _apply_pub_style()
    selected = [
        ("bc_mlp_clean", "BC-MLP\n(Spatial\nSoftmax)", COLOR_BC),
        ("act_c100_default_clean", "ACT\n(c=100,\na=100)", COLOR_ACT_LIGHT),
        ("act_c20_a8_noaug_clean", "ACT\n(c=20, a=8\nno aug)", COLOR_ACT),
        ("act_c20_a8_photoaug_clean", "ACT\n(c=20, a=8\nphoto aug)", COLOR_ACT_DARK),
        ("diffusion_ddpm100_clean", "Diffusion\nEMA\n(DDPM-100)", COLOR_DIFF_LIGHT),
        ("diffusion_ddim20_clean", "Diffusion\nEMA\n(DDIM-20)", COLOR_DIFF),
    ]
    available = [item for item in selected if item[0] in results]
    if not available:
        raise ValueError("No core benchmark runs available for benchmark_comparison.png")

    x = np.arange(len(available))
    labels = [lbl for _, lbl, _ in available]
    colors = [col for _, _, col in available]
    res_list = [results[rid] for rid, _, _ in available]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.12, 1]}
    )

    # Panel A: Success Rate (%) + asymmetric 95% Wilson CIs
    succ_pct = [r.success_rate * 100.0 for r in res_list]
    err_lo = [(r.success_rate - r.success_ci95[0]) * 100.0 for r in res_list]
    err_hi = [(r.success_ci95[1] - r.success_rate) * 100.0 for r in res_list]

    bars1 = ax1.bar(
        x,
        succ_pct,
        width=0.62,
        color=colors,
        edgecolor="#1F2937",
        linewidth=0.8,
        yerr=[err_lo, err_hi],
        capsize=4,
        error_kw={"elinewidth": 1.3, "ecolor": "#1F2937"},
        zorder=3,
    )
    for bar, val, hi in zip(bars1, succ_pct, err_hi, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + hi + 1.6,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#111827",
        )

    # Paired McNemar significance brackets
    id_to_idx = {rid: i for i, (rid, _, _) in enumerate(available)}
    if "act_c100_default_clean" in id_to_idx and "act_c20_a8_noaug_clean" in id_to_idx:
        mc = mcnemar_exact(
            [e.success for e in results["act_c20_a8_noaug_clean"].episodes],
            [e.success for e in results["act_c100_default_clean"].episodes],
        )
        _draw_sig_bracket(
            ax1,
            id_to_idx["act_c100_default_clean"],
            id_to_idx["act_c20_a8_noaug_clean"],
            66.0,
            2.2,
            f"{_format_p_value(mc.p_value)} ({_p_stars(mc.p_value)})",
        )
    if "act_c20_a8_noaug_clean" in id_to_idx and "diffusion_ddim20_clean" in id_to_idx:
        mc = mcnemar_exact(
            [e.success for e in results["diffusion_ddim20_clean"].episodes],
            [e.success for e in results["act_c20_a8_noaug_clean"].episodes],
        )
        _draw_sig_bracket(
            ax1,
            id_to_idx["act_c20_a8_noaug_clean"],
            id_to_idx["diffusion_ddim20_clean"],
            84.0,
            2.5,
            f"McNemar {_format_p_value(mc.p_value)} ({_p_stars(mc.p_value)})",
        )
    if "bc_mlp_clean" in id_to_idx and "diffusion_ddim20_clean" in id_to_idx:
        mc = mcnemar_exact(
            [e.success for e in results["diffusion_ddim20_clean"].episodes],
            [e.success for e in results["bc_mlp_clean"].episodes],
        )
        _draw_sig_bracket(
            ax1,
            id_to_idx["bc_mlp_clean"],
            id_to_idx["diffusion_ddim20_clean"],
            94.5,
            2.5,
            f"McNemar {_format_p_value(mc.p_value)} ({_p_stars(mc.p_value)})",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_title("A. Task Success Rate (95% Wilson CI, McNemar Exact)")
    ax1.xaxis.grid(False)

    # Panel B: Avg Max Reward (95% bootstrap CI) + Near-Miss Rate (%) annotations
    rew_vals = [r.avg_max_reward for r in res_list]
    rew_lo = []
    rew_hi = []
    for i, r in enumerate(res_list):
        lo, hi = _mean_bootstrap_ci([ep.max_reward for ep in r.episodes], seed=100 + i)
        rew_lo.append(max(0.0, r.avg_max_reward - lo))
        rew_hi.append(max(0.0, hi - r.avg_max_reward))

    bars2 = ax2.bar(
        x,
        rew_vals,
        width=0.62,
        color=colors,
        edgecolor="#1F2937",
        linewidth=0.8,
        yerr=[rew_lo, rew_hi],
        capsize=4,
        error_kw={"elinewidth": 1.3, "ecolor": "#1F2937"},
        zorder=3,
    )
    ax2.axhline(
        NEAR_MISS_REWARD_THRESHOLD,
        color="#6B7280",
        linestyle=":",
        linewidth=1.2,
        label="Near-miss threshold (r = 0.85)",
    )
    ax2.axhline(
        1.0,
        color="#059669",
        linestyle="--",
        linewidth=1.1,
        label="Success threshold (r = 1.0 / 95% cov)",
    )
    for bar, r, hi in zip(bars2, res_list, rew_hi, strict=True):
        y_pos = r.avg_max_reward + hi + 0.025
        if 0.90 <= y_pos <= 1.02:
            y_pos = 1.025
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(1.07, y_pos),
            f"{r.avg_max_reward:.3f}\n(NM {r.near_miss_rate * 100:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#111827",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0.0, 1.22)
    ax2.set_ylabel("Avg Max Normalized Reward (0–1.0)")
    ax2.set_title("B. Avg Max Reward (95% Bootstrap CI) & Near-Miss Rate")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax2.xaxis.grid(False)

    n_eps = res_list[0].n_episodes
    fig.suptitle(
        f"Closed-Loop PushT Benchmark Comparison (N = {n_eps} Matched Seeds: 0..{n_eps - 1})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_reward_ecdf(results: dict[str, EvalResult], out_path: Path) -> None:
    """Plot Max-Coverage threshold sensitivity curve (1 - ECDF) exposing near-misses."""
    _apply_pub_style()
    curves = [
        ("diffusion_ddim20_clean", "Diffusion EMA (DDIM-20)", COLOR_DIFF, "-", 2.4),
        ("diffusion_ddpm100_clean", "Diffusion EMA (DDPM-100)", COLOR_DIFF_LIGHT, "--", 2.0),
        ("diffusion_ddim10_clean", "Diffusion EMA (DDIM-10)", COLOR_DIFF_TEAL, "-.", 1.9),
        ("act_c20_a8_noaug_clean", "ACT (c=20, a=8, no aug)", COLOR_ACT, "-", 2.3),
        ("act_c20_a8_photoaug_clean", "ACT (c=20, a=8, photo aug)", COLOR_ACT_DARK, "--", 1.9),
        ("act_c100_default_clean", "ACT (c=100, a=100)", COLOR_ACT_LIGHT, ":", 2.1),
        ("bc_mlp_clean", "BC-MLP (SpatialSoftmax)", COLOR_BC, "-", 2.0),
    ]
    available = [c for c in curves if c[0] in results]
    if not available:
        raise ValueError("No runs available for reward_ecdf.png")

    fig, ax = plt.subplots(figsize=(9.8, 5.5))

    # Shaded Near-Miss Zone: 0.85 * 0.95 = 0.8075 coverage up to 0.95 coverage.
    nm_cov = NEAR_MISS_REWARD_THRESHOLD * PUSHT_SUCCESS_THRESHOLD
    ax.axvspan(
        nm_cov * 100.0,
        PUSHT_SUCCESS_THRESHOLD * 100.0,
        color="#FEF3C7",
        alpha=0.65,
        zorder=1,
        label=f"Near-miss zone ({nm_cov * 100:.1f}%–95.0% cov; 0.85 ≤ r < 1.0)",
    )
    ax.axvline(
        PUSHT_SUCCESS_THRESHOLD * 100.0,
        color="#059669",
        linestyle="--",
        linewidth=1.7,
        zorder=2,
        label="PushT success cliff (coverage > 95% / r = 1.0)",
    )

    grid = np.linspace(0.0, 95.0, 400)
    for rid, label, color, ls, lw in available:
        res = results[rid]
        covs = np.array([ep.max_coverage * 100.0 for ep in res.episodes], dtype=np.float64)
        # Strictly-greater at the 95% cliff matches gym-pusht's `coverage > 0.95` semantics.
        frac = np.array(
            [np.mean(covs >= t) * 100.0 if t < 95.0 else res.success_rate * 100.0 for t in grid]
        )
        curve_label = (
            f"{label} ({res.success_rate * 100:.0f}% succ, {res.near_miss_rate * 100:.0f}% NM)"
        )
        ax.step(
            grid,
            frac,
            where="post",
            label=curve_label,
            color=color,
            linestyle=ls,
            linewidth=lw,
            zorder=4,
        )
        # Mark the exact success rate on the 95% cliff.
        ax.scatter(
            [95.0],
            [res.success_rate * 100.0],
            color=color,
            edgecolor="white",
            s=38,
            zorder=5,
        )

    ax.set_xlim(0.0, 98.0)
    ax.set_ylim(-2.0, 104.0)
    ax.set_xlabel("Max Target Coverage Threshold τ (%)")
    ax.set_ylabel("Episodes Achieving Coverage ≥ τ (%)  [1 − ECDF]")
    ax.set_title("Max-Coverage Threshold Sensitivity Curve (Exposing Near-Misses Below 95% Cliff)")

    # Secondary top axis in normalized gym-pusht reward units (reward = coverage / 0.95).
    ax_top = ax.twiny()
    ax_top.set_xlim(0.0, 98.0 / 95.0)
    ax_top.set_xticks([0.0, 0.2, 0.4, 0.6, 0.85, 1.0])
    ax_top.set_xticklabels(["0.00", "0.20", "0.40", "0.60", "0.85", "1.00"])
    ax_top.set_xlabel("Normalized gym-pusht Max Reward (coverage / 0.95)", labelpad=8)
    ax_top.spines["right"].set_visible(False)
    ax_top.grid(False)

    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_latency_pareto(results: dict[str, EvalResult], out_path: Path) -> None:
    """Plot Success Rate vs Chunk-Query p95 Latency and Amortized Step Latency."""
    _apply_pub_style()
    points = [
        ("bc_mlp_clean", "BC-MLP", COLOR_BC, "s", (-4, 10), (7, 7)),
        ("act_c20_sweep_a20", "ACT (a=20)", COLOR_ACT_LIGHT, "^", (7, -11), (-18, -18)),
        ("act_c20_a8_noaug_clean", "ACT (a=8)", COLOR_ACT, "o", (8, 5), (8, 5)),
        ("act_c20_sweep_a1", "ACT (a=1)", COLOR_ACT_DARK, "v", (7, 4), (7, 4)),
        ("act_c20_sweep_a1_te001", "ACT (a=1+TE)", "#3B82F6", "D", (7, -10), (7, 11)),
        ("diffusion_ddim10_clean", "DDIM-10", COLOR_DIFF_TEAL, "P", (-24, -18), (-24, -18)),
        ("diffusion_ddim20_clean", "DDIM-20\n(Pareto)", COLOR_DIFF, "*", (-22, 16), (-22, 16)),
        ("diffusion_ddim100_clean", "DDIM-100", COLOR_DIFF_PURPLE, "X", (-62, -16), (-62, -16)),
        ("diffusion_ddpm100_clean", "DDPM-100", COLOR_DIFF_LIGHT, "o", (-26, 16), (-26, 16)),
    ]
    available = [p for p in points if p[0] in results]
    if not available:
        raise ValueError("No runs available for latency_pareto.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=True)

    # Real-time 10 Hz tick budget shading (100 ms)
    for ax in (ax1, ax2):
        ax.axvline(
            100.0,
            color="#DC2626",
            linestyle="--",
            linewidth=1.7,
            zorder=2,
            label="10 Hz control tick budget (100 ms)",
        )
        ax.axvspan(100.0, 500.0, color="#FEE2E2", alpha=0.45, zorder=1)

    # Connect Diffusion scheduler sweep along latency order
    diff_chain = [
        rid
        for rid in (
            "diffusion_ddim10_clean",
            "diffusion_ddim20_clean",
            "diffusion_ddpm100_clean",
        )
        if rid in results
    ]
    if len(diff_chain) >= 2:
        ax1.plot(
            [results[r].forward_latency_p95_ms for r in diff_chain],
            [results[r].success_rate * 100.0 for r in diff_chain],
            color=COLOR_DIFF,
            linestyle="--",
            linewidth=1.4,
            alpha=0.75,
            zorder=3,
        )
        ax2.plot(
            [results[r].amortized_step_latency_ms for r in diff_chain],
            [results[r].success_rate * 100.0 for r in diff_chain],
            color=COLOR_DIFF,
            linestyle="--",
            linewidth=1.4,
            alpha=0.75,
            zorder=3,
        )

    for rid, label, color, marker, off1, off2 in available:
        res = results[rid]
        y = res.success_rate * 100.0
        yerr = [
            [(res.success_rate - res.success_ci95[0]) * 100.0],
            [(res.success_ci95[1] - res.success_rate) * 100.0],
        ]
        size = 160 if marker == "*" else 78

        ax1.errorbar(
            res.forward_latency_p95_ms,
            y,
            yerr=yerr,
            fmt="none",
            ecolor=color,
            elinewidth=1.2,
            capsize=3,
            alpha=0.75,
            zorder=4,
        )
        ax1.scatter(
            res.forward_latency_p95_ms,
            y,
            color=color,
            marker=marker,
            s=size,
            edgecolor="#111827",
            linewidth=0.8,
            zorder=5,
        )
        ax1.annotate(
            label,
            (res.forward_latency_p95_ms, y),
            xytext=off1,
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold" if "Pareto" in label or label == "ACT (a=8)" else "normal",
            color="#111827",
        )

        ax2.errorbar(
            res.amortized_step_latency_ms,
            y,
            yerr=yerr,
            fmt="none",
            ecolor=color,
            elinewidth=1.2,
            capsize=3,
            alpha=0.75,
            zorder=4,
        )
        ax2.scatter(
            res.amortized_step_latency_ms,
            y,
            color=color,
            marker=marker,
            s=size,
            edgecolor="#111827",
            linewidth=0.8,
            zorder=5,
        )
        ax2.annotate(
            label,
            (res.amortized_step_latency_ms, y),
            xytext=off2,
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold" if "Pareto" in label or label == "ACT (a=8)" else "normal",
            color="#111827",
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.7, 440.0)
    ax1.set_ylim(-5.0, 96.0)
    ax1.set_xlabel("Chunk-Query Forward Latency p95 (ms, log scale)")
    ax1.set_ylabel("Closed-Loop Success Rate (%) — 95% Wilson CI")
    ax1.set_title("A. Worst-Case Control-Tick Latency (Chunk Replan p95)")
    ax1.text(
        112.0,
        85.0,
        "Exceeds 10 Hz\ncontrol tick",
        color="#B91C1C",
        fontsize=8.8,
        fontweight="bold",
    )
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax2.set_xscale("log")
    ax2.set_xlim(0.32, 220.0)
    ax2.set_xlabel("Amortized Step Latency (ms / env step, log scale)")
    ax2.set_title("B. Amortized Latency Hides 229 ms DDPM Replan Stalls")
    ax2.text(
        8.5,
        6.5,
        "DDPM-100 looks <100 ms amortized (29.2 ms/step)\n"
        "but stalls the loop for 229.2 ms every 8th step",
        fontsize=8.0,
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"},
    )

    fig.suptitle(
        "Real-Time Latency vs. Closed-Loop Success Pareto Frontier (RTX 5080, CUDA Synced)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_perturbation_robustness(results: dict[str, EvalResult], out_path: Path) -> None:
    """Plot matched-cadence (a=8) degradation curves across delay, noise, and occlusion."""
    _apply_pub_style()
    act_delay_ids = [
        "act_c20_a8_noaug_clean",
        "stress_act_delay1_both",
        "stress_act_delay2_both",
        "stress_act_delay3_both",
    ]
    diff_delay_ids = [
        "diffusion_ddim20_clean",
        "stress_diffusion_delay1_both",
        "stress_diffusion_delay2_both",
        "stress_diffusion_delay3_both",
    ]
    if not all(rid in results for rid in act_delay_ids + diff_delay_ids):
        raise ValueError("Missing delay stress-test runs for perturbation_robustness.png")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.0, 1.2]}
    )

    # Panel A: Observation Staleness Curve (delay=0..3 both + vision-only isolate at delay=2)
    delays = np.array([0, 1, 2, 3])
    for series_ids, label, color, marker, offset in [
        (diff_delay_ids, "Diffusion EMA (DDIM-20, a=8) — both", COLOR_DIFF, "o", -0.04),
        (act_delay_ids, "ACT (c=20, a=8) — both", COLOR_ACT, "s", 0.04),
    ]:
        ys = [results[rid].success_rate * 100.0 for rid in series_ids]
        ylo = [
            (results[rid].success_rate - results[rid].success_ci95[0]) * 100.0 for rid in series_ids
        ]
        yhi = [
            (results[rid].success_ci95[1] - results[rid].success_rate) * 100.0 for rid in series_ids
        ]
        ax1.errorbar(
            delays + offset,
            ys,
            yerr=[ylo, yhi],
            label=label,
            color=color,
            marker=marker,
            markersize=7,
            linewidth=2.2,
            capsize=4,
            zorder=4,
        )
        for d, y, hi, lo in zip(delays, ys, yhi, ylo, strict=True):
            if color == COLOR_DIFF:
                ax1.text(
                    d + offset,
                    y + hi + 1.8,
                    f"{y:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                    color=color,
                )
            else:
                ax1.text(
                    d + offset,
                    y - lo - 1.8,
                    f"{y:.0f}%",
                    ha="center",
                    va="top",
                    fontsize=8.8,
                    fontweight="bold",
                    color=color,
                )

    # Vision-only camera lag markers at delay=2
    if "stress_act_delay2_vision" in results:
        r_av = results["stress_act_delay2_vision"]
        ax1.scatter(
            [2.08],
            [r_av.success_rate * 100.0],
            color="white",
            edgecolor=COLOR_ACT,
            linewidth=2.0,
            marker="s",
            s=80,
            zorder=5,
            label="ACT delay=2 (vision-only lag)",
        )
        ax1.annotate(
            f"vision-only: {r_av.success_rate * 100:.0f}%",
            (2.08, r_av.success_rate * 100.0),
            xytext=(12, -26),
            textcoords="offset points",
            fontsize=8.2,
            color=COLOR_ACT,
            arrowprops={"arrowstyle": "->", "color": COLOR_ACT, "lw": 1.0},
        )
    if "stress_diffusion_delay2_vision" in results:
        r_dv = results["stress_diffusion_delay2_vision"]
        ax1.scatter(
            [1.92],
            [r_dv.success_rate * 100.0],
            color="white",
            edgecolor=COLOR_DIFF,
            linewidth=2.0,
            marker="o",
            s=80,
            zorder=5,
            label="Diffusion delay=2 (vision-only lag)",
        )

    ax1.set_xticks(delays)
    ax1.set_xticklabels(
        [
            "k=0\n(0 ms;\n0–7 stale)",
            "k=1\n(100 ms;\n1–8 stale)",
            "k=2\n(200 ms;\n2–9 stale)",
            "k=3\n(300 ms;\n3–10 stale)",
        ]
    )
    ax1.set_xlim(-0.35, 3.45)
    ax1.set_ylim(-6.0, 98.0)
    ax1.set_xlabel("Observation Delay k (steps at 10 Hz; effective chunk staleness)")
    ax1.set_ylabel("Closed-Loop Success Rate (%) — 95% Wilson CI")
    ax1.set_title("A. Observation Staleness (Matched Cadence a=8)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel B: Grouped Bar Comparison across all Stress Conditions
    conditions = [
        ("Clean", "act_c20_a8_noaug_clean", "diffusion_ddim20_clean"),
        ("Delay=2\n(both)", "stress_act_delay2_both", "stress_diffusion_delay2_both"),
        ("Delay=2\n(vision)", "stress_act_delay2_vision", "stress_diffusion_delay2_vision"),
        ("Delay=3\n(both)", "stress_act_delay3_both", "stress_diffusion_delay3_both"),
        ("Noise\nσ=15", "stress_act_noise15", "stress_diffusion_noise15"),
        ("Occl.\n24×24", "stress_act_occlusion24", "stress_diffusion_occlusion24"),
    ]
    x = np.arange(len(conditions))
    width = 0.36

    act_vals, act_lo, act_hi = [], [], []
    diff_vals, diff_lo, diff_hi = [], [], []
    for _, aid, did in conditions:
        ra, rd = results[aid], results[did]
        act_vals.append(ra.success_rate * 100.0)
        act_lo.append((ra.success_rate - ra.success_ci95[0]) * 100.0)
        act_hi.append((ra.success_ci95[1] - ra.success_rate) * 100.0)
        diff_vals.append(rd.success_rate * 100.0)
        diff_lo.append((rd.success_rate - rd.success_ci95[0]) * 100.0)
        diff_hi.append((rd.success_ci95[1] - rd.success_rate) * 100.0)

    ax2.bar(
        x - width / 2,
        act_vals,
        width=width,
        color=COLOR_ACT,
        edgecolor="#1F2937",
        linewidth=0.75,
        yerr=[act_lo, act_hi],
        capsize=3.5,
        error_kw={"elinewidth": 1.15, "ecolor": "#1F2937"},
        label="ACT (c=20, a=8)",
        zorder=3,
    )
    ax2.bar(
        x + width / 2,
        diff_vals,
        width=width,
        color=COLOR_DIFF,
        edgecolor="#1F2937",
        linewidth=0.75,
        yerr=[diff_lo, diff_hi],
        capsize=3.5,
        error_kw={"elinewidth": 1.15, "ecolor": "#1F2937"},
        label="Diffusion EMA (DDIM-20, a=8)",
        zorder=3,
    )

    for idx, (_, aid, did) in enumerate(conditions):
        ra, rd = results[aid], results[did]
        if ra.success_rate == 0.0 and rd.success_rate == 0.0:
            ax2.text(
                idx,
                11.5,
                f"0% / 0%\n(r={ra.avg_max_reward:.2f} vs {rd.avg_max_reward:.2f})",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#374151",
            )
            continue
        mc = mcnemar_exact(
            [e.success for e in rd.episodes],
            [e.success for e in ra.episodes],
        )
        if mc.p_value < 0.05:
            top = max(
                ra.success_ci95[1] * 100.0,
                rd.success_ci95[1] * 100.0,
            )
            _draw_sig_bracket(
                ax2,
                idx - width / 2,
                idx + width / 2,
                top + 2.0,
                1.8,
                f"{_p_stars(mc.p_value)}",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([c[0] for c in conditions])
    ax2.set_ylim(0.0, 92.0)
    ax2.set_ylabel("Closed-Loop Success Rate (%) — 95% Wilson CI")
    ax2.set_title("B. Delay vs. Visual Perturbations (* p<0.05, ** p<0.01, *** p<0.001)")
    ax2.legend(
        handles=[
            Patch(facecolor=COLOR_ACT, edgecolor="#1F2937", label="ACT (c=20, a=8)"),
            Patch(facecolor=COLOR_DIFF, edgecolor="#1F2937", label="Diffusion EMA (DDIM-20, a=8)"),
        ],
        loc="upper right",
        frameon=True,
        framealpha=0.92,
    )
    ax2.xaxis.grid(False)

    fig.suptitle(
        "Closed-Loop Deployment Perturbation Stress-Test (N = 50 Matched Seeds, a = 8)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_rtc_delay_mitigation(results: dict[str, EvalResult], out_path: Path) -> None:
    """Plot 2-panel Slice 7 RTC figure: Success vs Delay (d=0..3) and Smoothness/Latency."""
    _apply_pub_style()
    required = [
        "rtc_sync_d0",
        "rtc_sync_d1",
        "rtc_sync_d2",
        "rtc_sync_d3",
        "rtc_async_naive_d1",
        "rtc_async_naive_d2",
        "rtc_async_naive_d3",
        "rtc_async_repaint_d1",
        "rtc_async_repaint_d2",
        "rtc_async_repaint_d3",
        "rtc_async_pigdm_d1",
        "rtc_async_pigdm_d2",
        "rtc_async_pigdm_d3",
    ]
    if not all(rid in results for rid in required):
        raise ValueError("Missing RTC benchmark runs for rtc_delay_mitigation.png")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # Panel A: Success Rate across simulated inference delay d in {0, 1, 2, 3}
    delays = np.array([0, 1, 2, 3], dtype=np.float64)
    series_specs = [
        (
            ["rtc_sync_d0", "rtc_sync_d1", "rtc_sync_d2", "rtc_sync_d3"],
            "Sync Delayed (46.9 ms p95)",
            COLOR_BC,
            "o",
            ":",
            -0.06,
        ),
        (
            ["rtc_sync_d0", "rtc_async_naive_d1", "rtc_async_naive_d2", "rtc_async_naive_d3"],
            "Async Naive (46.9 ms p95)",
            COLOR_DIFF_LIGHT,
            "s",
            "--",
            -0.02,
        ),
        (
            [
                "rtc_sync_d0",
                "rtc_async_repaint_d1",
                "rtc_async_repaint_d2",
                "rtc_async_repaint_d3",
            ],
            "Async RePaint (51.7 ms p95)",
            COLOR_ACT,
            "^",
            "-.",
            0.02,
        ),
        (
            ["rtc_sync_d0", "rtc_async_pigdm_d1", "rtc_async_pigdm_d2", "rtc_async_pigdm_d3"],
            "Async ΠGDM RTC, β=1.0 (92.4 ms p95)",
            COLOR_DIFF_TEAL,
            "D",
            "-",
            0.06,
        ),
    ]

    for ids, label, color, marker, ls, x_off in series_specs:
        xs = np.array([0.0] + [d + x_off for d in (1.0, 2.0, 3.0)])
        ys = [results[rid].success_rate * 100.0 for rid in ids]
        ylo = [(results[rid].success_rate - results[rid].success_ci95[0]) * 100.0 for rid in ids]
        yhi = [(results[rid].success_ci95[1] - results[rid].success_rate) * 100.0 for rid in ids]
        ax1.errorbar(
            xs,
            ys,
            yerr=[ylo, yhi],
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.3 if color == COLOR_DIFF_TEAL else 1.9,
            markersize=7.2 if color == COLOR_DIFF_TEAL else 6.4,
            capsize=3.8,
            zorder=5 if color == COLOR_DIFF_TEAL else 4,
        )

    # Annotate key d=3 recovery endpoints cleanly
    r_sync3 = results["rtc_sync_d3"]
    r_naive3 = results["rtc_async_naive_d3"]
    r_rtc3 = results["rtc_async_pigdm_d3"]
    mc_sync = mcnemar_exact(
        [e.success for e in r_rtc3.episodes], [e.success for e in r_sync3.episodes]
    )
    ax1.annotate(
        f"ΠGDM RTC: {r_rtc3.success_rate * 100:.0f}%\n"
        f"(+{(r_rtc3.success_rate - r_sync3.success_rate) * 100:.0f} pp vs Sync, "
        f"{_format_p_value(mc_sync.p_value)})",
        (3.06, r_rtc3.success_rate * 100.0),
        xytext=(-170, 44),
        textcoords="offset points",
        fontsize=8.3,
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ECFDF5", "edgecolor": COLOR_DIFF_TEAL},
        arrowprops={"arrowstyle": "->", "color": COLOR_DIFF_TEAL, "lw": 1.2},
    )
    ax1.annotate(
        f"Sync: {r_sync3.success_rate * 100:.0f}%",
        (2.94, r_sync3.success_rate * 100.0),
        xytext=(-68, -24),
        textcoords="offset points",
        fontsize=8.3,
        fontweight="bold",
        color="#475569",
        arrowprops={"arrowstyle": "->", "color": COLOR_BC, "lw": 1.0},
    )
    ax1.annotate(
        f"Naive: {r_naive3.success_rate * 100:.0f}%",
        (2.98, r_naive3.success_rate * 100.0),
        xytext=(-78, -14),
        textcoords="offset points",
        fontsize=8.2,
        color="#B45309",
    )

    ax1.set_xticks(delays)
    ax1.set_xticklabels(
        [
            "d=0\n(0 ms)",
            "d=1\n(100 ms)",
            "d=2\n(200 ms)",
            "d=3\n(300 ms)",
        ]
    )
    ax1.set_xlim(-0.3, 3.45)
    ax1.set_ylim(10.0, 103.0)
    ax1.set_xlabel("Simulated Inference Delay d (steps at 10 Hz)")
    ax1.set_ylabel("Closed-Loop Success Rate (%) — 95% Wilson CI")
    ax1.set_title("A. Delay Mitigation on Frozen Diffusion EMA (Zero Retraining)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=8.3)

    # Panel B: Chunk-Boundary Action Jump (mean px, with p95 annotations) & VJP Latency Trade-off
    x = np.arange(3)  # d=1, d=2, d=3
    width = 0.20
    method_bars = [
        ("Sync Delayed", ["rtc_sync_d1", "rtc_sync_d2", "rtc_sync_d3"], COLOR_BC, -1.5 * width),
        (
            "Async Naive",
            ["rtc_async_naive_d1", "rtc_async_naive_d2", "rtc_async_naive_d3"],
            COLOR_DIFF_LIGHT,
            -0.5 * width,
        ),
        (
            "Async RePaint",
            ["rtc_async_repaint_d1", "rtc_async_repaint_d2", "rtc_async_repaint_d3"],
            COLOR_ACT,
            0.5 * width,
        ),
        (
            "Async ΠGDM RTC",
            ["rtc_async_pigdm_d1", "rtc_async_pigdm_d2", "rtc_async_pigdm_d3"],
            COLOR_DIFF_TEAL,
            1.5 * width,
        ),
    ]

    for mlabel, rids, color, offset in method_bars:
        means = [float(results[rid].mean_boundary_jump or 0.0) for rid in rids]
        bars = ax2.bar(
            x + offset,
            means,
            width=width,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.75,
            label=mlabel,
            zorder=3,
        )
        for bar, val in zip(bars, means, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.45,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#111827",
                fontweight="bold" if color == COLOR_DIFF_TEAL else "normal",
            )

    if results["rtc_sync_d0"].mean_boundary_jump is not None:
        clean_jump = float(results["rtc_sync_d0"].mean_boundary_jump)
        ax2.axhline(
            clean_jump,
            color="#6B7280",
            linestyle="--",
            linewidth=1.2,
            zorder=2,
            label=f"Clean d=0 baseline ({clean_jump:.1f} px)",
        )

    avg_p95_sync = float(
        np.mean([results[f"rtc_sync_d{d}"].forward_latency_p95_ms for d in (1, 2, 3)])
    )
    avg_p95_rep = float(
        np.mean([results[f"rtc_async_repaint_d{d}"].forward_latency_p95_ms for d in (1, 2, 3)])
    )
    avg_p95_rtc = float(
        np.mean([results[f"rtc_async_pigdm_d{d}"].forward_latency_p95_ms for d in (1, 2, 3)])
    )
    ax2.text(
        0.03,
        0.96,
        "Chunk-Query Latency p95 (100 ms 10 Hz budget):\n"
        f"• Sync / Async Naive:  {avg_p95_sync:.1f} ms  (1.00×)\n"
        f"• Async RePaint:       {avg_p95_rep:.1f} ms  ({avg_p95_rep / avg_p95_sync:.2f}×)\n"
        f"• Async ΠGDM RTC:      {avg_p95_rtc:.1f} ms  ({avg_p95_rtc / avg_p95_sync:.2f}× VJP)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=8.1,
        color="#1F2937",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(["d=1 (100 ms)", "d=2 (200 ms)", "d=3 (300 ms)"])
    ax2.set_ylim(0.0, 29.5)
    ax2.set_xlabel("Simulated Inference Delay d")
    ax2.set_ylabel("Mean Chunk-Boundary Action Jump ||Δa||₂ (px)")
    ax2.set_title("B. Chunk-Boundary Smoothness & VJP Latency Trade-off")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.9)
    ax2.xaxis.grid(False)

    fig.suptitle(
        "Inference-Time Real-Time Chunking (RTC) on Frozen Diffusion EMA DDIM-20 (N = 50 Seeds)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_multiseed_variance(
    multiseed_groups: dict[str, MultiSeedGroupSummary],
    out_path: Path,
) -> None:
    """Plot 2-panel Slice 8 multi-seed variance & hierarchical CI figure (3 seeds x 50 evals)."""
    _apply_pub_style()
    ordered_specs = [
        ("act_clean", "ACT\nClean", COLOR_ACT),
        ("diffusion_ddpm100_clean", "Diff\nDDPM-100", COLOR_DIFF_LIGHT),
        ("diffusion_ddim20_clean", "Diff\nDDIM-20", COLOR_DIFF),
        ("diffusion_ddim10_clean", "Diff\nDDIM-10", COLOR_DIFF_TEAL),
        ("act_delay3", "ACT\nDelay=3", COLOR_ACT),
        ("diffusion_ddim20_delay3", "Diff\nDelay=3", COLOR_DIFF),
        ("act_noise15", "ACT\nNoise=15", COLOR_ACT),
        ("diffusion_ddim20_noise15", "Diff\nNoise=15", COLOR_DIFF),
    ]
    available = [s for s in ordered_specs if s[0] in multiseed_groups]
    if len(available) < 6:
        raise ValueError("Insufficient multi-seed groups for multiseed_variance.png")

    x_positions: list[float] = []
    cur = 0.0
    prev_regime = ""
    for gid, _, _ in available:
        regime = "clean" if "clean" in gid else ("delay3" if "delay3" in gid else "noise15")
        if prev_regime and regime != prev_regime:
            cur += 0.65
        x_positions.append(cur)
        cur += 1.0
        prev_regime = regime
    xs = np.array(x_positions, dtype=np.float64)

    seed_markers = [("1000", "o", -0.14), ("1001", "s", 0.0), ("1002", "^", 0.14)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.9))

    dividers: list[float] = []
    for i in range(1, len(available)):
        if xs[i] - xs[i - 1] > 1.2:
            dividers.append((xs[i - 1] + xs[i]) / 2.0)

    for ax in (ax1, ax2):
        for dx in dividers:
            ax.axvline(dx, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)

    for idx, (gid, _, color) in enumerate(available):
        g = multiseed_groups[gid]
        x = xs[idx]
        mean_pct = g.success_mean * 100.0
        sd_pct = g.success_sd * 100.0
        lo_err = max(0.0, (g.success_mean - g.success_ci_low) * 100.0)
        hi_err = max(0.0, (g.success_ci_high - g.success_mean) * 100.0)

        ax1.bar(
            x,
            mean_pct,
            width=0.64,
            color=color,
            alpha=0.28,
            edgecolor=color,
            linewidth=1.3,
            zorder=2,
        )
        ax1.errorbar(
            x,
            mean_pct,
            yerr=[[lo_err], [hi_err]],
            fmt="none",
            ecolor="#111827",
            elinewidth=1.45,
            capsize=4.2,
            zorder=4,
        )
        for s_idx, (s_lbl, marker, jitter) in enumerate(seed_markers):
            if s_idx < len(g.per_seed_success_rates):
                sv = g.per_seed_success_rates[s_idx] * 100.0
                ax1.scatter(
                    x + jitter,
                    sv,
                    color=color,
                    edgecolor="#111827",
                    linewidth=0.85,
                    marker=marker,
                    s=46,
                    zorder=5,
                    label=f"Train seed {s_lbl}" if idx == 0 else None,
                )

        top_y = max(mean_pct + hi_err, max(g.per_seed_success_rates) * 100.0)
        ax1.text(
            x,
            min(96.0, top_y + 2.2),
            f"{mean_pct:.1f}%\n±{sd_pct:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="#111827",
        )

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in available], fontsize=8.4)
    ax1.set_ylim(-3.5, 114.0)
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_title("A. Success Rate: 3-Seed Strip, Mean ± SD & Hierarchical 95% CI")
    ax1.xaxis.grid(False)

    for idx, (gid, _, color) in enumerate(available):
        g = multiseed_groups[gid]
        x = xs[idx]
        lo_err = max(0.0, g.reward_mean - g.reward_ci_low)
        hi_err = max(0.0, g.reward_ci_high - g.reward_mean)

        ax2.bar(
            x,
            g.reward_mean,
            width=0.64,
            color=color,
            alpha=0.25,
            edgecolor=color,
            linewidth=1.3,
            zorder=2,
        )
        ax2.errorbar(
            x - 0.12,
            g.reward_mean,
            yerr=[[lo_err], [hi_err]],
            fmt="none",
            ecolor="#111827",
            elinewidth=1.35,
            capsize=3.5,
            zorder=4,
            label="Mean (95% Hier. CI)" if idx == 0 else None,
        )
        iqm_lo = max(0.0, g.reward_iqm - g.reward_iqm_ci_low)
        iqm_hi = max(0.0, g.reward_iqm_ci_high - g.reward_iqm)
        ax2.errorbar(
            x + 0.15,
            g.reward_iqm,
            yerr=[[iqm_lo], [iqm_hi]],
            fmt="D",
            color="#111827",
            mfc="white",
            mec="#111827",
            markersize=5.2,
            elinewidth=1.2,
            capsize=3.0,
            zorder=6,
            label="rliable IQM (95% Hier. CI)" if idx == 0 else None,
        )
        for s_idx, (_, marker, jitter) in enumerate(seed_markers):
            if s_idx < len(g.per_seed_avg_rewards):
                rv = g.per_seed_avg_rewards[s_idx]
                ax2.scatter(
                    x + jitter * 0.85,
                    rv,
                    color=color,
                    edgecolor="#111827",
                    linewidth=0.8,
                    marker=marker,
                    s=40,
                    zorder=5,
                )

        top_y = max(
            g.reward_mean + hi_err,
            g.reward_iqm + iqm_hi,
            max(g.per_seed_avg_rewards),
        )
        y_text = top_y + 0.022
        if 0.94 <= y_text <= 1.015:
            y_text = 1.022
        ax2.text(
            x,
            min(1.045, y_text),
            f"{g.reward_mean:.3f}\n±{g.reward_sd:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#111827",
        )

    ax2.axhline(
        NEAR_MISS_REWARD_THRESHOLD,
        color="#6B7280",
        linestyle=":",
        linewidth=1.1,
        zorder=1,
        label="Near-miss (r=0.85)",
    )
    ax2.axhline(
        1.0,
        color="#059669",
        linestyle="--",
        linewidth=1.0,
        zorder=1,
        label="Success cliff (r=1.0)",
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl, _ in available], fontsize=8.4)
    ax2.set_ylim(0.35, 1.20)
    ax2.set_ylabel("Normalized Max Reward (0–1.0)")
    ax2.set_title("B. Avg Max Reward & rliable IQM (3 Seeds × 50 Eval Seeds = 150 Rollouts)")
    ax2.xaxis.grid(False)

    regime_spans = [
        ("Clean (d=0)", xs[0], xs[3]),
        ("Delay k=3", xs[4], xs[5]),
        ("Noise σ=15", xs[6], xs[7]),
    ]
    for r_title, x_lo, x_hi in regime_spans:
        ax1.text(
            (x_lo + x_hi) / 2.0,
            110.5,
            r_title,
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#334155",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F1F5F9", "edgecolor": "#CBD5E1"},
        )
        ax2.text(
            (x_lo + x_hi) / 2.0,
            1.175,
            r_title,
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#334155",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F1F5F9", "edgecolor": "#CBD5E1"},
        )

    ax1.legend(
        loc="upper right", bbox_to_anchor=(1.0, 0.89), frameon=True, framealpha=0.94, fontsize=8.0
    )
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.9)

    fig.suptitle(
        "Multi-Seed Training Replication & Hierarchical Variance Audit "
        "(K = 3 Training Seeds × N = 50 Eval Seeds)",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def render_markdown_tables(report: BenchmarkReport) -> str:
    """Render reproducible GitHub-flavored Markdown tables strictly from report data."""
    lines: list[str] = []

    def _run_row(rid: str) -> str:
        r = report.runs[rid]
        ci = f"[{r.success_ci_low * 100:.1f}%, {r.success_ci_high * 100:.1f}%]"
        return (
            f"| {r.label} | "
            f"**{r.success_rate * 100:.1f}%** {ci} | "
            f"{r.avg_max_reward:.4f} ({r.avg_max_coverage * 100:.1f}%) | "
            f"{r.near_miss_rate * 100:.1f}% | "
            f"{r.forward_latency_p50_ms:.2f} / {r.forward_latency_p95_ms:.2f} ms | "
            f"{r.amortized_step_latency_ms:.2f} ms |"
        )

    lines.append("### Core Benchmark Results (N = 50 Matched Seeds: 0..49)")
    lines.append("")
    lines.append(
        "| Policy | Success Rate (95% Wilson CI) | Avg Max Reward (Cov) | Near-Miss (≥0.85) "
        "| Chunk Query p50 / p95 | Amortized / Step |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for rid in CORE_BENCHMARK_IDS:
        if rid in report.runs:
            lines.append(_run_row(rid))

    lines.append("")
    lines.append("### ACT Eval-Time Replanning Sweep (`act_c20_a8_noaug`, `050000`)")
    lines.append("")
    lines.append(
        "| Setting | Success Rate (95% Wilson CI) | Avg Max Reward (Cov) | Near-Miss (≥0.85) "
        "| Chunk Query p50 / p95 | Amortized / Step |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for rid in ACT_SWEEP_IDS:
        if rid in report.runs:
            lines.append(_run_row(rid))

    lines.append("")
    lines.append("### Closed-Loop Perturbation Stress-Test (Matched Cadence `n_action_steps=8`)")
    lines.append("")
    lines.append(
        "| Condition | ACT (c=20, a=8) Success [95% CI] | ACT Reward (NM) "
        "| Diffusion DDIM-20 Success [95% CI] | Diffusion Reward (NM) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    stress_pairs = [
        ("Clean (`delay=0`)", "act_c20_a8_noaug_clean", "diffusion_ddim20_clean"),
        (
            "Obs Delay `k=1` (100 ms, both)",
            "stress_act_delay1_both",
            "stress_diffusion_delay1_both",
        ),
        (
            "Obs Delay `k=2` (200 ms, both)",
            "stress_act_delay2_both",
            "stress_diffusion_delay2_both",
        ),
        (
            "Obs Delay `k=3` (300 ms, both)",
            "stress_act_delay3_both",
            "stress_diffusion_delay3_both",
        ),
        (
            "Camera Lag `k=2` (vision-only)",
            "stress_act_delay2_vision",
            "stress_diffusion_delay2_vision",
        ),
        ("Gaussian Noise (`σ=15`)", "stress_act_noise15", "stress_diffusion_noise15"),
        ("Black Occlusion (`24×24 px`)", "stress_act_occlusion24", "stress_diffusion_occlusion24"),
    ]
    for cname, aid, did in stress_pairs:
        if aid in report.runs and did in report.runs:
            ra, rd = report.runs[aid], report.runs[did]
            ci_a = f"[{ra.success_ci_low * 100:.1f}%, {ra.success_ci_high * 100:.1f}%]"
            ci_d = f"[{rd.success_ci_low * 100:.1f}%, {rd.success_ci_high * 100:.1f}%]"
            lines.append(
                f"| {cname} | "
                f"{ra.success_rate * 100:.1f}% {ci_a} | "
                f"{ra.avg_max_reward:.4f} ({ra.near_miss_rate * 100:.0f}%) | "
                f"**{rd.success_rate * 100:.1f}%** {ci_d} | "
                f"{rd.avg_max_reward:.4f} ({rd.near_miss_rate * 100:.0f}%) |"
            )

    if all(rid in report.runs for rid in RTC_BENCHMARK_IDS):
        lines.append("")
        lines.append(
            "### Inference-Time Real-Time Chunking (RTC) Delay Mitigation "
            "(Frozen Diffusion EMA DDIM-20, `s=8`, `β=1.0`, `N=50`)"
        )
        lines.append("")
        lines.append(
            "| Execution Mode & Delay | Success Rate (95% Wilson CI) | Avg Max Reward (Cov) "
            "| Near-Miss (≥0.85) | Boundary Jump (mean / p95) | Chunk Query p95 |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for rid in RTC_BENCHMARK_IDS:
            r = report.runs[rid]
            ci = f"[{r.success_ci_low * 100:.1f}%, {r.success_ci_high * 100:.1f}%]"
            jmp = (
                f"{r.mean_boundary_jump:.2f} / {r.p95_boundary_jump:.2f} px"
                if r.mean_boundary_jump is not None and r.p95_boundary_jump is not None
                else "n/a"
            )
            lines.append(
                f"| {r.label} | "
                f"**{r.success_rate * 100:.1f}%** {ci} | "
                f"{r.avg_max_reward:.4f} ({r.avg_max_coverage * 100:.1f}%) | "
                f"{r.near_miss_rate * 100:.1f}% | "
                f"{jmp} | "
                f"{r.forward_latency_p95_ms:.2f} ms |"
            )

    lines.append("")
    lines.append(
        "### Matched-Seed Paired Statistical Tests (McNemar Exact & 10,000-Resample Bootstrap)"
    )
    lines.append("")
    lines.append(
        "| Comparison (A vs B) | Δ Success (pp) | Discordant (A-only / B-only) | McNemar p-value "
        "| Δ Avg Max Reward [95% Bootstrap CI] |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for pc in report.paired_comparisons:
        p_str = (
            f"{pc.mcnemar_p_value:.2e}"
            if pc.mcnemar_p_value < 1e-3
            else f"{pc.mcnemar_p_value:.4f}"
        )
        lines.append(
            f"| {pc.name} | {pc.success_diff_pp:+.1f} pp | "
            f"{pc.mcnemar_a_only} / {pc.mcnemar_b_only} | "
            f"{p_str} ({_p_stars(pc.mcnemar_p_value)}) | "
            f"{pc.reward_diff:+.4f} [{pc.reward_diff_ci_low:+.4f}, {pc.reward_diff_ci_high:+.4f}] |"
        )

    if report.multiseed_groups:
        lines.append("")
        lines.append(
            "### Multi-Seed Training Replication "
            "(K = 3 Training Seeds × N = 50 Eval Seeds = 150 Rollouts)"
        )
        lines.append("")
        lines.append(
            "| Policy & Condition | Per-Seed Success (1000 / 1001 / 1002) | Mean ± SD "
            "| Hier. 95% CI | Avg Max Reward ± SD [Hier. 95% CI] | rliable IQM [Hier. 95% CI] |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for gid, _, _, _, _ in MULTISEED_GROUPS:
            if gid not in report.multiseed_groups:
                continue
            g = report.multiseed_groups[gid]
            per_s = " / ".join(f"{v * 100:.0f}%" for v in g.per_seed_success_rates)
            s_ci = f"[{g.success_ci_low * 100:.1f}%, {g.success_ci_high * 100:.1f}%]"
            r_ci = f"[{g.reward_ci_low:.4f}, {g.reward_ci_high:.4f}]"
            iqm_ci = f"[{g.reward_iqm_ci_low:.4f}, {g.reward_iqm_ci_high:.4f}]"
            lines.append(
                f"| {g.label} | {per_s} | "
                f"**{g.success_mean * 100:.1f}% ± {g.success_sd * 100:.1f}%** | "
                f"{s_ci} | "
                f"{g.reward_mean:.4f} ± {g.reward_sd:.4f} {r_ci} | "
                f"{g.reward_iqm:.4f} {iqm_ci} |"
            )

    if report.multiseed_comparisons:
        lines.append("")
        lines.append(
            "### Multi-Seed Cross-Seed Replication Audit (Two-Level Hierarchical Bootstrap)"
        )
        lines.append("")
        lines.append(
            "| Comparison (A vs B) | Seed Pairing | Δ Success [Hier. 95% CI] "
            "| P(A > B) | Δ Avg Reward [Hier. 95% CI] | Δ IQM Reward [Hier. 95% CI] |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for mc in report.multiseed_comparisons:
            pairing = "Paired seeds" if mc.paired_training_seeds else "Indep. seeds"
            lines.append(
                f"| {mc.name} | {pairing} | "
                f"**{mc.success_diff_pp:+.1f} pp** "
                f"[{mc.success_diff_ci_low_pp:+.1f}, {mc.success_diff_ci_high_pp:+.1f}] | "
                f"{mc.success_prob_a_gt_b * 100:.1f}% | "
                f"{mc.reward_diff:+.4f} "
                f"[{mc.reward_diff_ci_low:+.4f}, {mc.reward_diff_ci_high:+.4f}] | "
                f"{mc.reward_iqm_diff:+.4f} "
                f"[{mc.reward_iqm_diff_ci_low:+.4f}, {mc.reward_iqm_diff_ci_high:+.4f}] |"
            )

    return "\n".join(lines) + "\n"


def generate_report(
    results_dir: str | Path = Path("results"),
    assets_dir: str | Path = Path("assets"),
    *,
    summary_json_out: str | Path | None = None,
    markdown_out: str | Path | None = None,
    n_bootstrap: int = 10_000,
) -> BenchmarkReport:
    """Load all results JSONs, compute paired stats, and generate all 4 publication figures."""
    res_dir = Path(results_dir)
    fig_dir = Path(assets_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    results = load_eval_results(res_dir)
    seeds = list(next(iter(results.values())).seeds)

    run_summaries = {rid: summarize_run(res) for rid, res in sorted(results.items())}

    paired_comparisons: list[PairedComparison] = []
    for idx, (name, run_a, run_b, group) in enumerate(PAIRED_TEST_SPECS):
        if run_a in results and run_b in results:
            paired_comparisons.append(
                compute_paired_comparison(
                    name,
                    group,
                    results[run_a],
                    results[run_b],
                    n_resamples=n_bootstrap,
                    seed=idx,
                )
            )

    figure_paths: dict[str, str] = {}
    bench_path = fig_dir / "benchmark_comparison.png"
    plot_benchmark_comparison(results, bench_path)
    figure_paths["benchmark_comparison"] = str(bench_path)

    ecdf_path = fig_dir / "reward_ecdf.png"
    plot_reward_ecdf(results, ecdf_path)
    figure_paths["reward_ecdf"] = str(ecdf_path)

    pareto_path = fig_dir / "latency_pareto.png"
    plot_latency_pareto(results, pareto_path)
    figure_paths["latency_pareto"] = str(pareto_path)

    if all(
        rid in results
        for rid in (
            "act_c20_a8_noaug_clean",
            "stress_act_delay1_both",
            "stress_act_delay2_both",
            "stress_act_delay3_both",
            "diffusion_ddim20_clean",
            "stress_diffusion_delay1_both",
            "stress_diffusion_delay2_both",
            "stress_diffusion_delay3_both",
        )
    ):
        pert_path = fig_dir / "perturbation_robustness.png"
        plot_perturbation_robustness(results, pert_path)
        figure_paths["perturbation_robustness"] = str(pert_path)

    if all(rid in results for rid in RTC_BENCHMARK_IDS):
        rtc_path = fig_dir / "rtc_delay_mitigation.png"
        plot_rtc_delay_mitigation(results, rtc_path)
        figure_paths["rtc_delay_mitigation"] = str(rtc_path)

    multiseed_groups: dict[str, MultiSeedGroupSummary] = {}
    group_run_ids: dict[str, tuple[str, ...]] = {}
    for g_idx, (gid, label, family, cond, seed_pairs) in enumerate(MULTISEED_GROUPS):
        if all(rid in results for _, rid in seed_pairs):
            multiseed_groups[gid] = summarize_multiseed_group(
                gid,
                label,
                family,
                cond,
                seed_pairs,
                results,
                n_resamples=n_bootstrap,
                seed=5000 + g_idx,
            )
            group_run_ids[gid] = tuple(rid for _, rid in seed_pairs)

    multiseed_comparisons: list[MultiSeedComparison] = []
    for c_idx, (cname, ga, gb, paired_train) in enumerate(MULTISEED_DIFF_SPECS):
        if ga in group_run_ids and gb in group_run_ids:
            multiseed_comparisons.append(
                compute_multiseed_comparison(
                    cname,
                    ga,
                    gb,
                    group_run_ids[ga],
                    group_run_ids[gb],
                    results,
                    paired_training_seeds=paired_train,
                    n_resamples=n_bootstrap,
                    seed=7000 + c_idx,
                )
            )

    if len(multiseed_groups) >= 6:
        ms_path = fig_dir / "multiseed_variance.png"
        plot_multiseed_variance(multiseed_groups, ms_path)
        figure_paths["multiseed_variance"] = str(ms_path)

    resolved_summary = (
        Path(summary_json_out) if summary_json_out is not None else res_dir / "report_summary.json"
    )
    report = BenchmarkReport(
        n_runs=len(run_summaries),
        seeds=seeds,
        runs=run_summaries,
        paired_comparisons=paired_comparisons,
        figure_paths=figure_paths,
        summary_json_path=str(resolved_summary),
        multiseed_groups=multiseed_groups,
        multiseed_comparisons=multiseed_comparisons,
    )

    payload: dict[str, Any] = {
        "n_runs": report.n_runs,
        "seeds": report.seeds,
        "figure_paths": report.figure_paths,
        "runs": {k: asdict(v) for k, v in report.runs.items()},
        "paired_comparisons": [asdict(c) for c in report.paired_comparisons],
    }
    if report.multiseed_groups:
        payload["multiseed_groups"] = {k: asdict(v) for k, v in report.multiseed_groups.items()}
    if report.multiseed_comparisons:
        payload["multiseed_comparisons"] = [asdict(c) for c in report.multiseed_comparisons]
    resolved_summary.parent.mkdir(parents=True, exist_ok=True)
    resolved_summary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if markdown_out is not None:
        md_path = Path(markdown_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown_tables(report), encoding="utf-8")

    return report
