"""Statistical helpers for matched-seed imitation learning benchmarks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from scipy.stats import binomtest, trim_mean

PUSHT_SUCCESS_THRESHOLD: float = 0.95
NEAR_MISS_REWARD_THRESHOLD: float = 0.85


@dataclass(frozen=True)
class McNemarResult:
    """Exact two-sided McNemar test outcome for paired binary trials."""

    both_success: int
    a_only: int
    b_only: int
    both_fail: int
    p_value: float


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired bootstrap confidence interval for mean difference (A - B)."""

    mean_diff: float
    ci_low: float
    ci_high: float
    n_resamples: int
    confidence: float


@dataclass(frozen=True)
class SeedAggregateResult:
    """Multi-seed aggregate metrics with two-level hierarchical bootstrap CIs.

    For K independent training seeds evaluated on the same N matched environment seeds
    (a K x N crossed design), the two-level bootstrap resamples K training seeds with
    replacement (Level 1) and N matched evaluation seeds with replacement (Level 2).
    """

    n_seeds: int
    n_eval_per_seed: int
    n_total_rollouts: int
    per_seed_means: tuple[float, ...]
    seed_mean: float
    seed_sd: float
    pooled_mean: float
    iqm: float
    ci_low: float
    ci_high: float
    iqm_ci_low: float
    iqm_ci_high: float
    n_resamples: int
    confidence: float


@dataclass(frozen=True)
class HierarchicalDiffResult:
    """Two-level hierarchical bootstrap CI for multi-seed difference (A - B)."""

    mean_diff: float
    ci_low: float
    ci_high: float
    iqm_diff: float
    iqm_ci_low: float
    iqm_ci_high: float
    prob_a_gt_b: float
    paired_training_seeds: bool
    n_resamples: int
    confidence: float


def wilson_ci(n_success: int, n_trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Compute the Wilson score interval for a binomial proportion in [0, 1]."""
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_trials <= 0 or n_success < 0 or n_success > n_trials:
        raise ValueError(f"invalid counts: {n_success}/{n_trials}")

    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = n_success / n_trials
    z2 = z * z
    denom = 1.0 + z2 / n_trials
    centre = (p + z2 / (2.0 * n_trials)) / denom
    half_width = z * math.sqrt(p * (1.0 - p) / n_trials + z2 / (4.0 * n_trials * n_trials)) / denom
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def mcnemar_exact(successes_a: Sequence[bool], successes_b: Sequence[bool]) -> McNemarResult:
    """Compute exact two-sided McNemar test over matched-seed binary outcomes."""
    if len(successes_a) != len(successes_b):
        raise ValueError(f"length mismatch: {len(successes_a)} vs {len(successes_b)}")
    if len(successes_a) == 0:
        raise ValueError("cannot compute McNemar test on empty sequences")

    both_success = 0
    a_only = 0
    b_only = 0
    both_fail = 0
    for sa, sb in zip(successes_a, successes_b, strict=True):
        ba, bb = bool(sa), bool(sb)
        if ba and bb:
            both_success += 1
        elif ba and not bb:
            a_only += 1
        elif not ba and bb:
            b_only += 1
        else:
            both_fail += 1

    n_discordant = a_only + b_only
    if n_discordant == 0:
        p_value = 1.0
    else:
        res = binomtest(k=min(a_only, b_only), n=n_discordant, p=0.5, alternative="two-sided")
        p_value = float(res.pvalue)

    return McNemarResult(
        both_success=both_success,
        a_only=a_only,
        b_only=b_only,
        both_fail=both_fail,
        p_value=p_value,
    )


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedBootstrapResult:
    """Compute a deterministic paired percentile bootstrap CI for mean(A - B)."""
    if len(values_a) != len(values_b):
        raise ValueError(f"length mismatch: {len(values_a)} vs {len(values_b)}")
    if len(values_a) == 0:
        raise ValueError("cannot compute paired bootstrap on empty sequences")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    diffs = arr_a - arr_b
    mean_diff = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    n = diffs.shape[0]
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[indices].mean(axis=1)

    alpha = 1.0 - confidence
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return PairedBootstrapResult(
        mean_diff=mean_diff,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n_resamples=n_resamples,
        confidence=confidence,
    )


def compute_near_miss_rate(
    successes: Sequence[bool],
    max_rewards: Sequence[float],
    threshold: float = NEAR_MISS_REWARD_THRESHOLD,
) -> float:
    """Fraction of episodes that failed while achieving max_reward >= threshold."""
    if len(successes) != len(max_rewards):
        raise ValueError(f"length mismatch: {len(successes)} vs {len(max_rewards)}")
    if len(successes) == 0:
        raise ValueError("cannot compute near-miss rate on empty sequences")

    near_misses = sum(
        1
        for s, r in zip(successes, max_rewards, strict=True)
        if (not bool(s)) and (float(r) >= threshold)
    )
    return near_misses / len(successes)


def interquartile_mean(values: Sequence[float] | np.ndarray) -> float:
    """Compute the Interquartile Mean (IQM: middle 50% trimmed mean, rliable definition)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("cannot compute interquartile_mean on empty input")
    return float(trim_mean(arr, proportiontocut=0.25))


def _rowwise_iqm(rows: np.ndarray) -> np.ndarray:
    """Compute exact 25% trimmed mean (IQM) independently along axis=1 for a 2D array."""
    n_obs = rows.shape[1]
    lowercut = int(0.25 * n_obs)
    uppercut = n_obs - lowercut
    sorted_rows = np.sort(rows, axis=1)
    return np.asarray(sorted_rows[:, lowercut:uppercut].mean(axis=1), dtype=np.float64)


def _as_2d_score_matrix(score_matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(score_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"score_matrix must be 2D (K training seeds x N eval seeds), got {arr.ndim}D"
        )
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"score_matrix dimensions must be >= 1, got shape {arr.shape}")
    return arr


def hierarchical_bootstrap_summary(
    score_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> SeedAggregateResult:
    """Compute multi-seed summary stats with two-level hierarchical bootstrap CIs.

    Treats training seeds (rows, K) and matched evaluation seeds (cols, N) as a crossed
    two-level hierarchy: Level 1 resamples K training seeds with replacement, and Level 2
    resamples N matched evaluation initial conditions with replacement.
    """
    arr = _as_2d_score_matrix(score_matrix)
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    k_seeds, n_eval = arr.shape
    per_seed = arr.mean(axis=1)
    seed_mean = float(per_seed.mean())
    seed_sd = float(np.std(per_seed, ddof=1)) if k_seeds > 1 else 0.0
    pooled_mean = float(arr.mean())
    iqm = interquartile_mean(arr)

    rng = np.random.default_rng(seed)
    seed_idx = rng.integers(0, k_seeds, size=(n_resamples, k_seeds))
    eval_idx = rng.integers(0, n_eval, size=(n_resamples, n_eval))
    # Shape: (n_resamples, k_seeds, n_eval)
    samples = arr[seed_idx[:, :, None], eval_idx[:, None, :]]
    flat_samples = samples.reshape(n_resamples, k_seeds * n_eval)

    boot_means = flat_samples.mean(axis=1)
    boot_iqms = _rowwise_iqm(flat_samples)

    alpha = 1.0 - confidence
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    iqm_ci_low, iqm_ci_high = np.quantile(boot_iqms, [alpha / 2.0, 1.0 - alpha / 2.0])

    return SeedAggregateResult(
        n_seeds=k_seeds,
        n_eval_per_seed=n_eval,
        n_total_rollouts=k_seeds * n_eval,
        per_seed_means=tuple(float(v) for v in per_seed),
        seed_mean=seed_mean,
        seed_sd=seed_sd,
        pooled_mean=pooled_mean,
        iqm=iqm,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        iqm_ci_low=float(iqm_ci_low),
        iqm_ci_high=float(iqm_ci_high),
        n_resamples=n_resamples,
        confidence=confidence,
    )


def hierarchical_diff_bootstrap_ci(
    matrix_a: Sequence[Sequence[float]] | np.ndarray,
    matrix_b: Sequence[Sequence[float]] | np.ndarray,
    *,
    paired_training_seeds: bool = False,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> HierarchicalDiffResult:
    """Compute a two-level hierarchical bootstrap CI for multi-seed difference (A - B).

    Evaluation seeds (columns) are always resampled jointly because both methods share the
    exact same N environment initial conditions. Training seeds (rows) are resampled jointly
    only when `paired_training_seeds=True` (e.g., evaluating the same trained checkpoints under
    two inference/perturbation regimes), and independently when comparing different architectures.
    """
    arr_a = _as_2d_score_matrix(matrix_a)
    arr_b = _as_2d_score_matrix(matrix_b)
    if arr_a.shape[1] != arr_b.shape[1]:
        raise ValueError(f"matched eval-seed count mismatch: {arr_a.shape[1]} vs {arr_b.shape[1]}")
    if paired_training_seeds and arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError(
            "paired_training_seeds=True requires equal K rows, "
            f"got {arr_a.shape[0]} vs {arr_b.shape[0]}"
        )
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    k_a, n_eval = arr_a.shape
    k_b = arr_b.shape[0]
    mean_diff = float(arr_a.mean() - arr_b.mean())
    iqm_diff = interquartile_mean(arr_a) - interquartile_mean(arr_b)

    rng = np.random.default_rng(seed)
    eval_idx = rng.integers(0, n_eval, size=(n_resamples, n_eval))
    if paired_training_seeds:
        seed_idx_a = rng.integers(0, k_a, size=(n_resamples, k_a))
        seed_idx_b = seed_idx_a
    else:
        seed_idx_a = rng.integers(0, k_a, size=(n_resamples, k_a))
        seed_idx_b = rng.integers(0, k_b, size=(n_resamples, k_b))

    flat_a = arr_a[seed_idx_a[:, :, None], eval_idx[:, None, :]].reshape(n_resamples, k_a * n_eval)
    flat_b = arr_b[seed_idx_b[:, :, None], eval_idx[:, None, :]].reshape(n_resamples, k_b * n_eval)

    boot_mean_diffs = flat_a.mean(axis=1) - flat_b.mean(axis=1)
    boot_iqm_diffs = _rowwise_iqm(flat_a) - _rowwise_iqm(flat_b)
    prob_a_gt_b = float(np.mean(boot_mean_diffs > 0.0))

    alpha = 1.0 - confidence
    ci_low, ci_high = np.quantile(boot_mean_diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    iqm_ci_low, iqm_ci_high = np.quantile(boot_iqm_diffs, [alpha / 2.0, 1.0 - alpha / 2.0])

    return HierarchicalDiffResult(
        mean_diff=mean_diff,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        iqm_diff=iqm_diff,
        iqm_ci_low=float(iqm_ci_low),
        iqm_ci_high=float(iqm_ci_high),
        prob_a_gt_b=prob_a_gt_b,
        paired_training_seeds=paired_training_seeds,
        n_resamples=n_resamples,
        confidence=confidence,
    )
