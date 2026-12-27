"""Statistical helpers for matched-seed imitation learning benchmarks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from scipy.stats import binomtest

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
