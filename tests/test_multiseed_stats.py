"""CPU-only unit tests for Slice 8 multi-seed recipes, hierarchical stats, and variance plots."""

from __future__ import annotations

import json
from pathlib import Path

import draccus
import numpy as np
import pytest
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies import ACTConfig, DiffusionConfig
from scipy.stats import trim_mean

from pusht_bench.report import (
    MULTISEED_GROUPS,
    generate_report,
    plot_multiseed_variance,
    render_markdown_tables,
    summarize_multiseed_group,
)
from pusht_bench.schemas import (
    EpisodeResult,
    EvalResult,
    HardwareProvenance,
    PerturbationConfig,
    TrainRecipe,
)
from pusht_bench.stats import (
    hierarchical_bootstrap_summary,
    hierarchical_diff_bootstrap_ci,
    interquartile_mean,
    wilson_ci,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def test_multiseed_recipes_match_seed1000_hyperparameters_and_parse_draccus() -> None:
    """Verify all 4 Slice 8 multi-seed configs match seed=1000 bit-for-bit except seed/name/dir."""
    families = [
        (
            "act_c20_a8_noaug.yaml",
            ("act_c20_a8_noaug_seed1001.yaml", "act_c20_a8_noaug_seed1002.yaml"),
            ACTConfig,
        ),
        (
            "diffusion_pusht.yaml",
            ("diffusion_pusht_seed1001.yaml", "diffusion_pusht_seed1002.yaml"),
            DiffusionConfig,
        ),
    ]

    for base_name, rep_names, expected_cfg_cls in families:
        base_recipe = TrainRecipe.from_yaml(CONFIG_DIR / base_name)
        base_dump = {
            k: v
            for k, v in base_recipe.model_dump().items()
            if k not in ("run_name", "output_dir", "seed")
        }
        seen_seeds = {base_recipe.seed}
        seen_dirs = {base_recipe.output_dir}

        for rep_name in rep_names:
            recipe = TrainRecipe.from_yaml(CONFIG_DIR / rep_name)
            rep_dump = {
                k: v
                for k, v in recipe.model_dump().items()
                if k not in ("run_name", "output_dir", "seed")
            }
            assert rep_dump == base_dump, f"Hyperparameter drift in {rep_name}"
            assert recipe.seed not in seen_seeds
            assert recipe.output_dir not in seen_dirs
            seen_seeds.add(recipe.seed)
            seen_dirs.add(recipe.output_dir)

            argv = recipe.to_lerobot_cli_args()
            assert "--trackio.enable=false" in argv
            assert "--policy.push_to_hub=false" in argv

            parsed = draccus.parse(TrainPipelineConfig, args=argv[1:])
            assert parsed.seed == recipe.seed
            assert parsed.trackio.enable is False
            assert isinstance(parsed.policy, expected_cfg_cls)
            assert parsed.policy.push_to_hub is False

        assert seen_seeds == {1000, 1001, 1002}


def test_interquartile_mean_matches_scipy_and_resists_outliers() -> None:
    rng = np.random.default_rng(42)
    scores = rng.uniform(0.5, 1.0, size=(3, 50))
    assert interquartile_mean(scores) == pytest.approx(
        float(trim_mean(scores.ravel(), proportiontocut=0.25)),
        abs=1e-12,
    )

    # Outlier in bottom 25% should not shift IQM whereas it shifts the raw mean
    clean = np.array([0.80] * 12)
    corrupted = clean.copy()
    corrupted[0] = 0.0
    assert interquartile_mean(corrupted) == pytest.approx(0.80, abs=1e-12)
    assert float(corrupted.mean()) < 0.75

    with pytest.raises(ValueError, match="empty"):
        interquartile_mean([])


def test_hierarchical_bootstrap_summary_properties_and_anti_pseudoreplication() -> None:
    # 1. Zero-variance constant matrix produces exact degenerate CI
    const_mat = np.full((3, 50), 0.75, dtype=np.float64)
    const_res = hierarchical_bootstrap_summary(const_mat, n_resamples=2_000, seed=7)
    assert const_res.n_seeds == 3
    assert const_res.n_eval_per_seed == 50
    assert const_res.n_total_rollouts == 150
    assert const_res.seed_mean == pytest.approx(0.75)
    assert const_res.seed_sd == pytest.approx(0.0)
    assert const_res.ci_low == pytest.approx(0.75)
    assert const_res.ci_high == pytest.approx(0.75)
    assert const_res.iqm == pytest.approx(0.75)
    assert const_res.iqm_ci_low == pytest.approx(0.75)
    assert const_res.iqm_ci_high == pytest.approx(0.75)

    # 2. Pure between-seed variance: flat pooled bootstrap dramatically underestimates CI width
    # because it treats 150 rollouts as i.i.d.; two-level hierarchical bootstrap preserves K=3
    # training-seed uncertainty.
    seed_clustered = np.vstack(
        [
            np.full(50, 0.20),
            np.full(50, 0.50),
            np.full(50, 0.80),
        ]
    )
    hier = hierarchical_bootstrap_summary(seed_clustered, n_resamples=10_000, seed=11)
    assert hier.per_seed_means == pytest.approx((0.20, 0.50, 0.80))
    assert hier.seed_mean == pytest.approx(0.50)
    assert hier.seed_sd == pytest.approx(0.30)

    # Flat bootstrap over the 150 pooled values ignores training-seed clustering
    rng = np.random.default_rng(11)
    pooled = seed_clustered.ravel()
    flat_means = pooled[rng.integers(0, 150, size=(10_000, 150))].mean(axis=1)
    flat_lo, flat_hi = np.quantile(flat_means, [0.025, 0.975])
    hier_width = hier.ci_high - hier.ci_low
    flat_width = float(flat_hi - flat_lo)
    assert hier_width > 3.5 * flat_width

    # 3. Deterministic under same seed
    hier_repeat = hierarchical_bootstrap_summary(seed_clustered, n_resamples=10_000, seed=11)
    assert hier == hier_repeat

    # 4. Validation guards
    with pytest.raises(ValueError, match="2D"):
        hierarchical_bootstrap_summary(np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="confidence"):
        hierarchical_bootstrap_summary(const_mat, confidence=1.2)


def test_hierarchical_diff_bootstrap_cancels_shared_eval_difficulty() -> None:
    rng = np.random.default_rng(123)
    # Large shared eval-seed difficulty effect beta_j in [0.1, 0.9]
    eval_difficulty = rng.uniform(0.1, 0.8, size=(1, 50))
    # Policy A beats Policy B by +0.15 across all seeds with tiny training-seed noise
    mat_b = np.clip(eval_difficulty + np.array([[-0.01], [0.0], [0.01]]), 0.0, 1.0)
    mat_a = np.clip(mat_b + 0.15, 0.0, 1.0)

    diff_unpaired = hierarchical_diff_bootstrap_ci(
        mat_a, mat_b, paired_training_seeds=False, n_resamples=5_000, seed=0
    )
    assert diff_unpaired.mean_diff == pytest.approx(0.15, abs=1e-6)
    assert diff_unpaired.ci_low > 0.13
    assert diff_unpaired.ci_high < 0.17
    assert diff_unpaired.prob_a_gt_b == pytest.approx(1.0)

    diff_paired = hierarchical_diff_bootstrap_ci(
        mat_a, mat_b, paired_training_seeds=True, n_resamples=5_000, seed=0
    )
    assert diff_paired.mean_diff == pytest.approx(0.15, abs=1e-6)
    # Pairing identical training seeds eliminates the +-0.01 between-seed variance too
    assert (diff_paired.ci_high - diff_paired.ci_low) < (
        diff_unpaired.ci_high - diff_unpaired.ci_low
    )

    with pytest.raises(ValueError, match="matched eval-seed count"):
        hierarchical_diff_bootstrap_ci(mat_a, mat_b[:, :40])
    with pytest.raises(ValueError, match="paired_training_seeds=True"):
        hierarchical_diff_bootstrap_ci(mat_a, mat_b[:2, :], paired_training_seeds=True)


def _make_synthetic_eval_result(
    run_id: str,
    policy_type: str,
    rewards: list[float],
) -> EvalResult:
    episodes = [
        EpisodeResult(
            seed=i,
            max_reward=r,
            sum_reward=r * 100.0,
            max_coverage=r * 0.95,
            success=(r >= 1.0),
            steps=200,
        )
        for i, r in enumerate(rewards)
    ]
    n_succ = sum(1 for ep in episodes if ep.success)
    n_eps = len(episodes)
    nm = sum(1 for ep in episodes if (not ep.success) and ep.max_reward >= 0.85) / n_eps
    return EvalResult(
        run_id=run_id,
        policy_name=run_id,
        policy_type=policy_type,
        checkpoint_path=f"outputs/{run_id}",
        n_episodes=n_eps,
        seeds=list(range(n_eps)),
        success_rate=n_succ / n_eps,
        success_ci95=wilson_ci(n_succ, n_eps),
        avg_max_reward=float(np.mean(rewards)),
        avg_max_coverage=float(np.mean([r * 0.95 for r in rewards])),
        near_miss_rate=nm,
        forward_latency_p50_ms=45.0 if policy_type == "diffusion" else 2.6,
        forward_latency_p95_ms=47.0 if policy_type == "diffusion" else 2.8,
        amortized_step_latency_ms=6.0 if policy_type == "diffusion" else 0.7,
        eval_wall_s=10.0,
        perturbation=PerturbationConfig(),
        provenance=HardwareProvenance(
            device="cpu",
            gpu_name=None,
            torch_version="2.15.0+cpu",
            lerobot_version="0.7.1",
            gym_pusht_version="0.1.8",
            git_commit="test",
            timestamp_utc="2026-12-28T00:00:00Z",
        ),
        episodes=episodes,
    )


def test_multiseed_report_pipeline_and_variance_figure(tmp_path: Path) -> None:
    """Verify multi-seed aggregation, plot_multiseed_variance, and generate_report integration."""
    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "assets"
    res_dir.mkdir()

    # Copy all committed core/stress JSONs into tmp_path/results and add synthetic seed 1001/1002
    committed_dir = REPO_ROOT / "results"
    for p in committed_dir.glob("*.json"):
        if p.name == "report_summary.json":
            continue
        (res_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    rng = np.random.default_rng(2026)
    synthetic_specs = [
        ("multiseed_act_s1001_clean", "act", 0.42),
        ("multiseed_act_s1002_clean", "act", 0.46),
        ("multiseed_act_s1001_delay3_both", "act", 0.10),
        ("multiseed_act_s1002_delay3_both", "act", 0.12),
        ("multiseed_act_s1001_noise15", "act", 0.08),
        ("multiseed_act_s1002_noise15", "act", 0.06),
        ("multiseed_diffusion_s1001_ddpm100_clean", "diffusion", 0.62),
        ("multiseed_diffusion_s1002_ddpm100_clean", "diffusion", 0.66),
        ("multiseed_diffusion_s1001_ddim20_clean", "diffusion", 0.64),
        ("multiseed_diffusion_s1002_ddim20_clean", "diffusion", 0.68),
        ("multiseed_diffusion_s1001_ddim10_clean", "diffusion", 0.58),
        ("multiseed_diffusion_s1002_ddim10_clean", "diffusion", 0.62),
        ("multiseed_diffusion_s1001_delay3_both", "diffusion", 0.34),
        ("multiseed_diffusion_s1002_delay3_both", "diffusion", 0.30),
        ("multiseed_diffusion_s1001_noise15", "diffusion", 0.50),
        ("multiseed_diffusion_s1002_noise15", "diffusion", 0.54),
    ]
    for run_id, ptype, succ_prob in synthetic_specs:
        n_succ = int(round(succ_prob * 50))
        rewards: list[float] = [1.0] * n_succ + [
            float(v) for v in rng.uniform(0.55, 0.96, size=50 - n_succ)
        ]
        rng.shuffle(rewards)
        ev = _make_synthetic_eval_result(run_id, ptype, rewards)
        (res_dir / f"{run_id}.json").write_text(ev.model_dump_json(indent=2), encoding="utf-8")

    summary_json = tmp_path / "report_summary.json"
    report = generate_report(
        results_dir=res_dir,
        assets_dir=fig_dir,
        summary_json_out=summary_json,
        n_bootstrap=1_000,
    )

    assert len(report.multiseed_groups) == len(MULTISEED_GROUPS)
    assert len(report.multiseed_comparisons) == 10
    assert "multiseed_variance" in report.figure_paths
    ms_fig = fig_dir / "multiseed_variance.png"
    assert ms_fig.is_file()
    assert ms_fig.stat().st_size > 20_000

    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert "multiseed_groups" in payload
    assert "multiseed_comparisons" in payload
    assert payload["multiseed_groups"]["diffusion_ddim20_clean"]["n_total_rollouts"] == 150

    md = render_markdown_tables(report)
    assert "Multi-Seed Training Replication" in md
    assert "Multi-Seed Cross-Seed Replication Audit" in md
    assert "rliable IQM" in md

    # Direct plot smoke test
    direct_out = tmp_path / "direct_ms.png"
    plot_multiseed_variance(report.multiseed_groups, direct_out)
    assert direct_out.is_file()
    # Direct summarize check
    loaded = {
        p.stem: EvalResult.model_validate_json(p.read_text(encoding="utf-8"))
        for p in res_dir.glob("*.json")
    }
    gid, label, family, cond, pairs = MULTISEED_GROUPS[0]
    grp = summarize_multiseed_group(gid, label, family, cond, pairs, loaded, n_resamples=500)
    assert grp.n_seeds == 3
    assert grp.n_eval_per_seed == 50
