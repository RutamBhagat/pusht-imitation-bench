"""Boundary tests for Slice 2 evaluation harness, schemas, stats, and lerobot-eval parity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
import pytest
import torch

from pusht_bench.schemas import (
    CheckpointValidationError,
    EpisodeResult,
    EvalResult,
    HardwareProvenance,
    ImageTransformsRecipe,
    SeedMismatchError,
    TrainRecipe,
    validate_checkpoint_dir,
    validate_matched_seeds,
)
from pusht_bench.stats import (
    compute_near_miss_rate,
    mcnemar_exact,
    paired_bootstrap_ci,
    wilson_ci,
)

SMOKE_CHECKPOINT = Path("outputs/smoke_diffusion/checkpoints/last/pretrained_model_ema")


def _make_dummy_eval_result(run_id: str, seeds: list[int]) -> EvalResult:
    episodes = [
        EpisodeResult(
            seed=s,
            max_reward=1.0 if s % 2 == 0 else 0.9,
            sum_reward=10.0,
            max_coverage=0.95 if s % 2 == 0 else 0.9 * 0.95,
            success=(s % 2 == 0),
            steps=50,
        )
        for s in seeds
    ]
    n_success = sum(ep.success for ep in episodes)
    ci = wilson_ci(n_success, len(episodes))
    return EvalResult(
        run_id=run_id,
        policy_name="dummy",
        policy_type="diffusion",
        checkpoint_path="outputs/dummy",
        n_episodes=len(episodes),
        seeds=seeds,
        success_rate=n_success / len(episodes),
        success_ci95=ci,
        avg_max_reward=float(np.mean([ep.max_reward for ep in episodes])),
        avg_max_coverage=float(np.mean([ep.max_coverage for ep in episodes])),
        near_miss_rate=compute_near_miss_rate(
            [ep.success for ep in episodes], [ep.max_reward for ep in episodes]
        ),
        forward_latency_p50_ms=5.0,
        forward_latency_p95_ms=7.0,
        amortized_step_latency_ms=1.0,
        eval_wall_s=1.0,
        provenance=HardwareProvenance(
            device="cpu",
            gpu_name=None,
            torch_version=torch.__version__,
            lerobot_version="0.7.1",
            gym_pusht_version="0.1.8",
            git_commit="0000000",
            timestamp_utc="2026-12-27T00:00:00Z",
        ),
        episodes=episodes,
    )


def test_pusht_50_seed_deterministic_reset_and_reward_threshold() -> None:
    """Verify 50-seed reset determinism and gym-pusht success threshold semantics."""
    env_a = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=300,
    )
    env_b = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=300,
    )
    try:
        for seed in range(50):
            obs_a, info_a = env_a.reset(seed=seed)
            obs_b, info_b = env_b.reset(seed=seed)
            assert np.array_equal(obs_a["pixels"], obs_b["pixels"]), (
                f"pixel mismatch on seed {seed}"
            )
            assert np.array_equal(obs_a["agent_pos"], obs_b["agent_pos"]), (
                f"agent_pos mismatch on seed {seed}"
            )
            assert info_a["is_success"] is False
            assert info_b["is_success"] is False

        # Explicitly align block onto goal_pose (angle first, then position, matching
        # gym_pusht's CoM note) to verify max_reward == 1.0 coincides with is_success == True.
        env_a.reset(seed=0)
        unwrapped: Any = env_a.unwrapped
        unwrapped.agent.position = [100.0, 100.0]
        unwrapped.block.angle = float(unwrapped.goal_pose[2])
        unwrapped.block.position = unwrapped.goal_pose[:2].tolist()
        _, reward, terminated, _, info = env_a.step(np.array([100.0, 100.0], dtype=np.float32))
        assert info["coverage"] > 0.95
        assert float(reward) == pytest.approx(1.0, abs=1e-6)
        assert info["is_success"] is True
        assert terminated is True

        # Slightly offset block so coverage is ~0.88–0.94 -> reward in [0.90, 1.0) yet
        # is_success is False (proving max_reward == 1.0 is success, NOT 0.95).
        env_a.reset(seed=0)
        unwrapped.agent.position = [100.0, 100.0]
        unwrapped.block.angle = float(unwrapped.goal_pose[2])
        goal_xy = unwrapped.goal_pose[:2].tolist()
        unwrapped.block.position = [goal_xy[0] + 5.0, goal_xy[1]]
        _, nm_reward, nm_term, _, nm_info = env_a.step(np.array([100.0, 100.0], dtype=np.float32))
        assert 0.85 <= nm_info["coverage"] <= 0.95
        assert nm_info["is_success"] is False
        assert nm_term is False
        assert float(nm_reward) == pytest.approx(nm_info["coverage"] / 0.95, abs=1e-6)
        assert float(nm_reward) < 1.0
    finally:
        env_a.close()
        env_b.close()


def test_statistical_helpers_known_inputs() -> None:
    """Verify exact Wilson 95% CI, McNemar exact test, paired bootstrap, and near-miss rate."""
    # Wilson 95% CI for 9/10 matches LeRobot's eval_stats reference (0.596, 0.982)
    low, high = wilson_ci(9, 10, confidence=0.95)
    assert low == pytest.approx(0.59585, abs=1e-4)
    assert high == pytest.approx(0.98212, abs=1e-4)

    # Edge cases: 0/50 and 50/50 stay strictly within [0, 1]
    low0, high0 = wilson_ci(0, 50)
    assert low0 == 0.0 and 0.05 < high0 < 0.10
    low1, high1 = wilson_ci(50, 50)
    assert 0.90 < low1 < 0.95 and high1 == 1.0

    # McNemar exact test: 10 discordant pairs (9 vs 1) -> two-sided binomial p = 2 * (1 + 10) / 1024
    a = [True] * 20 + [True] * 9 + [False] * 1 + [False] * 20
    b = [True] * 20 + [False] * 9 + [True] * 1 + [False] * 20
    mc = mcnemar_exact(a, b)
    assert mc.both_success == 20
    assert mc.a_only == 9
    assert mc.b_only == 1
    assert mc.both_fail == 20
    assert mc.p_value == pytest.approx(22 / 1024, abs=1e-9)

    # Identical outcomes -> p_value == 1.0
    mc_same = mcnemar_exact([True, False, True], [True, False, True])
    assert mc_same.p_value == 1.0

    # Paired bootstrap on constant +0.25 delta gives exact 0.25 mean and degenerate [0.25, 0.25] CI
    vals_b = [0.1, 0.2, 0.3, 0.4, 0.5]
    vals_a = [v + 0.25 for v in vals_b]
    boot_const = paired_bootstrap_ci(vals_a, vals_b, n_resamples=2000, seed=42)
    assert boot_const.mean_diff == pytest.approx(0.25, abs=1e-9)
    assert boot_const.ci_low == pytest.approx(0.25, abs=1e-9)
    assert boot_const.ci_high == pytest.approx(0.25, abs=1e-9)

    # Paired bootstrap on noisy positive delta excludes 0
    rng = np.random.default_rng(7)
    base = rng.uniform(0.2, 0.5, size=50)
    better = base + rng.normal(0.20, 0.05, size=50)
    boot = paired_bootstrap_ci(better.tolist(), base.tolist(), n_resamples=5000, seed=0)
    assert boot.ci_low > 0.15
    assert boot.ci_high < 0.25
    assert boot.ci_low < boot.mean_diff < boot.ci_high

    # Near-miss rate: (not success) and (max_reward >= 0.85)
    nm = compute_near_miss_rate(
        successes=[True, False, False, False],
        max_rewards=[1.0, 0.92, 0.85, 0.84],
    )
    assert nm == pytest.approx(0.5, abs=1e-9)


def test_schema_rejects_missing_preprocessor_and_mismatched_seeds(tmp_path: Path) -> None:
    """Verify fail-fast validation on missing processors, mismatched seeds, and affine tfs."""
    # Missing directory
    with pytest.raises(CheckpointValidationError):
        validate_checkpoint_dir(tmp_path / "does_not_exist")

    # Legacy checkpoint missing policy_preprocessor.json
    legacy_dir = tmp_path / "legacy_ckpt"
    legacy_dir.mkdir()
    (legacy_dir / "config.json").write_text("{}")
    with pytest.raises(CheckpointValidationError, match="policy_preprocessor.json"):
        validate_checkpoint_dir(legacy_dir)

    # Complete v0.7 checkpoint passes
    (legacy_dir / "policy_preprocessor.json").write_text("{}")
    (legacy_dir / "policy_postprocessor.json").write_text("{}")
    assert validate_checkpoint_dir(legacy_dir) == "lerobot"

    # Mismatched seeds across compared EvalResults rejected
    res_a = _make_dummy_eval_result("run_a", [0, 1, 2])
    res_b = _make_dummy_eval_result("run_b", [0, 1, 3])
    assert validate_matched_seeds([res_a, _make_dummy_eval_result("run_a2", [0, 1, 2])]) == [
        0,
        1,
        2,
    ]
    with pytest.raises(SeedMismatchError):
        validate_matched_seeds([res_a, res_b])

    # TrainRecipe forbids affine transforms and enforces trackio/push_to_hub disabled
    with pytest.raises(ValueError, match="affine"):
        ImageTransformsRecipe(enable=True, tfs={"affine": {"type": "RandomAffine"}})

    recipe = TrainRecipe(
        run_name="test_diff",
        output_dir="outputs/test_diff",
        policy_type="diffusion",
        steps=20,
        batch_size=16,
        save_freq=20,
        env_eval_freq=20,
        ema_type="warmup",
        policy_args={"horizon": 16, "n_action_steps": 8, "crop_shape": [84, 84]},
    )
    cmd = recipe.to_lerobot_cli_args()
    assert "--trackio.enable=false" in cmd
    assert "--policy.push_to_hub=false" in cmd
    assert "--ema.type=warmup" in cmd
    assert "--policy.crop_shape=[84,84]" in cmd


def test_bc_mlp_spatial_softmax_roundtrip(tmp_path: Path) -> None:
    """Verify SpatialSoftmax BC-MLP forward pass, checkpoint round-trip, and schema check."""
    from pusht_bench.baselines.bc_mlp import BCMLPConfig, BCMLPPolicy, BCMLPStats

    cfg = BCMLPConfig(pretrained_backbone=False, spatial_softmax_num_keypoints=32)
    stats = BCMLPStats(
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        state_min=[0.0, 0.0],
        state_max=[512.0, 512.0],
        action_min=[0.0, 0.0],
        action_max=[512.0, 512.0],
    )
    policy = BCMLPPolicy(cfg, stats)
    policy.eval()

    obs = {
        "observation.image": torch.rand(1, 3, 96, 96),
        "observation.state": torch.tensor([[256.0, 256.0]], dtype=torch.float32),
    }
    act1 = policy.select_action(obs)
    assert act1.shape == (1, 2)
    assert float(act1.min()) >= 0.0 and float(act1.max()) <= 512.0

    ckpt_dir = tmp_path / "bc_mlp_ckpt"
    policy.save_pretrained(ckpt_dir)
    assert validate_checkpoint_dir(ckpt_dir) == "bc_mlp"

    loaded = BCMLPPolicy.from_pretrained(ckpt_dir, device="cpu")
    act2 = loaded.select_action(obs)
    assert torch.allclose(act1, act2, atol=1e-6)


@pytest.mark.gpu
def test_eval_harness_matches_lerobot_eval_parity(tmp_path: Path) -> None:
    """Verify pusht-bench eval --rng-mode global matches upstream lerobot-eval on 2 fixed seeds."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for GPU parity test")
    if not SMOKE_CHECKPOINT.is_dir():
        pytest.skip(f"Slice 1 smoke checkpoint not found at {SMOKE_CHECKPOINT}")

    # 1. Verify exact bit-for-bit observation preprocessing parity vs LocalVectorEnv
    from lerobot.envs import (
        make_env,
        make_env_config,
        prepare_canonical_observation,
        preprocess_observation,
    )

    env_cfg = make_env_config("pusht")
    vec_envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    vec_env = vec_envs["PushT-v0"][0]
    raw_env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=300,
    )
    try:
        vec_obs, _ = vec_env.reset(seed=0)
        raw_obs, _ = raw_env.reset(seed=0)
        prep_vec = prepare_canonical_observation(vec_obs)
        prep_raw = preprocess_observation(raw_obs)
        assert set(prep_vec.keys()) == set(prep_raw.keys())
        for key in prep_vec:
            assert torch.equal(prep_vec[key], prep_raw[key]), f"obs mismatch on {key}"
    finally:
        vec_env.close()
        raw_env.close()

    # 2. Verify rollout rewards match upstream lerobot-eval across 2 fixed seeds
    upstream_dir = tmp_path / "upstream_eval"
    cmd = [
        str(Path(sys.executable).parent / "lerobot-eval"),
        f"--policy.path={SMOKE_CHECKPOINT}",
        "--env.type=pusht",
        "--eval.n_episodes=2",
        "--eval.batch_size=1",
        "--eval.use_async_envs=false",
        "--policy.device=cuda",
        "--policy.use_amp=false",
        "--seed=0",
        f"--output_dir={upstream_dir}",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert proc.returncode == 0

    upstream_info = json.loads((upstream_dir / "eval_info.json").read_text())
    upstream_episodes = upstream_info["per_task"][0]["metrics"]["per_episode"]
    assert len(upstream_episodes) == 2

    # Run pusht-bench eval in a fresh subprocess matching lerobot-eval's clean cuDNN state
    harness_json = tmp_path / "parity_smoke.json"
    harness_cmd = [
        str(Path(sys.executable).parent / "pusht-bench"),
        "eval",
        str(SMOKE_CHECKPOINT),
        "--run-id",
        "parity_smoke",
        "--n-episodes",
        "2",
        "--start-seed",
        "0",
        "--device",
        "cuda",
        "--rng-mode",
        "global",
        "--no-save-gifs",
        "--output-json",
        str(harness_json),
    ]
    harness_proc = subprocess.run(harness_cmd, check=True, capture_output=True, text=True)
    assert harness_proc.returncode == 0
    harness_result = EvalResult.model_validate_json(harness_json.read_text(encoding="utf-8"))

    assert len(harness_result.episodes) == 2
    for up_ep, hr_ep in zip(upstream_episodes, harness_result.episodes, strict=True):
        assert hr_ep.seed == up_ep["seed"]
        assert hr_ep.success == up_ep["success"]
        # Tolerance accounts for upstream lerobot-eval's unconditional cudnn.benchmark=True
        # cross-process autotune variance (~3e-5) over 300 physics steps x 100 DDPM steps.
        assert hr_ep.max_reward == pytest.approx(up_ep["max_reward"], abs=1e-3)
        assert hr_ep.sum_reward == pytest.approx(up_ep["sum_reward"], abs=5e-3)
        assert hr_ep.max_coverage == pytest.approx(hr_ep.max_reward * 0.95, abs=1e-6)
