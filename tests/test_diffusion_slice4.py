"""Unit and integration tests for Slice 4 Diffusion Policy recipe and DDPM/DDIM overrides."""

from __future__ import annotations

from pathlib import Path

import draccus
import pytest
import torch
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.optim.ema import WarmupEMAConfig
from lerobot.policies import DiffusionConfig, make_pre_post_processors
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

from pusht_bench.eval_harness import evaluate_policy, load_policy_bundle
from pusht_bench.schemas import TrainRecipe

DIFFUSION_RECIPE = Path("configs/diffusion_pusht.yaml")
SMOKE_CHECKPOINT = Path("outputs/smoke_diffusion/checkpoints/last/pretrained_model_ema")


def _make_tiny_diffusion_checkpoint(ckpt_dir: Path) -> None:
    """Create a tiny CPU DiffusionPolicy v0.7 checkpoint for fast override testing."""
    cfg = DiffusionConfig(
        horizon=16,
        n_action_steps=8,
        n_obs_steps=2,
        drop_n_last_frames=7,
        crop_shape=(84, 84),
        vision_backbone="resnet18",
        pretrained_backbone_weights=None,
        use_group_norm=True,
        spatial_softmax_num_keypoints=8,
        use_separate_rgb_encoder_per_camera=False,
        down_dims=(32, 64, 128),
        kernel_size=5,
        n_groups=4,
        diffusion_step_embed_dim=32,
        noise_scheduler_type="DDPM",
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        beta_start=0.0001,
        beta_end=0.02,
        prediction_type="epsilon",
        clip_sample=True,
        clip_sample_range=1.0,
        device="cpu",
        input_features={
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
    )
    policy = DiffusionPolicy(cfg)
    policy.save_pretrained(ckpt_dir)

    stats = {
        "observation.image": {
            "mean": torch.zeros(3, 1, 1),
            "std": torch.ones(3, 1, 1),
        },
        "observation.state": {
            "min": torch.zeros(2),
            "max": torch.full((2,), 512.0),
        },
        "action": {
            "min": torch.zeros(2),
            "max": torch.full((2,), 512.0),
        },
    }
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=cfg, dataset_stats=stats)
    preprocessor.save_pretrained(ckpt_dir)
    postprocessor.save_pretrained(ckpt_dir)


def test_diffusion_recipe_pins_canonical_pusht_and_parses_draccus() -> None:
    """Verify configs/diffusion_pusht.yaml pins canonical PushT Diffusion + EMA + cosine."""
    recipe = TrainRecipe.from_yaml(DIFFUSION_RECIPE)
    argv = recipe.to_lerobot_cli_args()

    assert "--trackio.enable=false" in argv
    assert "--policy.push_to_hub=false" in argv
    assert "--ema.type=warmup" in argv
    assert "--policy.pretrained_backbone_weights=null" in argv

    parsed = draccus.parse(TrainPipelineConfig, args=argv[1:])
    assert parsed.batch_size == 64
    assert parsed.steps == 100_000
    assert parsed.save_freq == 25_000
    assert parsed.env_eval_freq == 25_000
    assert parsed.trackio.enable is False
    assert isinstance(parsed.ema, WarmupEMAConfig)
    assert isinstance(parsed.policy, DiffusionConfig)
    assert parsed.policy.push_to_hub is False
    assert parsed.policy.horizon == 16
    assert parsed.policy.n_action_steps == 8
    assert parsed.policy.n_obs_steps == 2
    assert parsed.policy.drop_n_last_frames == 7
    assert parsed.policy.crop_shape == (84, 84)
    assert parsed.policy.down_dims == (256, 512, 1024)
    assert parsed.policy.pretrained_backbone_weights is None
    assert parsed.policy.use_group_norm is True
    assert parsed.policy.noise_scheduler_type == "DDPM"
    assert parsed.policy.num_train_timesteps == 100
    assert parsed.policy.scheduler_name == "cosine"
    assert parsed.policy.scheduler_warmup_steps == 500


def test_diffusion_ddim_override_unit_and_2ep_integration(tmp_path: Path) -> None:
    """Verify pre-init DDIM override constructs true DDIMScheduler and runs 2-episode eval."""
    ckpt_dir = tmp_path / "tiny_diffusion_ckpt"
    _make_tiny_diffusion_checkpoint(ckpt_dir)

    # 1. Pre-init DDIM-10 override constructs DDIMScheduler and preserves training schedule params
    bundle = load_policy_bundle(
        ckpt_dir,
        device="cpu",
        noise_scheduler="ddim",
        num_inference_steps=10,
    )
    assert isinstance(bundle.policy, DiffusionPolicy)
    sched = bundle.policy.diffusion.noise_scheduler
    assert type(sched).__name__ == "DDIMScheduler"
    assert bundle.policy.diffusion.num_inference_steps == 10
    assert bundle.scheduler_type == "DDIM"
    assert bundle.num_inference_steps == 10
    assert sched.config["num_train_timesteps"] == 100
    assert sched.config["beta_start"] == pytest.approx(0.0001)
    assert sched.config["beta_end"] == pytest.approx(0.02)
    assert sched.config["beta_schedule"] == "squaredcos_cap_v2"
    assert sched.config["clip_sample"] is True
    assert sched.config["clip_sample_range"] == pytest.approx(1.0)
    assert sched.config["prediction_type"] == "epsilon"

    # Run one inference call and verify scheduler.timesteps length matches requested steps
    bundle.policy.reset()
    with torch.inference_mode():
        _ = bundle.policy.select_action(
            {
                "observation.image": torch.zeros(1, 3, 96, 96),
                "observation.state": torch.zeros(1, 2),
            }
        )
    assert len(bundle.policy.diffusion.noise_scheduler.timesteps) == 10

    # 2. 2-episode closed-loop integration check (also verifies post-inference timestep assertion)
    res = evaluate_policy(
        checkpoint_path=ckpt_dir,
        run_id="tiny_ddim10_test",
        seeds=[0, 1],
        device="cpu",
        rng_mode="per-episode",
        noise_scheduler="ddim",
        num_inference_steps=10,
        max_episode_steps=16,
        save_gifs=False,
    )
    assert res.scheduler_type == "DDIM"
    assert res.num_inference_steps == 10
    assert res.n_episodes == 2
    assert res.seeds == [0, 1]
    assert res.forward_latency_p95_ms > 0.0
    assert res.amortized_step_latency_ms > 0.0

    # 3. Reject invalid scheduler or out-of-range inference steps
    with pytest.raises(ValueError, match="Unsupported noise scheduler"):
        load_policy_bundle(ckpt_dir, device="cpu", noise_scheduler="euler")
    with pytest.raises(ValueError, match="num_inference_steps"):
        load_policy_bundle(ckpt_dir, device="cpu", noise_scheduler="ddim", num_inference_steps=101)
    with pytest.raises(ValueError, match="num_inference_steps"):
        load_policy_bundle(ckpt_dir, device="cpu", noise_scheduler="ddim", num_inference_steps=0)


@pytest.mark.gpu
def test_diffusion_ddim_override_deterministic_gpu() -> None:
    """Verify 2-episode DDIM-10 rollout on GPU is deterministic under per-episode RNG seeding."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for GPU DDIM test")
    if not SMOKE_CHECKPOINT.is_dir():
        pytest.skip(f"Slice 1 smoke checkpoint not found at {SMOKE_CHECKPOINT}")

    res_a = evaluate_policy(
        checkpoint_path=SMOKE_CHECKPOINT,
        run_id="smoke_ddim10_a",
        seeds=[0, 1],
        device="cuda",
        rng_mode="per-episode",
        noise_scheduler="ddim",
        num_inference_steps=10,
        max_episode_steps=24,
        save_gifs=False,
    )
    res_b = evaluate_policy(
        checkpoint_path=SMOKE_CHECKPOINT,
        run_id="smoke_ddim10_b",
        seeds=[0, 1],
        device="cuda",
        rng_mode="per-episode",
        noise_scheduler="ddim",
        num_inference_steps=10,
        max_episode_steps=24,
        save_gifs=False,
    )
    assert res_a.scheduler_type == "DDIM"
    assert res_a.num_inference_steps == 10
    for ep_a, ep_b in zip(res_a.episodes, res_b.episodes, strict=True):
        assert ep_a.seed == ep_b.seed
        assert ep_a.max_reward == pytest.approx(ep_b.max_reward, abs=1e-6)
        assert ep_a.sum_reward == pytest.approx(ep_b.sum_reward, abs=1e-5)
