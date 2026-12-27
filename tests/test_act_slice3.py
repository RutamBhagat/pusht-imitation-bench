"""Unit tests for Slice 3 unconfounded ACT recipes and pre-init eval-time overrides."""

from __future__ import annotations

from pathlib import Path

import draccus
import pytest
import torch
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies import ACTConfig, make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy

from pusht_bench.eval_harness import load_policy_bundle
from pusht_bench.schemas import TrainRecipe

CONFIG_DIR = Path("configs")
ACT_RECIPES = (
    "act_c100_default.yaml",
    "act_c20_a8_noaug.yaml",
    "act_c20_a8_photoaug.yaml",
)


def test_act_recipes_are_unconfounded_and_draccus_compatible() -> None:
    """Verify all three ACT recipes share identical batch_size/steps/seed/LR and parse cleanly."""
    recipes = {name: TrainRecipe.from_yaml(CONFIG_DIR / name) for name in ACT_RECIPES}

    batch_sizes = {r.batch_size for r in recipes.values()}
    steps_set = {r.steps for r in recipes.values()}
    seeds = {r.seed for r in recipes.values()}
    lrs = {r.policy_args.get("optimizer_lr") for r in recipes.values()}
    backbone_lrs = {r.policy_args.get("optimizer_lr_backbone") for r in recipes.values()}

    assert len(batch_sizes) == 1
    assert len(steps_set) == 1
    assert len(seeds) == 1
    assert len(lrs) == 1
    assert len(backbone_lrs) == 1

    for name, recipe in recipes.items():
        argv = recipe.to_lerobot_cli_args()
        assert "--trackio.enable=false" in argv
        assert "--policy.push_to_hub=false" in argv

        parsed = draccus.parse(TrainPipelineConfig, args=argv[1:])
        assert parsed.batch_size == recipe.batch_size
        assert parsed.steps == recipe.steps
        assert isinstance(parsed.policy, ACTConfig)
        assert parsed.policy.chunk_size == recipe.policy_args["chunk_size"]
        assert parsed.policy.n_action_steps == recipe.policy_args["n_action_steps"]
        assert parsed.trackio.enable is False
        assert parsed.policy.push_to_hub is False

        if name == "act_c20_a8_photoaug.yaml":
            assert parsed.dataset.image_transforms.enable is True
            tf_keys = set(parsed.dataset.image_transforms.tfs.keys())
            assert tf_keys == {"brightness", "contrast", "saturation", "hue", "sharpness"}
            assert "affine" not in tf_keys
        else:
            assert parsed.dataset.image_transforms.enable is False


def test_act_pre_init_eval_overrides(tmp_path: Path) -> None:
    """Verify pre-init n_action_steps and temporal_ensemble_coeff overrides build expected state."""
    ckpt_dir = tmp_path / "tiny_act_ckpt"
    cfg = ACTConfig(
        chunk_size=20,
        n_action_steps=8,
        vision_backbone="resnet18",
        pretrained_backbone_weights=None,
        dim_model=64,
        n_heads=4,
        dim_feedforward=128,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=8,
        device="cpu",
        input_features={
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
    )
    policy = ACTPolicy(cfg)
    policy.save_pretrained(ckpt_dir)

    stats = {
        "observation.image": {
            "mean": torch.zeros(3, 1, 1),
            "std": torch.ones(3, 1, 1),
        },
        "observation.state": {
            "mean": torch.zeros(2),
            "std": torch.ones(2),
        },
        "action": {
            "mean": torch.zeros(2),
            "std": torch.ones(2),
        },
    }
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=cfg, dataset_stats=stats)
    preprocessor.save_pretrained(ckpt_dir)
    postprocessor.save_pretrained(ckpt_dir)

    # 1. Override n_action_steps to 20 (full open-loop chunk)
    b20 = load_policy_bundle(ckpt_dir, device="cpu", n_action_steps=20)
    assert isinstance(b20.policy, ACTPolicy)
    assert b20.n_action_steps == 20
    assert b20.temporal_ensemble_coeff is None
    assert b20.policy._action_queue.maxlen == 20

    # 2. Override n_action_steps to 1 (replan every step, no temporal ensembling)
    b1 = load_policy_bundle(ckpt_dir, device="cpu", n_action_steps=1)
    assert isinstance(b1.policy, ACTPolicy)
    assert b1.n_action_steps == 1
    assert b1.temporal_ensemble_coeff is None
    assert b1.policy._action_queue.maxlen == 1

    # 3. Override temporal_ensemble_coeff=0.01 (initializes temporal_ensembler, n_action_steps=1)
    bte = load_policy_bundle(ckpt_dir, device="cpu", n_action_steps=1, temporal_ensemble_coeff=0.01)
    assert isinstance(bte.policy, ACTPolicy)
    assert bte.n_action_steps == 1
    assert bte.temporal_ensemble_coeff == pytest.approx(0.01)
    assert hasattr(bte.policy, "temporal_ensembler")
    assert bte.policy.temporal_ensembler.chunk_size == 20

    # 4. Reject n_action_steps > chunk_size
    with pytest.raises(ValueError, match="chunk_size"):
        load_policy_bundle(ckpt_dir, device="cpu", n_action_steps=25)

    # 5. Reject incompatible n_action_steps > 1 with temporal_ensemble_coeff
    with pytest.raises(ValueError, match="temporal ensembling requires n_action_steps == 1"):
        load_policy_bundle(ckpt_dir, device="cpu", n_action_steps=8, temporal_ensemble_coeff=0.01)
