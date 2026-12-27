"""Fair single-step Behavioral Cloning baseline with ResNet18 + SpatialSoftmax."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from lerobot.policies.diffusion.modeling_diffusion import SpatialSoftmax
from lerobot.policies.utils import get_output_shape
from lerobot.utils.constants import OBS_IMAGE, OBS_STATE
from lerobot.utils.random_utils import set_seed
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class BCMLPConfig(BaseModel):
    """Architecture and preprocessing configuration for single-step SpatialSoftmax BC-MLP."""

    model_config = ConfigDict(extra="forbid")

    policy_type: str = "bc_mlp"
    vision_backbone: str = "resnet18"
    pretrained_backbone: bool = True
    crop_shape: tuple[int, int] | None = (84, 84)
    spatial_softmax_num_keypoints: int = Field(default=32, ge=1)
    visual_feature_dim: int = Field(default=64, ge=1)
    mlp_hidden_dims: tuple[int, ...] = (256, 256)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    state_dim: int = 2
    action_dim: int = 2
    image_shape: tuple[int, int, int] = (3, 96, 96)


class BCMLPStats(BaseModel):
    """Dataset normalization statistics persisted alongside BC-MLP weights."""

    model_config = ConfigDict(extra="forbid")

    image_mean: list[float]
    image_std: list[float]
    state_min: list[float]
    state_max: list[float]
    action_min: list[float]
    action_max: list[float]


class BCMLPPolicy(nn.Module):
    """Single-step visuomotor BC-MLP using ResNet18 spatial feature maps + SpatialSoftmax.

    Avoids Global Average Pooling (GAP) spatial coordinate collapse by projecting the final
    ResNet18 spatial feature map through a 32-keypoint `SpatialSoftmax` head (matching
    Diffusion Policy's visual encoder), concatenating normalized `agent_pos`, and predicting
    a single-step `(x, y)` action via an MLP.
    """

    image_mean: Tensor
    image_std: Tensor
    state_min: Tensor
    state_max: Tensor
    action_min: Tensor
    action_max: Tensor

    def __init__(self, config: BCMLPConfig, stats: BCMLPStats) -> None:
        super().__init__()
        self.config = config
        self.stats = stats

        # Cropping (random during train, center during eval — mirrors DiffusionRgbEncoder)
        if config.crop_shape is not None:
            self.center_crop: nn.Module | None = torchvision.transforms.CenterCrop(
                config.crop_shape
            )
            self.random_crop: nn.Module | None = torchvision.transforms.RandomCrop(
                config.crop_shape
            )
        else:
            self.center_crop = None
            self.random_crop = None

        # ResNet18 spatial backbone (strip avgpool & fc)
        weights = (
            torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            if config.pretrained_backbone and config.vision_backbone == "resnet18"
            else None
        )
        backbone_model = getattr(torchvision.models, config.vision_backbone)(weights=weights)
        self.backbone = nn.Sequential(*(list(backbone_model.children())[:-2]))

        spatial_hw = config.crop_shape if config.crop_shape is not None else config.image_shape[1:]
        dummy_shape = (1, config.image_shape[0], spatial_hw[0], spatial_hw[1])
        feature_map_shape = get_output_shape(self.backbone, dummy_shape)[1:]

        self.spatial_softmax = SpatialSoftmax(
            feature_map_shape, num_kp=config.spatial_softmax_num_keypoints
        )
        self.visual_proj = nn.Sequential(
            nn.Linear(config.spatial_softmax_num_keypoints * 2, config.visual_feature_dim),
            nn.ReLU(),
        )

        # MLP head: [visual_feature_dim + state_dim] -> hidden dims -> action_dim
        mlp_layers: list[nn.Module] = []
        in_dim = config.visual_feature_dim + config.state_dim
        for hidden_dim in config.mlp_hidden_dims:
            mlp_layers.append(nn.Linear(in_dim, hidden_dim))
            mlp_layers.append(nn.LayerNorm(hidden_dim))
            mlp_layers.append(nn.ReLU())
            if config.dropout > 0.0:
                mlp_layers.append(nn.Dropout(config.dropout))
            in_dim = hidden_dim
        mlp_layers.append(nn.Linear(in_dim, config.action_dim))
        self.mlp = nn.Sequential(*mlp_layers)

        # Normalization buffers (MEAN_STD for images; MIN_MAX -> [-1, 1] for state & action)
        self.register_buffer(
            "image_mean", torch.tensor(stats.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "image_std", torch.tensor(stats.image_std, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer("state_min", torch.tensor(stats.state_min, dtype=torch.float32))
        self.register_buffer("state_max", torch.tensor(stats.state_max, dtype=torch.float32))
        self.register_buffer("action_min", torch.tensor(stats.action_min, dtype=torch.float32))
        self.register_buffer("action_max", torch.tensor(stats.action_max, dtype=torch.float32))

    def reset(self) -> None:
        """Single-step reactive policy has no internal action queue to reset."""

    def normalize_image(self, image: Tensor) -> Tensor:
        return (image - self.image_mean) / (self.image_std + 1e-8)

    def normalize_state(self, state: Tensor) -> Tensor:
        return 2.0 * (state - self.state_min) / (self.state_max - self.state_min + 1e-8) - 1.0

    def normalize_action(self, action: Tensor) -> Tensor:
        return 2.0 * (action - self.action_min) / (self.action_max - self.action_min + 1e-8) - 1.0

    def unnormalize_action(self, norm_action: Tensor) -> Tensor:
        return 0.5 * (norm_action + 1.0) * (self.action_max - self.action_min) + self.action_min

    def forward_normalized(self, image: Tensor, state: Tensor) -> Tensor:
        """Predict normalized action in [-1, 1] from raw [0, 1] image and raw state."""
        x = self.normalize_image(image)
        if self.random_crop is not None and self.center_crop is not None:
            x = self.random_crop(x) if self.training else self.center_crop(x)
        keypoints = self.spatial_softmax(self.backbone(x))
        vis_feat = self.visual_proj(torch.flatten(keypoints, start_dim=1))
        norm_state = self.normalize_state(state)
        fused = torch.cat([vis_feat, norm_state], dim=-1)
        return self.mlp(fused)

    @torch.inference_mode()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Select a single unnormalized action tensor `(B, 2)` from canonical observation batch."""
        device = next(self.parameters()).device
        image = batch[OBS_IMAGE].to(device=device, dtype=torch.float32)
        state = batch[OBS_STATE].to(device=device, dtype=torch.float32)
        norm_action = self.forward_normalized(image, state)
        action = self.unnormalize_action(norm_action)
        return action.clamp(0.0, 512.0)

    def save_pretrained(self, save_dir: str | Path) -> None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "bc_mlp_config.json").write_text(
            self.config.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (out / "bc_mlp_stats.json").write_text(
            self.stats.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        state_dict = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state_dict, str(out / "model.safetensors"))

    @classmethod
    def from_pretrained(cls, checkpoint_dir: str | Path, device: str = "cuda") -> BCMLPPolicy:
        ckpt = Path(checkpoint_dir)
        config = BCMLPConfig.model_validate_json((ckpt / "bc_mlp_config.json").read_text("utf-8"))
        stats = BCMLPStats.model_validate_json((ckpt / "bc_mlp_stats.json").read_text("utf-8"))
        # Skip downloading ImageNet weights when loading pretrained checkpoint weights.
        load_cfg = config.model_copy(update={"pretrained_backbone": False})
        policy = cls(load_cfg, stats)
        policy.config = config
        state_dict = load_file(str(ckpt / "model.safetensors"), device="cpu")
        policy.load_state_dict(state_dict, strict=True)
        policy.to(device)
        policy.eval()
        return policy


def _preload_pusht_dataset(
    repo_id: str, num_workers: int
) -> tuple[Tensor, Tensor, Tensor, BCMLPStats]:
    """Load all PushT frames into compact uint8/float32 RAM tensors for fast training."""
    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset(repo_id, return_uint8=True)
    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
    )

    n_total = len(dataset)
    images = torch.empty((n_total, 3, 96, 96), dtype=torch.uint8)
    states = torch.empty((n_total, 2), dtype=torch.float32)
    actions = torch.empty((n_total, 2), dtype=torch.float32)

    offset = 0
    for batch in loader:
        bsz = batch["action"].shape[0]
        img = batch[OBS_IMAGE]
        if img.dtype != torch.uint8:
            img = (img.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        images[offset : offset + bsz] = img
        states[offset : offset + bsz] = batch[OBS_STATE].float()
        actions[offset : offset + bsz] = batch["action"].float()
        offset += bsz

    meta_stats = dataset.meta.stats
    if meta_stats is None:
        raise RuntimeError(f"Dataset {repo_id!r} metadata has no normalization stats.")
    stats = BCMLPStats(
        image_mean=IMAGENET_MEAN,
        image_std=IMAGENET_STD,
        state_min=[float(v) for v in np.asarray(meta_stats[OBS_STATE]["min"]).reshape(-1)],
        state_max=[float(v) for v in np.asarray(meta_stats[OBS_STATE]["max"]).reshape(-1)],
        action_min=[float(v) for v in np.asarray(meta_stats["action"]["min"]).reshape(-1)],
        action_max=[float(v) for v in np.asarray(meta_stats["action"]["max"]).reshape(-1)],
    )
    return images, states, actions, stats


def train_bc_mlp(
    output_dir: str | Path,
    *,
    dataset_repo_id: str = "lerobot/pusht",
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    seed: int = 1000,
    device: str = "cuda",
    num_workers: int = 4,
    config: BCMLPConfig | None = None,
) -> dict[str, Any]:
    """Train the standalone SpatialSoftmax BC-MLP baseline on PushT and save checkpoint."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested for BC-MLP training, but CUDA is unavailable.")

    set_seed(seed)
    t_start = time.perf_counter()

    images, states, actions, stats = _preload_pusht_dataset(
        dataset_repo_id, num_workers=num_workers
    )
    preload_s = time.perf_counter() - t_start

    cfg = config or BCMLPConfig()
    policy = BCMLPPolicy(cfg, stats).to(device)
    policy.train()

    tensor_ds = TensorDataset(images, states, actions)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        tensor_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=(device == "cuda"),
        generator=generator,
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=lr * 0.01
    )

    epoch_losses: list[float] = []
    global_step = 0
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        n_batches = 0
        for img_u8, st, act in train_loader:
            img_f = img_u8.to(device=device, non_blocking=True).float().div_(255.0)
            st_d = st.to(device=device, non_blocking=True)
            act_d = act.to(device=device, non_blocking=True)

            target = policy.normalize_action(act_d)
            pred = policy.forward_normalized(img_f, st_d)
            loss = F.mse_loss(pred, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1
            global_step += 1

        mean_loss = running_loss / max(1, n_batches)
        epoch_losses.append(mean_loss)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            elapsed = time.perf_counter() - t_train_start
            print(
                f"[bc_mlp] epoch {epoch:02d}/{epochs} | mse_loss={mean_loss:.5f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | elapsed={elapsed:.1f}s",
                flush=True,
            )

    train_s = time.perf_counter() - t_train_start
    out_path = Path(output_dir)
    policy.eval()
    policy.save_pretrained(out_path)

    summary = {
        "output_dir": str(out_path),
        "dataset_repo_id": dataset_repo_id,
        "num_frames": int(images.shape[0]),
        "epochs": epochs,
        "batch_size": batch_size,
        "total_steps": global_step,
        "seed": seed,
        "preload_s": round(preload_s, 2),
        "train_s": round(train_s, 2),
        "final_mse_loss": epoch_losses[-1],
        "epoch_losses": epoch_losses,
    }
    (out_path / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
