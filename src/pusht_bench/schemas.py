"""Typed Pydantic v2 schemas for training recipes and evaluation results."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RngMode = Literal["per-episode", "global"]
DelayMode = Literal["both", "vision"]
CheckpointKind = Literal["lerobot", "bc_mlp"]
ExecutionMode = Literal["sync", "async_naive", "async_repaint", "async_rtc"]
RtcSchedule = Literal["exp", "linear", "zeros"]


class CheckpointValidationError(ValueError):
    """Raised when a checkpoint directory is missing required files."""


class SeedMismatchError(ValueError):
    """Raised when compared evaluation results do not share identical seed lists."""


class PerturbationConfig(BaseModel):
    """Closed-loop deployment perturbation settings."""

    model_config = ConfigDict(extra="forbid")

    obs_delay: int = Field(default=0, ge=0)
    delay_mode: DelayMode = "both"
    noise_std: float = Field(default=0.0, ge=0.0)
    occlusion_px: int = Field(default=0, ge=0)

    @property
    def is_active(self) -> bool:
        """Return True if any deployment perturbation is enabled."""
        return self.obs_delay > 0 or self.noise_std > 0.0 or self.occlusion_px > 0


class EpisodeResult(BaseModel):
    """Metrics recorded for a single closed-loop PushT episode."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    max_reward: float = Field(ge=0.0, le=1.0)
    sum_reward: float = Field(ge=0.0)
    max_coverage: float = Field(ge=0.0)
    success: bool
    steps: int = Field(ge=1)
    mean_boundary_jump: float | None = Field(default=None, ge=0.0)
    n_chunk_switches: int | None = Field(default=None, ge=0)


class HardwareProvenance(BaseModel):
    """Hardware, software, and git provenance recorded at evaluation time."""

    model_config = ConfigDict(extra="forbid")

    device: str
    gpu_name: str | None = None
    torch_version: str
    lerobot_version: str
    gym_pusht_version: str
    git_commit: str | None = None
    timestamp_utc: str


class EvalResult(BaseModel):
    """Validated closed-loop evaluation artifact written to results/<run_id>.json."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    policy_name: str
    policy_type: str
    checkpoint_path: str
    rng_mode: RngMode = "per-episode"
    scheduler_type: str | None = None
    num_inference_steps: int | None = None
    n_action_steps: int | None = None
    temporal_ensemble_coeff: float | None = None
    execution_mode: ExecutionMode = "sync"
    inference_delay: int = Field(default=0, ge=0)
    rtc_guidance_weight: float | None = Field(default=None, ge=0.0)
    rtc_schedule: RtcSchedule | None = None
    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)
    n_episodes: int = Field(ge=1)
    seeds: list[int]
    success_rate: float = Field(ge=0.0, le=1.0)
    success_ci95: tuple[float, float]
    avg_max_reward: float = Field(ge=0.0, le=1.0)
    avg_max_coverage: float = Field(ge=0.0)
    near_miss_rate: float = Field(ge=0.0, le=1.0)
    forward_latency_p50_ms: float = Field(ge=0.0)
    forward_latency_p95_ms: float = Field(ge=0.0)
    amortized_step_latency_ms: float = Field(ge=0.0)
    mean_boundary_jump: float | None = Field(default=None, ge=0.0)
    p95_boundary_jump: float | None = Field(default=None, ge=0.0)
    eval_wall_s: float = Field(ge=0.0)
    gif_paths: dict[str, str] = Field(default_factory=dict)
    provenance: HardwareProvenance
    episodes: list[EpisodeResult]

    @model_validator(mode="after")
    def _validate_episodes_and_seeds(self) -> EvalResult:
        if len(self.episodes) != self.n_episodes:
            raise ValueError(
                f"n_episodes={self.n_episodes} does not match len(episodes)={len(self.episodes)}"
            )
        ep_seeds = [ep.seed for ep in self.episodes]
        if self.seeds != ep_seeds:
            raise ValueError("top-level seeds list does not match per-episode seeds")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("duplicate seeds found in evaluation result")
        ci_low, ci_high = self.success_ci95
        if not (0.0 <= ci_low <= ci_high <= 1.0):
            raise ValueError(f"invalid success_ci95 bounds: {self.success_ci95}")
        return self


class ImageTransformsRecipe(BaseModel):
    """Photometric-only dataset image transforms (forbids spatial/affine transforms on PushT)."""

    model_config = ConfigDict(extra="forbid")

    enable: bool = False
    max_num_transforms: int = Field(default=3, ge=1)
    random_order: bool = False
    tfs: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("tfs")
    @classmethod
    def _forbid_spatial_transforms(
        cls, value: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        for name, spec in value.items():
            tf_type = str(spec.get("type", ""))
            if "affine" in name.lower() or "affine" in tf_type.lower():
                raise ValueError(
                    "Spatial/affine transforms are forbidden on PushT because target (x, y) "
                    f"actions are absolute coordinates (got transform {name!r}: {spec!r})."
                )
        return value


def _format_cli_value(value: Any) -> str:
    """Serialize a Python scalar/container to a draccus-compatible CLI value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


class TrainRecipe(BaseModel):
    """Validated training recipe translated into explicit lerobot-train CLI arguments."""

    model_config = ConfigDict(extra="forbid")

    run_name: str
    output_dir: str
    policy_type: Literal["diffusion", "act"]
    dataset_repo_id: str = "lerobot/pusht"
    env_type: str = "pusht"
    device: str = "cuda"
    seed: int = 1000
    steps: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    save_freq: int = Field(ge=0)
    env_eval_freq: int = Field(ge=0)
    log_freq: int = Field(default=200, ge=0)
    num_workers: int = Field(default=4, ge=0)
    eval_n_episodes: int = Field(default=10, ge=1)
    eval_batch_size: int = Field(default=1, ge=1)
    eval_use_async_envs: bool = False
    ema_type: Literal["warmup", "constant"] | None = None
    ema_args: dict[str, Any] = Field(default_factory=dict)
    policy_args: dict[str, Any] = Field(default_factory=dict)
    optimizer_args: dict[str, Any] = Field(default_factory=dict)
    scheduler_args: dict[str, Any] = Field(default_factory=dict)
    image_transforms: ImageTransformsRecipe | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainRecipe:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
        return cls.model_validate(raw)

    def to_lerobot_cli_args(self, executable: str = "lerobot-train") -> list[str]:
        """Build explicit lerobot-train argv enforcing local-only, no-Trackio execution."""
        args: list[str] = [
            executable,
            f"--policy.type={self.policy_type}",
            f"--policy.device={self.device}",
            "--policy.push_to_hub=false",
            "--trackio.enable=false",
            f"--dataset.repo_id={self.dataset_repo_id}",
            f"--env.type={self.env_type}",
            f"--job_name={self.run_name}",
            f"--output_dir={self.output_dir}",
            f"--seed={self.seed}",
            f"--steps={self.steps}",
            f"--batch_size={self.batch_size}",
            f"--save_freq={self.save_freq}",
            f"--env_eval_freq={self.env_eval_freq}",
            f"--log_freq={self.log_freq}",
            f"--num_workers={self.num_workers}",
            f"--eval.n_episodes={self.eval_n_episodes}",
            f"--eval.batch_size={self.eval_batch_size}",
            f"--eval.use_async_envs={_format_cli_value(self.eval_use_async_envs)}",
        ]

        if self.ema_type is not None:
            args.append(f"--ema.type={self.ema_type}")
            for key, value in self.ema_args.items():
                args.append(f"--ema.{key}={_format_cli_value(value)}")

        for key, value in self.policy_args.items():
            if key in {"type", "device", "push_to_hub"}:
                raise ValueError(f"policy_args must not override reserved key {key!r}")
            args.append(f"--policy.{key}={_format_cli_value(value)}")

        for key, value in self.optimizer_args.items():
            args.append(f"--optimizer.{key}={_format_cli_value(value)}")

        for key, value in self.scheduler_args.items():
            args.append(f"--scheduler.{key}={_format_cli_value(value)}")

        if self.image_transforms is not None and self.image_transforms.enable:
            args.append("--dataset.image_transforms.enable=true")
            args.append(
                f"--dataset.image_transforms.max_num_transforms="
                f"{self.image_transforms.max_num_transforms}"
            )
            args.append(
                f"--dataset.image_transforms.random_order="
                f"{_format_cli_value(self.image_transforms.random_order)}"
            )
            if self.image_transforms.tfs:
                args.append(
                    f"--dataset.image_transforms.tfs={_format_cli_value(self.image_transforms.tfs)}"
                )

        return args


def validate_checkpoint_dir(path: str | Path) -> CheckpointKind:
    """Validate a checkpoint directory and return its kind ('lerobot' or 'bc_mlp').

    Rejects missing directories and LeRobot checkpoints missing v0.7 processor configs
    (`policy_preprocessor.json` and `policy_postprocessor.json`).
    """
    ckpt = Path(path)
    if not ckpt.is_dir():
        raise CheckpointValidationError(f"Checkpoint directory does not exist: {ckpt}")

    if (ckpt / "bc_mlp_config.json").is_file():
        missing_bc = [
            fname
            for fname in ("bc_mlp_config.json", "bc_mlp_stats.json", "model.safetensors")
            if not (ckpt / fname).is_file()
        ]
        if missing_bc:
            raise CheckpointValidationError(
                f"Incomplete BC-MLP checkpoint at {ckpt}; missing: {', '.join(missing_bc)}"
            )
        return "bc_mlp"

    required_lerobot = (
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    )
    missing = [fname for fname in required_lerobot if not (ckpt / fname).is_file()]
    if missing:
        raise CheckpointValidationError(
            f"Invalid LeRobot v0.7 checkpoint at {ckpt}; missing required files: "
            f"{', '.join(missing)}. Legacy checkpoints without processor JSONs are not supported."
        )
    return "lerobot"


def validate_matched_seeds(results: Sequence[EvalResult]) -> list[int]:
    """Verify that all compared evaluation results share the exact same seed list."""
    if not results:
        raise SeedMismatchError("Cannot validate seeds on an empty sequence of EvalResult.")
    reference_seeds = list(results[0].seeds)
    reference_id = results[0].run_id
    for res in results[1:]:
        if res.seeds != reference_seeds:
            raise SeedMismatchError(
                f"Seed list mismatch between {reference_id!r} (n={len(reference_seeds)}) "
                f"and {res.run_id!r} (n={len(res.seeds)})."
            )
    return reference_seeds
