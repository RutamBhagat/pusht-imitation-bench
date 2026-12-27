"""Seed-locked closed-loop PushT evaluation harness with dual latency tracking."""

from __future__ import annotations

import datetime as dt
import importlib.metadata
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gym_pusht  # noqa: F401
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from lerobot.configs import PreTrainedConfig
from lerobot.envs import (
    make_env_config,
    make_env_pre_post_processors,
    preprocess_observation,
)
from lerobot.policies import (
    ACTConfig,
    DiffusionConfig,
    PreTrainedPolicy,
    get_policy_class,
    make_pre_post_processors,
)
from lerobot.processor import policy_output_to_transition, transition_to_policy_action
from lerobot.utils.constants import ACTION
from lerobot.utils.random_utils import set_seed
from PIL import Image
from torch import Tensor

from pusht_bench.baselines.bc_mlp import BCMLPPolicy
from pusht_bench.perturbations import PerturbedPushTWrapper, render_comparison_frame
from pusht_bench.rtc import DiffusionRTCController, compute_boundary_jump
from pusht_bench.schemas import (
    EpisodeResult,
    EvalResult,
    ExecutionMode,
    HardwareProvenance,
    PerturbationConfig,
    RngMode,
    RtcSchedule,
    validate_checkpoint_dir,
)
from pusht_bench.stats import PUSHT_SUCCESS_THRESHOLD, compute_near_miss_rate, wilson_ci

PUSHT_TASK_DESCRIPTION = "Push the T-shaped block onto the T-shaped target."
DEFAULT_MAX_EPISODE_STEPS = 300


@dataclass(frozen=True)
class LoadedPolicyBundle:
    """Unified wrapper around a loaded LeRobot or local baseline policy."""

    policy: PreTrainedPolicy | BCMLPPolicy
    policy_type: str
    is_lerobot: bool
    env_preprocessor: Any
    env_postprocessor: Any
    preprocessor: Any
    postprocessor: Any
    scheduler_type: str | None
    num_inference_steps: int | None
    n_action_steps: int | None
    temporal_ensemble_coeff: float | None


def _get_git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() or None
    except Exception:
        return None


def _collect_provenance(device: str) -> HardwareProvenance:
    gpu_name = (
        torch.cuda.get_device_name(0)
        if device.startswith("cuda") and torch.cuda.is_available()
        else None
    )
    return HardwareProvenance(
        device=device,
        gpu_name=gpu_name,
        torch_version=torch.__version__,
        lerobot_version=importlib.metadata.version("lerobot"),
        gym_pusht_version=importlib.metadata.version("gym-pusht"),
        git_commit=_get_git_commit(),
        timestamp_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _sync_if_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _is_replan_step(bundle: LoadedPolicyBundle) -> bool:
    """Return True if the upcoming select_action call will trigger a model forward pass."""
    if not bundle.is_lerobot:
        return True
    policy = bundle.policy
    queues = getattr(policy, "_queues", None)
    if isinstance(queues, dict) and ACTION in queues:
        return len(queues[ACTION]) == 0
    cfg = getattr(policy, "config", None)
    if cfg is not None and getattr(cfg, "temporal_ensemble_coeff", None) is not None:
        return True
    action_queue = getattr(policy, "_action_queue", None)
    if action_queue is not None:
        return len(action_queue) == 0
    return True


def _assert_lerobot_overrides(
    policy: PreTrainedPolicy | BCMLPPolicy,
    policy_type: str,
    *,
    noise_scheduler: str | None,
    num_inference_steps: int | None,
    n_action_steps: int | None,
    temporal_ensemble_coeff: float | None,
) -> None:
    """Fail fast if a requested eval-time override silently no-oped during policy construction."""
    if policy_type == "diffusion":
        diffusion_model = getattr(policy, "diffusion", None)
        if diffusion_model is None:
            raise RuntimeError("DiffusionPolicy missing expected `diffusion` submodule.")
        if noise_scheduler is not None:
            expected_cls = "DDIMScheduler" if noise_scheduler.upper() == "DDIM" else "DDPMScheduler"
            actual_cls = type(diffusion_model.noise_scheduler).__name__
            if actual_cls != expected_cls:
                raise RuntimeError(
                    f"Requested noise scheduler {expected_cls}, "
                    f"but policy constructed {actual_cls}."
                )
            sched_cfg = diffusion_model.noise_scheduler.config
            policy_cfg = getattr(policy, "config", None)
            if isinstance(policy_cfg, DiffusionConfig):
                preserved_fields = (
                    "num_train_timesteps",
                    "beta_start",
                    "beta_end",
                    "beta_schedule",
                    "clip_sample",
                    "clip_sample_range",
                    "prediction_type",
                )
                for field_name in preserved_fields:
                    expected_val = getattr(policy_cfg, field_name)
                    actual_val = (
                        sched_cfg[field_name]
                        if isinstance(sched_cfg, dict)
                        else getattr(sched_cfg, field_name)
                    )
                    if actual_val != expected_val:
                        raise RuntimeError(
                            f"Noise scheduler override failed to preserve {field_name}: "
                            f"expected {expected_val!r}, got {actual_val!r}."
                        )
        if num_inference_steps is not None:
            actual_steps = getattr(diffusion_model, "num_inference_steps", None)
            if actual_steps != num_inference_steps:
                raise RuntimeError(
                    f"Requested num_inference_steps={num_inference_steps}, "
                    f"but policy constructed {actual_steps}."
                )
        if n_action_steps is not None:
            queues = getattr(policy, "_queues", {})
            actual_maxlen = queues[ACTION].maxlen if ACTION in queues else None
            if actual_maxlen != n_action_steps:
                raise RuntimeError(
                    f"Requested n_action_steps={n_action_steps}, "
                    f"but policy action queue maxlen is {actual_maxlen}."
                )

    if policy_type == "act":
        if temporal_ensemble_coeff is not None:
            ensembler = getattr(policy, "temporal_ensembler", None)
            if ensembler is None:
                raise RuntimeError(
                    "Requested temporal_ensemble_coeff override, "
                    "but ACTPolicy did not initialize `temporal_ensembler`."
                )
            actual_coeff = getattr(policy.config, "temporal_ensemble_coeff", None)
            if actual_coeff is None or abs(float(actual_coeff) - temporal_ensemble_coeff) > 1e-9:
                raise RuntimeError(
                    f"Requested temporal_ensemble_coeff={temporal_ensemble_coeff}, "
                    f"but ACTPolicy config has {actual_coeff}."
                )
            if getattr(policy.config, "n_action_steps", None) != 1:
                raise RuntimeError(
                    "Expected ACTPolicy config `n_action_steps == 1` with temporal ensembling, "
                    f"got {getattr(policy.config, 'n_action_steps', None)}."
                )
            expected_chunk = getattr(policy.config, "chunk_size", None)
            if getattr(ensembler, "chunk_size", None) != expected_chunk:
                raise RuntimeError(
                    f"Expected ACTTemporalEnsembler chunk_size={expected_chunk}, "
                    f"got {getattr(ensembler, 'chunk_size', None)}."
                )
        elif n_action_steps is not None:
            action_queue = getattr(policy, "_action_queue", None)
            actual_maxlen = action_queue.maxlen if action_queue is not None else None
            if actual_maxlen != n_action_steps:
                raise RuntimeError(
                    f"Requested n_action_steps={n_action_steps}, "
                    f"but ACTPolicy `_action_queue` maxlen is {actual_maxlen}."
                )
            if getattr(policy.config, "n_action_steps", None) != n_action_steps:
                raise RuntimeError(
                    f"Requested n_action_steps={n_action_steps}, "
                    f"but ACTPolicy config has {getattr(policy.config, 'n_action_steps', None)}."
                )


def load_policy_bundle(
    checkpoint_path: str | Path,
    *,
    device: str = "cuda",
    noise_scheduler: str | None = None,
    num_inference_steps: int | None = None,
    n_action_steps: int | None = None,
    temporal_ensemble_coeff: float | None = None,
) -> LoadedPolicyBundle:
    """Validate and load a LeRobot v0.7 checkpoint or local BC-MLP baseline."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {device!r}, but CUDA is unavailable.")

    ckpt_path = Path(checkpoint_path)
    kind = validate_checkpoint_dir(ckpt_path)

    if kind == "bc_mlp":
        if any(
            v is not None
            for v in (noise_scheduler, num_inference_steps, n_action_steps, temporal_ensemble_coeff)
        ):
            raise ValueError("Eval-time scheduler/chunk overrides are not supported for BC-MLP.")
        bc_policy = BCMLPPolicy.from_pretrained(ckpt_path, device=device)
        return LoadedPolicyBundle(
            policy=bc_policy,
            policy_type="bc_mlp",
            is_lerobot=False,
            env_preprocessor=None,
            env_postprocessor=None,
            preprocessor=None,
            postprocessor=None,
            scheduler_type=None,
            num_inference_steps=None,
            n_action_steps=1,
            temporal_ensemble_coeff=None,
        )

    # LeRobot v0.7 pre-init PreTrainedConfig loading & mutation
    policy_cfg = PreTrainedConfig.from_pretrained(ckpt_path)
    policy_cfg.pretrained_path = ckpt_path
    policy_cfg.device = device
    policy_cfg.use_amp = False

    if noise_scheduler is not None:
        if not isinstance(policy_cfg, DiffusionConfig):
            raise ValueError(
                f"--noise-scheduler is only valid for diffusion policies, got {policy_cfg.type!r}"
            )
        normalized_sched = noise_scheduler.upper()
        if normalized_sched not in {"DDPM", "DDIM"}:
            raise ValueError(f"Unsupported noise scheduler: {noise_scheduler!r}")
        policy_cfg.noise_scheduler_type = normalized_sched

    if num_inference_steps is not None:
        if not isinstance(policy_cfg, DiffusionConfig):
            raise ValueError(
                f"--num-inference-steps is only valid for diffusion policies, "
                f"got {policy_cfg.type!r}"
            )
        requested_steps = int(num_inference_steps)
        if requested_steps < 1 or requested_steps > policy_cfg.num_train_timesteps:
            raise ValueError(
                f"num_inference_steps ({requested_steps}) must be in "
                f"[1, {policy_cfg.num_train_timesteps}]."
            )
        policy_cfg.num_inference_steps = requested_steps

    if n_action_steps is not None:
        if isinstance(policy_cfg, ACTConfig):
            if n_action_steps > policy_cfg.chunk_size:
                raise ValueError(
                    f"n_action_steps ({n_action_steps}) cannot exceed ACT chunk_size "
                    f"({policy_cfg.chunk_size})."
                )
            policy_cfg.n_action_steps = int(n_action_steps)
        elif isinstance(policy_cfg, DiffusionConfig):
            if n_action_steps > policy_cfg.horizon:
                raise ValueError(
                    f"n_action_steps ({n_action_steps}) cannot exceed Diffusion horizon "
                    f"({policy_cfg.horizon})."
                )
            policy_cfg.n_action_steps = int(n_action_steps)
        else:
            raise ValueError(f"Policy type {policy_cfg.type!r} has no `n_action_steps` override.")

    if temporal_ensemble_coeff is not None:
        if not isinstance(policy_cfg, ACTConfig):
            raise ValueError(
                f"--temporal-ensemble-coeff is only valid for ACT policies, got {policy_cfg.type!r}"
            )
        if n_action_steps is not None and n_action_steps != 1:
            raise ValueError(
                f"ACT temporal ensembling requires n_action_steps == 1, got {n_action_steps}."
            )
        # ACTConfig requires n_action_steps == 1 when temporal_ensemble_coeff is enabled.
        policy_cfg.n_action_steps = 1
        policy_cfg.temporal_ensemble_coeff = float(temporal_ensemble_coeff)

    policy_cls = get_policy_class(policy_cfg.type)
    policy = policy_cls.from_pretrained(ckpt_path, config=policy_cfg)
    policy.to(device)
    policy.eval()

    _assert_lerobot_overrides(
        policy,
        policy_cfg.type,
        noise_scheduler=noise_scheduler,
        num_inference_steps=num_inference_steps,
        n_action_steps=n_action_steps,
        temporal_ensemble_coeff=temporal_ensemble_coeff,
    )

    env_cfg = make_env_config("pusht")
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy_cfg
    )
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=ckpt_path,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    resolved_scheduler: str | None = None
    resolved_inference_steps: int | None = None
    if policy_cfg.type == "diffusion":
        resolved_scheduler = str(getattr(policy_cfg, "noise_scheduler_type", "DDPM"))
        diffusion_model = getattr(policy, "diffusion", None)
        if diffusion_model is not None:
            resolved_inference_steps = int(diffusion_model.num_inference_steps)

    resolved_n_action_steps = getattr(policy_cfg, "n_action_steps", None)
    resolved_te_coeff = getattr(policy_cfg, "temporal_ensemble_coeff", None)

    return LoadedPolicyBundle(
        policy=policy,
        policy_type=str(policy_cfg.type),
        is_lerobot=True,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        scheduler_type=resolved_scheduler,
        num_inference_steps=resolved_inference_steps,
        n_action_steps=int(resolved_n_action_steps)
        if resolved_n_action_steps is not None
        else None,
        temporal_ensemble_coeff=(
            float(resolved_te_coeff) if resolved_te_coeff is not None else None
        ),
    )


def _make_pusht_env(
    *,
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS,
    env_wrapper: Callable[[gym.Env], gym.Env] | None = None,
) -> gym.Env:
    env: gym.Env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        visualization_width=384,
        visualization_height=384,
        max_episode_steps=max_episode_steps,
    )
    if env_wrapper is not None:
        env = env_wrapper(env)
    return env


def _select_action_step(
    bundle: LoadedPolicyBundle,
    raw_obs: dict[str, np.ndarray],
    *,
    rtc_controller: DiffusionRTCController | None = None,
) -> tuple[np.ndarray, bool, bool]:
    """Run preprocessing -> policy/RTC -> postprocessing; return (action, did_infer, did_switch)."""
    obs: dict[str, Any] = preprocess_observation(raw_obs)
    if isinstance(bundle.policy, BCMLPPolicy):
        action: Tensor = bundle.policy.select_action(obs)
        return np.asarray(action.to("cpu").numpy()[0], dtype=np.float32), True, False

    obs["task"] = [PUSHT_TASK_DESCRIPTION]
    obs = bundle.env_preprocessor(obs)
    obs = bundle.preprocessor(obs)

    if rtc_controller is not None:
        # Must NOT enter torch.inference_mode() here because PiGDM RTC enables autograd for VJPs.
        action, step_meta = rtc_controller.step(obs)
        action = bundle.postprocessor(action)
        action_transition = bundle.env_postprocessor({ACTION: action})
        final_action: Tensor = action_transition[ACTION]
        return (
            np.asarray(final_action.to("cpu").numpy()[0], dtype=np.float32),
            step_meta.did_infer,
            step_meta.did_switch,
        )

    will_replan = _is_replan_step(bundle)
    with torch.inference_mode():
        policy_out = bundle.policy.select_action(obs)
        action = transition_to_policy_action(policy_output_to_transition(policy_out))
    action = bundle.postprocessor(action)
    action_transition = bundle.env_postprocessor({ACTION: action})
    final_action = action_transition[ACTION]
    return np.asarray(final_action.to("cpu").numpy()[0], dtype=np.float32), will_replan, will_replan


def _run_episode(
    env: gym.Env,
    bundle: LoadedPolicyBundle,
    *,
    seed: int,
    device: str,
    rng_mode: RngMode,
    max_episode_steps: int,
    rtc_controller: DiffusionRTCController | None = None,
    record_frames: bool = False,
    composite_policy_view: bool = False,
) -> tuple[EpisodeResult, list[float], list[float], list[float], list[np.ndarray]]:
    """Run a single deterministic PushT episode and return metrics, timings, jumps, and frames."""
    if rng_mode == "per-episode":
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    reset_fn = getattr(bundle.policy, "reset", None)
    if callable(reset_fn):
        reset_fn()
    if rtc_controller is not None:
        rtc_controller.reset()
    if bundle.is_lerobot:
        bundle.preprocessor.reset()
        bundle.postprocessor.reset()

    raw_obs, _ = env.reset(seed=seed)
    frames: list[np.ndarray] = []
    if record_frames:
        frame = env.render()
        if isinstance(frame, np.ndarray):
            if composite_policy_view and "pixels" in raw_obs:
                frames.append(render_comparison_frame(frame, raw_obs["pixels"]))
            else:
                frames.append(frame)

    max_reward = 0.0
    sum_reward = 0.0
    success = False
    steps = 0
    forward_latencies_ms: list[float] = []
    step_latencies_ms: list[float] = []
    boundary_jumps_px: list[float] = []
    prev_action_np: np.ndarray | None = None

    terminated = False
    truncated = False

    while not (terminated or truncated) and steps < max_episode_steps:
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        action_np, did_infer, did_switch = _select_action_step(
            bundle, raw_obs, rtc_controller=rtc_controller
        )
        _sync_if_cuda(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        step_latencies_ms.append(elapsed_ms)
        if did_infer:
            forward_latencies_ms.append(elapsed_ms)
        if did_switch and prev_action_np is not None and (bundle.n_action_steps or 1) > 1:
            boundary_jumps_px.append(compute_boundary_jump(prev_action_np, action_np))
        prev_action_np = action_np

        raw_obs, reward_raw, terminated, truncated, info = env.step(action_np)
        reward = float(reward_raw)
        max_reward = max(max_reward, reward)
        sum_reward += reward
        if bool(info.get("is_success", False)):
            success = True
        steps += 1

        if record_frames:
            frame = env.render()
            if isinstance(frame, np.ndarray):
                if composite_policy_view and "pixels" in raw_obs:
                    frames.append(render_comparison_frame(frame, raw_obs["pixels"]))
                else:
                    frames.append(frame)

    ep_mean_jump = float(np.mean(boundary_jumps_px)) if boundary_jumps_px else None
    ep_switches = (
        len(boundary_jumps_px)
        if (rtc_controller is not None or (bundle.n_action_steps or 1) > 1)
        else None
    )
    episode_result = EpisodeResult(
        seed=seed,
        max_reward=max_reward,
        sum_reward=sum_reward,
        max_coverage=max_reward * PUSHT_SUCCESS_THRESHOLD,
        success=success,
        steps=max(1, steps),
        mean_boundary_jump=ep_mean_jump,
        n_chunk_switches=ep_switches,
    )
    return episode_result, forward_latencies_ms, step_latencies_ms, boundary_jumps_px, frames


def _select_representative_episodes(episodes: Sequence[EpisodeResult]) -> dict[str, EpisodeResult]:
    """Pick best, median, and worst episodes ordered by (success, max_reward, -steps)."""
    ranked = sorted(
        episodes,
        key=lambda ep: (int(ep.success), ep.max_reward, -ep.steps, -ep.seed),
    )
    return {
        "worst": ranked[0],
        "median": ranked[len(ranked) // 2],
        "best": ranked[-1],
    }


def _write_gif(frames: Sequence[np.ndarray], out_file: Path, *, compact: bool = False) -> None:
    """Write rollout frames to GIF; downsample/quantize noisy rollouts to keep repo lightweight."""
    if not compact or len(frames) <= 2:
        imageio.mimsave(str(out_file), list(frames), fps=10, loop=0)
        return
    sampled = list(frames[::2])
    if sampled[-1] is not frames[-1]:
        sampled.append(frames[-1])
    pil_frames = [
        Image.fromarray(f[:, :, :3]).quantize(
            colors=32, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
        )
        for f in sampled
    ]
    pil_frames[0].save(
        out_file,
        save_all=True,
        append_images=pil_frames[1:],
        duration=200,
        loop=0,
        optimize=True,
    )


def _export_gifs(
    env: gym.Env,
    bundle: LoadedPolicyBundle,
    episodes: Sequence[EpisodeResult],
    *,
    gif_dir: Path,
    device: str,
    rng_mode: RngMode,
    max_episode_steps: int,
    cached_frames: dict[int, list[np.ndarray]],
    rtc_controller: DiffusionRTCController | None = None,
    composite_policy_view: bool = False,
    compact_gifs: bool = False,
) -> dict[str, str]:
    gif_dir.mkdir(parents=True, exist_ok=True)
    selected = _select_representative_episodes(episodes)
    saved: dict[str, str] = {}
    rendered_by_seed: dict[int, list[np.ndarray]] = dict(cached_frames)

    for label, ep in selected.items():
        if ep.seed not in rendered_by_seed:
            _, _, _, _, frames = _run_episode(
                env,
                bundle,
                seed=ep.seed,
                device=device,
                rng_mode=rng_mode,
                max_episode_steps=max_episode_steps,
                rtc_controller=rtc_controller,
                record_frames=True,
                composite_policy_view=composite_policy_view,
            )
            rendered_by_seed[ep.seed] = frames
        out_file = gif_dir / f"{label}_seed{ep.seed}.gif"
        _write_gif(rendered_by_seed[ep.seed], out_file, compact=compact_gifs)
        saved[label] = str(out_file)
    return saved


def evaluate_policy(
    checkpoint_path: str | Path,
    *,
    run_id: str,
    policy_name: str | None = None,
    seeds: Sequence[int] | None = None,
    device: str = "cuda",
    rng_mode: RngMode = "per-episode",
    noise_scheduler: str | None = None,
    num_inference_steps: int | None = None,
    n_action_steps: int | None = None,
    temporal_ensemble_coeff: float | None = None,
    execution_mode: ExecutionMode = "sync",
    inference_delay: int = 0,
    rtc_guidance_weight: float | None = None,
    rtc_schedule: RtcSchedule | None = None,
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS,
    perturbation: PerturbationConfig | None = None,
    env_wrapper: Callable[[gym.Env], gym.Env] | None = None,
    output_json: str | Path | None = None,
    save_gifs: bool = True,
    gif_dir: str | Path | None = None,
) -> EvalResult:
    """Evaluate a policy deterministically on fixed PushT seeds and return validated EvalResult."""
    seed_list = list(seeds) if seeds is not None else list(range(50))
    if not seed_list:
        raise ValueError("seeds must contain at least one episode seed.")

    t_wall_start = time.perf_counter()

    # In global mode, match upstream lerobot-eval RNG & cuDNN/TF32 setup before model load.
    if rng_mode == "global":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        set_seed(seed_list[0])

    bundle = load_policy_bundle(
        checkpoint_path,
        device=device,
        noise_scheduler=noise_scheduler,
        num_inference_steps=num_inference_steps,
        n_action_steps=n_action_steps,
        temporal_ensemble_coeff=temporal_ensemble_coeff,
    )

    resolved_perturbation = perturbation or PerturbationConfig()
    use_rtc_controller = (
        execution_mode != "sync"
        or inference_delay > 0
        or rtc_guidance_weight is not None
        or rtc_schedule is not None
    )
    rtc_controller: DiffusionRTCController | None = None
    resolved_rtc_beta: float | None = None
    resolved_rtc_schedule: RtcSchedule | None = None

    if use_rtc_controller:
        if not bundle.is_lerobot or bundle.policy_type != "diffusion":
            raise ValueError(
                f"Execution mode {execution_mode!r} / inference_delay={inference_delay} is only "
                f"supported for Diffusion policies, got {bundle.policy_type!r}."
            )
        if inference_delay > 0 and resolved_perturbation.obs_delay > 0:
            raise ValueError(
                "Cannot combine --inference-delay > 0 with --obs-delay > 0 (would double-delay)."
            )
        resolved_rtc_beta = (
            float(rtc_guidance_weight)
            if rtc_guidance_weight is not None
            else (2.5 if execution_mode == "async_rtc" else None)
        )
        resolved_rtc_schedule = (
            rtc_schedule
            if rtc_schedule is not None
            else ("exp" if execution_mode == "async_rtc" else None)
        )
        rtc_controller = DiffusionRTCController(
            bundle.policy,
            mode=execution_mode,
            inference_delay=inference_delay,
            execution_horizon=bundle.n_action_steps,
            max_guidance_weight=resolved_rtc_beta if resolved_rtc_beta is not None else 0.0,
            prefix_schedule=resolved_rtc_schedule if resolved_rtc_schedule is not None else "exp",
        )

    resolved_wrapper = env_wrapper
    if resolved_wrapper is None and resolved_perturbation.is_active:
        resolved_wrapper = lambda e: PerturbedPushTWrapper(e, resolved_perturbation)  # noqa: E731

    env = _make_pusht_env(max_episode_steps=max_episode_steps, env_wrapper=resolved_wrapper)

    episodes: list[EpisodeResult] = []
    all_forward_ms: list[float] = []
    all_step_ms: list[float] = []
    all_boundary_jumps: list[float] = []
    cached_frames: dict[int, list[np.ndarray]] = {}
    record_during_eval = save_gifs and rng_mode == "global" and len(seed_list) <= 5
    composite_policy_view = resolved_perturbation.is_active

    try:
        with torch.no_grad():
            for seed in seed_list:
                ep_res, fwd_ms, stp_ms, jumps_px, frames = _run_episode(
                    env,
                    bundle,
                    seed=seed,
                    device=device,
                    rng_mode=rng_mode,
                    max_episode_steps=max_episode_steps,
                    rtc_controller=rtc_controller,
                    record_frames=record_during_eval,
                    composite_policy_view=composite_policy_view,
                )
                episodes.append(ep_res)
                all_forward_ms.extend(fwd_ms)
                all_step_ms.extend(stp_ms)
                all_boundary_jumps.extend(jumps_px)
                if record_during_eval:
                    cached_frames[seed] = frames

            # Verify diffusion scheduler timesteps post-inference on every Diffusion run
            if bundle.is_lerobot and bundle.policy_type == "diffusion":
                diffusion_model = getattr(bundle.policy, "diffusion", None)
                expected_steps = bundle.num_inference_steps
                if diffusion_model is not None and expected_steps is not None:
                    actual_len = len(diffusion_model.noise_scheduler.timesteps)
                    if actual_len != expected_steps:
                        raise RuntimeError(
                            f"Expected {expected_steps} scheduler timesteps after inference, "
                            f"got {actual_len}."
                        )

            gif_paths: dict[str, str] = {}
            if save_gifs:
                target_gif_dir = (
                    Path(gif_dir) if gif_dir is not None else Path("assets/rollouts") / run_id
                )
                gif_paths = _export_gifs(
                    env,
                    bundle,
                    episodes,
                    gif_dir=target_gif_dir,
                    device=device,
                    rng_mode=rng_mode,
                    max_episode_steps=max_episode_steps,
                    cached_frames=cached_frames,
                    rtc_controller=rtc_controller,
                    composite_policy_view=composite_policy_view,
                    compact_gifs=resolved_perturbation.noise_std > 0.0,
                )
    finally:
        env.close()

    # Exclude first warmup query/step when multiple observations exist.
    steady_fwd = all_forward_ms[1:] if len(all_forward_ms) > 1 else all_forward_ms
    steady_stp = all_step_ms[1:] if len(all_step_ms) > 1 else all_step_ms

    fwd_p50 = float(np.percentile(steady_fwd, 50)) if steady_fwd else 0.0
    fwd_p95 = float(np.percentile(steady_fwd, 95)) if steady_fwd else 0.0
    amortized_ms = float(np.mean(steady_stp)) if steady_stp else 0.0
    mean_jump = float(np.mean(all_boundary_jumps)) if all_boundary_jumps else None
    p95_jump = float(np.percentile(all_boundary_jumps, 95)) if all_boundary_jumps else None

    successes = [ep.success for ep in episodes]
    max_rewards = [ep.max_reward for ep in episodes]
    max_coverages = [ep.max_coverage for ep in episodes]
    n_success = sum(successes)

    result = EvalResult(
        run_id=run_id,
        policy_name=policy_name or run_id,
        policy_type=bundle.policy_type,
        checkpoint_path=str(checkpoint_path),
        rng_mode=rng_mode,
        scheduler_type=bundle.scheduler_type,
        num_inference_steps=bundle.num_inference_steps,
        n_action_steps=bundle.n_action_steps,
        temporal_ensemble_coeff=bundle.temporal_ensemble_coeff,
        execution_mode=execution_mode,
        inference_delay=inference_delay,
        rtc_guidance_weight=resolved_rtc_beta,
        rtc_schedule=resolved_rtc_schedule,
        perturbation=resolved_perturbation,
        n_episodes=len(episodes),
        seeds=seed_list,
        success_rate=n_success / len(episodes),
        success_ci95=wilson_ci(n_success, len(episodes)),
        avg_max_reward=float(np.mean(max_rewards)),
        avg_max_coverage=float(np.mean(max_coverages)),
        near_miss_rate=compute_near_miss_rate(successes, max_rewards),
        forward_latency_p50_ms=fwd_p50,
        forward_latency_p95_ms=fwd_p95,
        amortized_step_latency_ms=amortized_ms,
        mean_boundary_jump=mean_jump,
        p95_boundary_jump=p95_jump,
        eval_wall_s=time.perf_counter() - t_wall_start,
        gif_paths=gif_paths,
        provenance=_collect_provenance(device),
        episodes=episodes,
    )

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return result
