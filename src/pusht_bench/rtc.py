"""Inference-time Real-Time Chunking (RTC) for frozen epsilon-prediction Diffusion Policies.

Implements soft-masked PiGDM (Pseudoinverse-Guided Diffusion Models; Song et al., ICLR 2023)
prefix guidance for DDIM epsilon-prediction Diffusion Policies following Real-Time Chunking
(Black, Galliker & Levine, NeurIPS 2025, arXiv:2506.07339), alongside synchronous delayed,
asynchronous unguided stitching, and hard RePaint prefix-replacement ablations.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE
from torch import Tensor, nn

from pusht_bench.schemas import ExecutionMode, RtcSchedule

_EPS_VARIANCE = 1e-8


@dataclass(frozen=True)
class RTCStepMeta:
    """Per-step execution metadata returned by DiffusionRTCController.step()."""

    step_index: int
    did_infer: bool
    did_switch: bool
    active_origin_t: int


def compute_boundary_jump(prev_action: np.ndarray, new_action: np.ndarray) -> float:
    """Compute Euclidean L2 action discontinuity ||a_new[0] - a_prev[last]||_2."""
    diff = np.asarray(new_action, dtype=np.float64) - np.asarray(prev_action, dtype=np.float64)
    return float(np.linalg.norm(diff))


def compute_prefix_weights(
    *,
    horizon: int,
    start: int,
    inference_delay: int,
    overlap_len: int,
    schedule: RtcSchedule = "exp",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Construct the RTC soft prefix mask W of shape (horizon,).

    Layout for a Diffusion Policy chunk with `start = n_obs_steps - 1`:
    - `W[:start] == 0.0` (past steps before the conditioning observation are never constrained)
    - `W[start : start + d] == 1.0` (committed prefix executed while the new chunk computes)
    - `W[start + d : start + overlap_len]` decays monotonically according to `schedule`:
      * `"exp"`:   c_i * (exp(c_i) - 1) / (e - 1), matching Black et al. (2025) Eq. 5
      * `"linear"`: c_i
      * `"zeros"`:  0.0 (hard prefix mask only)
      where `c_i = linspace(1, 0, m + 2)[1:-1]` over `m = overlap_len - d` blend steps.
    - `W[start + overlap_len :] == 0.0` (fresh generation beyond leftover tail)
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not (0 <= start < horizon):
        raise ValueError(f"start ({start}) must be in [0, {horizon - 1}]")
    if inference_delay < 0:
        raise ValueError(f"inference_delay must be >= 0, got {inference_delay}")
    if overlap_len < 0:
        raise ValueError(f"overlap_len must be >= 0, got {overlap_len}")
    if schedule not in {"exp", "linear", "zeros"}:
        raise ValueError(f"Unsupported prefix schedule: {schedule!r}")

    weights = torch.zeros(horizon, device=device, dtype=dtype)
    clamped_overlap = min(overlap_len, horizon - start)
    if clamped_overlap == 0:
        return weights

    frozen_end = min(start + inference_delay, start + clamped_overlap)
    if frozen_end > start:
        weights[start:frozen_end] = 1.0

    decay_end = start + clamped_overlap
    decay_len = decay_end - frozen_end
    if decay_len > 0 and schedule != "zeros":
        c = torch.linspace(1.0, 0.0, decay_len + 2, device=device, dtype=dtype)[1:-1]
        if schedule == "linear":
            weights[frozen_end:decay_end] = c
        elif schedule == "exp":
            weights[frozen_end:decay_end] = c * torch.expm1(c) / (math.e - 1.0)

    return weights


def pigdm_guidance_weight(alpha_bar: float, max_guidance_weight: float) -> float:
    """Compute clipped VP-diffusion score-to-epsilon PiGDM guidance weight.

    Under VP forward diffusion x_t = sqrt(alpha_bar) * x_0 + sqrt(1 - alpha_bar) * eps:
    - Posterior variance r_t^2 = 1 - alpha_bar
    - Conditional score term:  grad log p_t(y | x_t) = (1 / r_t^2) * g
    - Score-to-epsilon map:    eps_guided = eps_theta - sqrt(1 - alpha_bar) * grad log p_t(y | x_t)
                                          = eps_theta - (1 / sqrt(1 - alpha_bar)) * g
    - Clipped by max_guidance_weight (beta) to prevent late-step divergence as alpha_bar -> 1.
    """
    if max_guidance_weight <= 0.0:
        return 0.0
    one_minus_ab = max(1.0 - float(alpha_bar), _EPS_VARIANCE)
    raw_weight = 1.0 / math.sqrt(one_minus_ab)
    return min(float(max_guidance_weight), raw_weight)


def sample_guided_ddim(
    *,
    unet: nn.Module,
    scheduler: Any,
    num_inference_steps: int,
    shape: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype,
    global_cond: Tensor | None,
    mode: ExecutionMode,
    prev_chunk_aligned: Tensor | None = None,
    prefix_weights: Tensor | None = None,
    frozen_start: int = 0,
    frozen_len: int = 0,
    max_guidance_weight: float = 2.5,
    noise: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Run DDIM sampling with optional PiGDM VJP guidance or hard RePaint prefix replacement."""
    scheduler.set_timesteps(num_inference_steps)

    sample = (
        noise.to(device=device, dtype=dtype)
        if noise is not None
        else torch.randn(shape, device=device, dtype=dtype, generator=generator)
    )

    if prev_chunk_aligned is not None:
        prev_chunk_aligned = prev_chunk_aligned.to(device=device, dtype=dtype).detach()

    w_3d: Tensor | None = None
    if prefix_weights is not None:
        w = prefix_weights.to(device=device, dtype=dtype).detach()
        if w.ndim == 1:
            w_3d = w.view(1, -1, 1)
        elif w.ndim == 2:
            w_3d = w.unsqueeze(-1)
        else:
            w_3d = w

    do_pigdm = (
        mode == "async_rtc"
        and prev_chunk_aligned is not None
        and w_3d is not None
        and max_guidance_weight > 0.0
        and float(w_3d.abs().sum()) > 0.0
    )
    do_repaint = mode == "async_repaint" and prev_chunk_aligned is not None and frozen_len > 0

    pred_type = str(getattr(scheduler.config, "prediction_type", "epsilon"))
    if do_pigdm and pred_type != "epsilon":
        raise ValueError(
            f"PiGDM DDIM guidance currently supports prediction_type='epsilon', got {pred_type!r}."
        )

    clip_sample = bool(getattr(scheduler.config, "clip_sample", True))
    clip_range = float(getattr(scheduler.config, "clip_sample_range", 1.0))
    num_train_timesteps = int(scheduler.config.num_train_timesteps)
    step_ratio = num_train_timesteps // num_inference_steps
    cond = global_cond.detach() if global_cond is not None else None

    for t in scheduler.timesteps:
        ti = int(t)
        t_batch = torch.full((shape[0],), ti, dtype=torch.long, device=device)

        if do_pigdm:
            assert prev_chunk_aligned is not None
            assert w_3d is not None
            alpha_bar = scheduler.alphas_cumprod[ti].to(device=device, dtype=dtype)
            sqrt_ab = alpha_bar.sqrt()
            sqrt_1m_ab = (1.0 - alpha_bar).sqrt()

            # Enable autograd on x_in BEFORE calling unet so the VJP flows through the U-Net.
            with torch.enable_grad():
                x_in = sample.detach().requires_grad_(True)
                eps_pred = unet(x_in, t_batch, global_cond=cond)
                x0_hat = (x_in - sqrt_1m_ab * eps_pred) / sqrt_ab
                if clip_sample:
                    x0_hat = x0_hat.clamp(-clip_range, clip_range)
                err = (prev_chunk_aligned - x0_hat) * w_3d
                grad = torch.autograd.grad(
                    x0_hat, x_in, grad_outputs=err.detach(), retain_graph=False
                )[0]

            w_t = pigdm_guidance_weight(float(alpha_bar.item()), max_guidance_weight)
            eps_guided = eps_pred.detach() - w_t * grad.detach()
            with torch.no_grad():
                sample = scheduler.step(
                    eps_guided, t, sample.detach(), generator=generator
                ).prev_sample
        else:
            with torch.no_grad():
                eps_pred = unet(sample, t_batch, global_cond=cond)
                sample = scheduler.step(eps_pred, t, sample, generator=generator).prev_sample

                if do_repaint:
                    assert prev_chunk_aligned is not None
                    prev_t = ti - step_ratio
                    target_slice = prev_chunk_aligned[
                        :, frozen_start : frozen_start + frozen_len, :
                    ]
                    if prev_t >= 0:
                        ab_prev = scheduler.alphas_cumprod[prev_t].to(device=device, dtype=dtype)
                        eps_rep = torch.randn(
                            target_slice.shape,
                            device=device,
                            dtype=dtype,
                            generator=generator,
                        )
                        known_prev = (
                            ab_prev.sqrt() * target_slice + (1.0 - ab_prev).sqrt() * eps_rep
                        )
                        sample[:, frozen_start : frozen_start + frozen_len, :] = known_prev
                    else:
                        sample[:, frozen_start : frozen_start + frozen_len, :] = target_slice

    return sample.detach()


def _clone_obs_dict(obs: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.detach().clone() if isinstance(v, Tensor) else v) for k, v in obs.items()}


class DiffusionRTCController:
    """Stateful closed-loop execution controller for frozen DiffusionPolicy under delay d.

    Supports four execution paradigms on the exact same frozen checkpoint:
    - `sync`:          Synchronous chunk execution (with optional d-step observation lag matching
                       Slice 5 `obs_delay=d, delay_mode="both"`).
    - `async_naive`:   Asynchronous background inference launched at `t_switch - d`, dropping the
                       first `d` elapsed prefix actions on switch, without prefix guidance.
    - `async_repaint`: Asynchronous execution with hard RePaint prefix replacement on
                       `[start : start + d]` during DDIM denoising.
    - `async_rtc`:     Full Real-Time Chunking with soft-masked PiGDM VJP guidance across the
                       committed prefix `[start : start + d]` and decaying tail overlap.
    """

    def __init__(
        self,
        policy: Any,
        *,
        mode: ExecutionMode = "async_rtc",
        inference_delay: int = 0,
        execution_horizon: int | None = None,
        max_guidance_weight: float = 2.5,
        prefix_schedule: RtcSchedule = "exp",
        _chunk_sampler_override: Callable[..., Tensor] | None = None,
    ) -> None:
        self.policy = policy
        self.config = policy.config
        self.diffusion = policy.diffusion
        self.mode: ExecutionMode = mode
        self.inference_delay = int(inference_delay)
        self.horizon = int(self.config.horizon)
        self.n_obs_steps = int(self.config.n_obs_steps)
        self.start = self.n_obs_steps - 1
        self.execution_horizon = (
            int(execution_horizon)
            if execution_horizon is not None
            else int(self.config.n_action_steps)
        )
        self.max_guidance_weight = float(max_guidance_weight)
        self.prefix_schedule: RtcSchedule = prefix_schedule
        self._chunk_sampler_override = _chunk_sampler_override

        if self.inference_delay < 0:
            raise ValueError(f"inference_delay must be >= 0, got {self.inference_delay}")
        if self.execution_horizon < 1:
            raise ValueError(f"execution_horizon must be >= 1, got {self.execution_horizon}")

        if self.mode != "sync":
            if self.inference_delay > self.execution_horizon:
                raise ValueError(
                    f"inference_delay ({self.inference_delay}) cannot exceed "
                    f"execution_horizon ({self.execution_horizon}) in async mode."
                )
            if self.start + self.execution_horizon + self.inference_delay > self.horizon:
                raise ValueError(
                    f"start ({self.start}) + execution_horizon ({self.execution_horizon}) + "
                    f"inference_delay ({self.inference_delay}) exceeds horizon ({self.horizon})."
                )
            sched_name = type(self.diffusion.noise_scheduler).__name__
            if self.mode in {"async_rtc", "async_repaint"} and sched_name != "DDIMScheduler":
                raise ValueError(
                    f"Execution mode {self.mode!r} requires DDIMScheduler, got {sched_name}."
                )
        elif self.start + self.execution_horizon > self.horizon:
            raise ValueError(
                f"start ({self.start}) + execution_horizon ({self.execution_horizon}) "
                f"exceeds horizon ({self.horizon})."
            )

        self._obs_queues: dict[str, deque[Tensor]] = {}
        self._sync_delay_buffer: deque[dict[str, Tensor]] = deque(maxlen=self.inference_delay + 1)
        self._step_index: int = 0
        self._active_chunk: Tensor | None = None
        self._active_origin_t: int = 0
        self._pending_chunk: Tensor | None = None
        self._pending_origin_t: int = 0
        self._next_switch_t: int = 0
        self._next_launch_t: int = 0
        self.n_chunk_switches: int = 0

        self.reset()

    def reset(self) -> None:
        """Flush all observation queues, delay buffers, and async chunk state."""
        self._obs_queues = {
            OBS_STATE: deque(maxlen=self.n_obs_steps),
        }
        if self.config.image_features:
            self._obs_queues[OBS_IMAGES] = deque(maxlen=self.n_obs_steps)
        if self.config.env_state_feature:
            self._obs_queues[OBS_ENV_STATE] = deque(maxlen=self.n_obs_steps)

        self._sync_delay_buffer = deque(maxlen=self.inference_delay + 1)
        self._step_index = 0
        self._active_chunk = None
        self._active_origin_t = 0
        self._pending_chunk = None
        self._pending_origin_t = 0
        self._next_switch_t = 0
        self._next_launch_t = 0
        self.n_chunk_switches = 0

    def _prepare_obs_batch(self, raw_batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Stack images into OBS_IMAGES matching DiffusionPolicy.select_action semantics."""
        batch = {k: v for k, v in raw_batch.items() if k != ACTION}
        if self.config.image_features:
            batch[OBS_IMAGES] = torch.stack(
                [batch[key] for key in self.config.image_features], dim=-4
            )
        return batch

    def _push_obs_to_queues(self, obs_batch: dict[str, Tensor]) -> None:
        """Push observation tensors into n_obs_steps queues (repeating first step to fill)."""
        for key, queue in self._obs_queues.items():
            if key not in obs_batch:
                continue
            val = obs_batch[key]
            if len(queue) == 0:
                for _ in range(self.n_obs_steps):
                    queue.append(val)
            else:
                queue.append(val)

    def _stacked_obs_batch(self) -> dict[str, Tensor]:
        return {k: torch.stack(list(q), dim=1) for k, q in self._obs_queues.items()}

    def _sample_chunk(self, prev_leftover: Tensor | None) -> Tensor:
        """Generate a full (B, horizon, action_dim) action chunk from current obs queues."""
        stacked = self._stacked_obs_batch()
        with torch.no_grad():
            global_cond = self.diffusion._prepare_global_conditioning(stacked)

        if self._chunk_sampler_override is not None:
            return self._chunk_sampler_override(
                global_cond=global_cond,
                prev_leftover=prev_leftover,
            )

        batch_size = int(stacked[OBS_STATE].shape[0])
        action_dim = int(self.config.action_feature.shape[0])
        first_param = next(self.diffusion.parameters())
        device = first_param.device
        dtype = first_param.dtype

        prev_aligned: Tensor | None = None
        weights: Tensor | None = None
        frozen_len = 0

        if prev_leftover is not None and self.mode in {"async_rtc", "async_repaint"}:
            overlap_len = min(int(prev_leftover.shape[1]), self.horizon - self.start)
            if overlap_len > 0:
                prev_aligned = torch.zeros(
                    (batch_size, self.horizon, action_dim), device=device, dtype=dtype
                )
                prev_aligned[:, self.start : self.start + overlap_len, :] = prev_leftover[
                    :, :overlap_len, :
                ].to(device=device, dtype=dtype)
                weights = compute_prefix_weights(
                    horizon=self.horizon,
                    start=self.start,
                    inference_delay=self.inference_delay,
                    overlap_len=overlap_len,
                    schedule=self.prefix_schedule,
                    device=device,
                    dtype=dtype,
                )
                frozen_len = min(self.inference_delay, overlap_len)

        return sample_guided_ddim(
            unet=self.diffusion.unet,
            scheduler=self.diffusion.noise_scheduler,
            num_inference_steps=int(self.diffusion.num_inference_steps),
            shape=(batch_size, self.horizon, action_dim),
            device=device,
            dtype=dtype,
            global_cond=global_cond,
            mode=self.mode,
            prev_chunk_aligned=prev_aligned,
            prefix_weights=weights,
            frozen_start=self.start,
            frozen_len=frozen_len,
            max_guidance_weight=self.max_guidance_weight,
        )

    def step(self, obs_batch: dict[str, Tensor]) -> tuple[Tensor, RTCStepMeta]:
        """Advance the controller by one environment timestep and return (action, meta)."""
        t = self._step_index
        prepared = self._prepare_obs_batch(obs_batch)
        did_infer = False
        did_switch = False

        if self.mode == "sync":
            if self.inference_delay > 0:
                if len(self._sync_delay_buffer) == 0:
                    for _ in range(self.inference_delay + 1):
                        self._sync_delay_buffer.append(_clone_obs_dict(prepared))
                else:
                    self._sync_delay_buffer.append(_clone_obs_dict(prepared))
                delivered = self._sync_delay_buffer[0]
            else:
                delivered = prepared

            self._push_obs_to_queues(delivered)

            if self._active_chunk is None or t >= self._next_switch_t:
                if self._active_chunk is not None:
                    did_switch = True
                    self.n_chunk_switches += 1
                self._active_chunk = self._sample_chunk(prev_leftover=None)
                self._active_origin_t = t
                self._next_switch_t = t + self.execution_horizon
                did_infer = True

            idx = self.start + (t - self._active_origin_t)
            action = self._active_chunk[:, idx]
            meta = RTCStepMeta(
                step_index=t,
                did_infer=did_infer,
                did_switch=did_switch,
                active_origin_t=self._active_origin_t,
            )
            self._step_index += 1
            return action, meta

        # Asynchronous execution modes: async_naive, async_repaint, async_rtc
        self._push_obs_to_queues(prepared)

        if self._active_chunk is None:
            # Initial chunk at t=0 (unguided: no previous chunk exists yet).
            self._active_chunk = self._sample_chunk(prev_leftover=None)
            self._active_origin_t = t
            self._next_switch_t = t + self.execution_horizon
            self._next_launch_t = self._next_switch_t - self.inference_delay
            did_infer = True
        else:
            if t == self._next_launch_t:
                offset = self.start + (t - self._active_origin_t)
                prev_leftover = self._active_chunk[:, offset:]
                self._pending_chunk = self._sample_chunk(prev_leftover=prev_leftover)
                self._pending_origin_t = t
                did_infer = True

            if t == self._next_switch_t:
                if self._pending_chunk is None:
                    raise RuntimeError(
                        f"Expected pending chunk ready at switch step t={t}, found None."
                    )
                self._active_chunk = self._pending_chunk
                self._active_origin_t = self._pending_origin_t
                self._pending_chunk = None
                self._next_switch_t = t + self.execution_horizon
                self._next_launch_t = self._next_switch_t - self.inference_delay
                did_switch = True
                self.n_chunk_switches += 1

        idx = self.start + (t - self._active_origin_t)
        action = self._active_chunk[:, idx]
        meta = RTCStepMeta(
            step_index=t,
            did_infer=did_infer,
            did_switch=did_switch,
            active_origin_t=self._active_origin_t,
        )
        self._step_index += 1
        return action, meta
