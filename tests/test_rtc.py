"""Unit and mathematical boundary tests for Slice 7 Real-Time Chunking (RTC)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from lerobot.utils.constants import OBS_STATE
from torch import Tensor, nn

from pusht_bench.rtc import (
    DiffusionRTCController,
    compute_boundary_jump,
    compute_prefix_weights,
    pigdm_guidance_weight,
    sample_guided_ddim,
)
from pusht_bench.schemas import EvalResult


class _CoupledConvDenoiser(nn.Module):
    """Tiny deterministic 1D-conv epsilon denoiser with temporal coupling across timesteps."""

    def __init__(self, action_dim: int = 2) -> None:
        super().__init__()
        self.conv = nn.Conv1d(action_dim, action_dim, kernel_size=5, padding=2, bias=False)
        with torch.no_grad():
            # Symmetric smoothing kernel so gradients propagate across +/-2 timesteps.
            weight = torch.zeros(action_dim, action_dim, 5)
            for c in range(action_dim):
                weight[c, c] = torch.tensor([0.08, 0.16, 0.32, 0.16, 0.08])
            self.conv.weight.copy_(weight)

    def forward(self, x: Tensor, timestep: Tensor, global_cond: Tensor | None = None) -> Tensor:
        del timestep, global_cond
        # x: (B, T, A) -> (B, A, T) -> (B, T, A)
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class _DummyDiffusionConfig:
    """Minimal config stub matching DiffusionPolicy.config fields read by DiffusionRTCController."""

    def __init__(
        self,
        *,
        horizon: int = 16,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        clip_sample: bool = True,
        clip_sample_range: float = 1.0,
        prediction_type: str = "epsilon",
    ) -> None:
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.clip_sample = clip_sample
        self.clip_sample_range = clip_sample_range
        self.prediction_type = prediction_type
        self.image_features: dict[str, Any] = {"observation.image": object()}
        self.env_state_feature: Any = None
        self.action_feature = type("Feat", (), {"shape": (2,)})()


class _TimestampMockDiffusionModel(nn.Module):
    """Deterministic mock DiffusionModel encoding (chunk_id, target_timestep) into actions."""

    def __init__(self, config: _DummyDiffusionConfig) -> None:
        super().__init__()
        self.config = config
        self.unet = _CoupledConvDenoiser(action_dim=2)
        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=config.clip_sample,
            clip_sample_range=config.clip_sample_range,
            prediction_type=config.prediction_type,
        )
        self.num_inference_steps = 10
        self.calls: list[dict[str, Any]] = []

    def _prepare_global_conditioning(self, batch: dict[str, Tensor]) -> Tensor:
        # Encode the latest observed timestep from OBS_STATE[:, -1, 0].
        return batch[OBS_STATE].flatten(start_dim=1)


class _TimestampMockPolicy:
    """Mock DiffusionPolicy stub compatible with DiffusionRTCController."""

    def __init__(self, config: _DummyDiffusionConfig) -> None:
        self.config = config
        self.diffusion = _TimestampMockDiffusionModel(config)

    def reset(self) -> None:
        pass


@pytest.mark.parametrize("delay", [1, 2, 3])
@pytest.mark.parametrize("overlap_len", [7, 9])
def test_prefix_weight_schedules_exact_bounds_and_monotonicity(
    delay: int, overlap_len: int
) -> None:
    """Verify W[0]==0, W[start:start+d]==1, monotonic decay on overlap, and 0 beyond leftover."""
    horizon = 16
    start = 1

    w_exp = compute_prefix_weights(
        horizon=horizon,
        start=start,
        inference_delay=delay,
        overlap_len=overlap_len,
        schedule="exp",
    )
    w_lin = compute_prefix_weights(
        horizon=horizon,
        start=start,
        inference_delay=delay,
        overlap_len=overlap_len,
        schedule="linear",
    )
    w_zero = compute_prefix_weights(
        horizon=horizon,
        start=start,
        inference_delay=delay,
        overlap_len=overlap_len,
        schedule="zeros",
    )

    for w in (w_exp, w_lin, w_zero):
        assert w.shape == (horizon,)
        # Past step index 0 must never be constrained.
        assert float(w[0]) == 0.0
        # Frozen committed prefix [start : start + d] must be exactly 1.0.
        assert torch.allclose(w[start : start + delay], torch.ones(delay))
        # Tail beyond leftover length must be strictly 0.0.
        assert torch.allclose(
            w[start + overlap_len :], torch.zeros(horizon - (start + overlap_len))
        )

    # Zeros schedule sets soft-blend region strictly to 0.
    decay_slice = slice(start + delay, start + overlap_len)
    assert torch.allclose(w_zero[decay_slice], torch.zeros(overlap_len - delay))

    # Linear and exponential schedules decay strictly monotonically inside (0, 1).
    exp_decay = w_exp[decay_slice]
    lin_decay = w_lin[decay_slice]
    assert torch.all((exp_decay > 0.0) & (exp_decay < 1.0))
    assert torch.all((lin_decay > 0.0) & (lin_decay < 1.0))
    assert torch.all(exp_decay[:-1] > exp_decay[1:])
    assert torch.all(lin_decay[:-1] > lin_decay[1:])
    # Exponential RTC curve is convex below linear: c * (e^c - 1) / (e - 1) < c for c in (0, 1).
    assert torch.all(exp_decay < lin_decay)
    # Spot-check exact RTC Eq. 5 formula on first decay element.
    m = overlap_len - delay
    c0 = m / (m + 1)
    expected_w0 = c0 * math.expm1(c0) / (math.e - 1.0)
    assert math.isclose(float(exp_decay[0]), expected_w0, rel_tol=1e-6)


def test_pigdm_autograd_vjp_propagates_through_unet_and_zero_guidance_matches_ddim() -> None:
    """Verify x_t.requires_grad_ before U-Net yields non-zero future VJP & zero guidance parity."""
    unet = _CoupledConvDenoiser(action_dim=2)
    sched = DDIMScheduler(
        num_train_timesteps=100,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        clip_sample_range=1.0,
        prediction_type="epsilon",
    )

    torch.manual_seed(7)
    z0 = torch.randn(1, 16, 2)
    target = torch.full((1, 16, 2), 0.65)
    weights = compute_prefix_weights(
        horizon=16, start=1, inference_delay=2, overlap_len=7, schedule="exp"
    )

    # 1. Verify single-step VJP propagates through the conv U-Net into zero-weight future indices.
    sched.set_timesteps(10)
    t_mid = int(sched.timesteps[5])
    ab = sched.alphas_cumprod[t_mid]
    sqrt_ab = ab.sqrt()
    sqrt_1m_ab = (1.0 - ab).sqrt()

    with torch.enable_grad():
        x_in = z0.clone().detach().requires_grad_(True)
        eps = unet(x_in, torch.full((1,), t_mid, dtype=torch.long), global_cond=None)
        x0_hat = ((x_in - sqrt_1m_ab * eps) / sqrt_ab).clamp(-1.0, 1.0)
        err = (target - x0_hat) * weights.view(1, -1, 1)
        grad_true = torch.autograd.grad(x0_hat, x_in, grad_outputs=err.detach())[0]

    # Compare against the detached-U-Net bug (calling unet BEFORE requires_grad_(True)).
    with torch.enable_grad():
        x_bug = z0.clone().detach()
        eps_detached = unet(x_bug, torch.full((1,), t_mid, dtype=torch.long), global_cond=None)
        x_bug.requires_grad_(True)
        x0_bug = ((x_bug - sqrt_1m_ab * eps_detached) / sqrt_ab).clamp(-1.0, 1.0)
        err_bug = (target - x0_bug) * weights.view(1, -1, 1)
        grad_bug = torch.autograd.grad(x0_bug, x_bug, grad_outputs=err_bug.detach())[0]

    # True VJP must propagate non-zero gradients into index 8 (where weights[8] == 0.0)!
    assert float(weights[8]) == 0.0
    assert float(grad_true[:, 8].abs().sum()) > 1e-4
    # Detached-U-Net bug has strictly zero gradient at index 8.
    assert float(grad_bug[:, 8].abs().sum()) == 0.0
    assert not torch.allclose(grad_true, grad_bug)

    # 2. Zero guidance (prev_chunk=None OR max_guidance_weight=0) must be bit-identical to unguided.
    out_none = sample_guided_ddim(
        unet=unet,
        scheduler=sched,
        num_inference_steps=10,
        shape=(1, 16, 2),
        device=torch.device("cpu"),
        dtype=torch.float32,
        global_cond=None,
        noise=z0.clone(),
        mode="async_rtc",
        prev_chunk_aligned=None,
        prefix_weights=None,
        max_guidance_weight=5.0,
    )
    out_zero_beta = sample_guided_ddim(
        unet=unet,
        scheduler=sched,
        num_inference_steps=10,
        shape=(1, 16, 2),
        device=torch.device("cpu"),
        dtype=torch.float32,
        global_cond=None,
        noise=z0.clone(),
        mode="async_rtc",
        prev_chunk_aligned=target,
        prefix_weights=weights,
        max_guidance_weight=0.0,
    )
    out_naive = sample_guided_ddim(
        unet=unet,
        scheduler=sched,
        num_inference_steps=10,
        shape=(1, 16, 2),
        device=torch.device("cpu"),
        dtype=torch.float32,
        global_cond=None,
        noise=z0.clone(),
        mode="async_naive",
        prev_chunk_aligned=target,
        prefix_weights=weights,
        max_guidance_weight=5.0,
    )
    assert torch.equal(out_none, out_zero_beta)
    assert torch.equal(out_none, out_naive)

    # 3. Guided PiGDM RTC must strictly pull frozen prefix closer to target than unguided.
    out_rtc = sample_guided_ddim(
        unet=unet,
        scheduler=sched,
        num_inference_steps=10,
        shape=(1, 16, 2),
        device=torch.device("cpu"),
        dtype=torch.float32,
        global_cond=None,
        noise=z0.clone(),
        mode="async_rtc",
        prev_chunk_aligned=target,
        prefix_weights=weights,
        max_guidance_weight=5.0,
    )
    err_uncond = float((out_naive[:, 1:3] - target[:, 1:3]).norm())
    err_rtc = float((out_rtc[:, 1:3] - target[:, 1:3]).norm())
    assert err_rtc < err_uncond

    # 4. Hard RePaint must match target on frozen prefix [start : start + d] after final step.
    out_repaint = sample_guided_ddim(
        unet=unet,
        scheduler=sched,
        num_inference_steps=10,
        shape=(1, 16, 2),
        device=torch.device("cpu"),
        dtype=torch.float32,
        global_cond=None,
        noise=z0.clone(),
        mode="async_repaint",
        prev_chunk_aligned=target,
        prefix_weights=weights,
        frozen_start=1,
        frozen_len=2,
        max_guidance_weight=5.0,
    )
    assert torch.allclose(out_repaint[:, 1:3], target[:, 1:3], atol=1e-6)

    # 5. Verify pigdm_guidance_weight clips cleanly at beta near t -> 0.
    assert math.isclose(pigdm_guidance_weight(alpha_bar=0.9999, max_guidance_weight=2.5), 2.5)
    assert math.isclose(
        pigdm_guidance_weight(alpha_bar=0.0, max_guidance_weight=2.5), 1.0, rel_tol=1e-6
    )
    assert pigdm_guidance_weight(alpha_bar=0.5, max_guidance_weight=0.0) == 0.0


@pytest.mark.parametrize("delay", [1, 2, 3])
def test_async_delay_state_machine_timeline_alignment_and_reset(delay: int) -> None:
    """Verify exact chunk launch, committed execution, switch timing, drop-d, and reset flush."""
    s = 8
    cfg = _DummyDiffusionConfig(horizon=16, n_obs_steps=2, n_action_steps=s)
    policy = _TimestampMockPolicy(cfg)

    launch_log: list[dict[str, Any]] = []

    def _mock_sampler(
        *,
        global_cond: Tensor,
        prev_leftover: Tensor | None,
    ) -> Tensor:
        # global_cond encodes [state_{t-1,0}, state_{t-1,1}, state_{t,0}, state_{t,1}]
        obs_t_prev = int(round(float(global_cond[0, 0])))
        obs_t_curr = int(round(float(global_cond[0, 2])))
        chunk_id = len(launch_log)
        launch_log.append(
            {
                "chunk_id": chunk_id,
                "obs_t_prev": obs_t_prev,
                "obs_t_curr": obs_t_curr,
                "leftover_len": None if prev_leftover is None else int(prev_leftover.shape[1]),
                "leftover_first_t": (
                    None if prev_leftover is None else int(round(float(prev_leftover[0, 0, 1])))
                ),
            }
        )
        # Produce chunk covering timesteps [obs_t_curr - 1 .. obs_t_curr + 14]
        # dim 0 = chunk_id, dim 1 = target environment timestep
        timesteps = torch.arange(obs_t_curr - 1, obs_t_curr - 1 + cfg.horizon, dtype=torch.float32)
        chunk = torch.zeros(1, cfg.horizon, 2, dtype=torch.float32)
        chunk[0, :, 0] = float(chunk_id)
        chunk[0, :, 1] = timesteps
        return chunk

    controller = DiffusionRTCController(
        policy=policy,  # type: ignore[arg-type]
        mode="async_rtc",
        inference_delay=delay,
        execution_horizon=s,
        max_guidance_weight=2.5,
        prefix_schedule="exp",
        _chunk_sampler_override=_mock_sampler,
    )

    def _run_short_episode(total_steps: int) -> list[tuple[int, int]]:
        controller.reset()
        launch_log.clear()
        executed: list[tuple[int, int]] = []
        for t in range(total_steps):
            obs = {
                OBS_STATE: torch.tensor([[float(t), float(t)]], dtype=torch.float32),
                "observation.image": torch.zeros(1, 3, 4, 4, dtype=torch.float32),
            }
            act, _ = controller.step(obs)
            executed.append((int(round(float(act[0, 0]))), int(round(float(act[0, 1])))))
        return executed

    executed_ep1 = _run_short_episode(26)

    # Every single step t in [0..25] must receive an action time-aligned to exact timestep t!
    for t, (chunk_id, target_t) in enumerate(executed_ep1):
        expected_chunk_id = t // s
        assert chunk_id == expected_chunk_id, (
            f"At t={t}, expected chunk {expected_chunk_id}, got {chunk_id}"
        )
        assert target_t == t, f"Off-by-one shift at t={t}: executed action meant for t={target_t}"

    # Verify chunk launch observations and leftover lengths:
    # Chunk 0: launched at t=0 with [o_0, o_0], no leftover.
    assert launch_log[0] == {
        "chunk_id": 0,
        "obs_t_prev": 0,
        "obs_t_curr": 0,
        "leftover_len": None,
        "leftover_first_t": None,
    }
    # Chunk 1: launched at t = s - d with [o_{s-d-1}, o_{s-d}], leftover len = 7 + d from s - d.
    assert launch_log[1] == {
        "chunk_id": 1,
        "obs_t_prev": s - delay - 1,
        "obs_t_curr": s - delay,
        "leftover_len": (cfg.horizon - 1) - (s - delay),
        "leftover_first_t": s - delay,
    }
    # Chunk 2: launched at t = 2s - d with [o_{2s-d-1}, o_{2s-d}], leftover len = 7 from 2s - d.
    assert launch_log[2] == {
        "chunk_id": 2,
        "obs_t_prev": 2 * s - delay - 1,
        "obs_t_curr": 2 * s - delay,
        "leftover_len": cfg.horizon - 1 - s,
        "leftover_first_t": 2 * s - delay,
    }

    # Episode 2 after reset() must be bit-identical (zero state leakage across episodes).
    executed_ep2 = _run_short_episode(26)
    assert executed_ep2 == executed_ep1
    assert controller.n_chunk_switches == 3  # switches at t=8, 16, 24


def test_boundary_jump_metric_and_existing_results_backwards_compatibility() -> None:
    """Verify exact L2 jump calculation and backwards compatibility with all Slice 1-6 JSONs."""
    a_prev = np.array([100.0, 200.0], dtype=np.float32)
    a_new = np.array([103.0, 204.0], dtype=np.float32)
    assert math.isclose(compute_boundary_jump(a_prev, a_new), 5.0, rel_tol=1e-6)

    # All committed results/*.json from Slices 2-6 must still validate cleanly with defaults.
    results_dir = Path("results")
    json_files = [p for p in sorted(results_dir.glob("*.json")) if p.name != "report_summary.json"]
    assert len(json_files) >= 24
    for path in json_files:
        parsed = EvalResult.model_validate_json(path.read_text(encoding="utf-8"))
        assert parsed.execution_mode in {"sync", "async_naive", "async_repaint", "async_rtc"}
        assert parsed.inference_delay >= 0


@pytest.mark.gpu
def test_rtc_pigdm_deterministic_gpu_integration() -> None:
    """Verify frozen Diffusion EMA checkpoint runs deterministically under async_rtc on GPU."""
    from pusht_bench.eval_harness import evaluate_policy

    ckpt = Path("outputs/diffusion_pusht/checkpoints/050000/pretrained_model_ema")
    if not ckpt.is_dir() or not torch.cuda.is_available():
        pytest.skip("Diffusion EMA checkpoint or CUDA GPU unavailable.")

    run_a = evaluate_policy(
        ckpt,
        run_id="tmp_gpu_rtc_a",
        seeds=[0, 1],
        device="cuda",
        noise_scheduler="ddim",
        num_inference_steps=20,
        execution_mode="async_rtc",
        inference_delay=2,
        rtc_guidance_weight=1.0,
        rtc_schedule="exp",
        max_episode_steps=40,
        save_gifs=False,
    )
    run_b = evaluate_policy(
        ckpt,
        run_id="tmp_gpu_rtc_b",
        seeds=[0, 1],
        device="cuda",
        noise_scheduler="ddim",
        num_inference_steps=20,
        execution_mode="async_rtc",
        inference_delay=2,
        rtc_guidance_weight=1.0,
        rtc_schedule="exp",
        max_episode_steps=40,
        save_gifs=False,
    )

    assert run_a.execution_mode == "async_rtc"
    assert run_a.inference_delay == 2
    assert run_a.rtc_guidance_weight == 1.0
    assert run_a.rtc_schedule == "exp"
    assert run_a.mean_boundary_jump is not None and run_a.mean_boundary_jump >= 0.0
    assert run_a.p95_boundary_jump is not None and run_a.p95_boundary_jump >= 0.0
    for ep_a, ep_b in zip(run_a.episodes, run_b.episodes, strict=True):
        # Allow tiny (~1e-5) tolerance for cuDNN Conv1d backward atomicAdd reduction order.
        assert ep_a.max_reward == pytest.approx(ep_b.max_reward, abs=1e-4)
        assert ep_a.sum_reward == pytest.approx(ep_b.sum_reward, abs=1e-3)
        assert ep_a.mean_boundary_jump == pytest.approx(ep_b.mean_boundary_jump, abs=1e-2)
