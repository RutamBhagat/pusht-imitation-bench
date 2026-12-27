"""Unit and boundary tests for Slice 5 closed-loop deployment perturbations."""

from __future__ import annotations

from typing import Any

import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
import pytest

from pusht_bench.perturbations import PerturbedPushTWrapper, render_comparison_frame
from pusht_bench.schemas import PerturbationConfig


def _make_raw_env() -> gym.Env:
    return gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        visualization_width=384,
        visualization_height=384,
        max_episode_steps=300,
    )


def _deterministic_actions(n_steps: int) -> list[np.ndarray]:
    """Generate distinct in-bounds PushT actions that move the agent visibly every step."""
    actions: list[np.ndarray] = []
    for i in range(n_steps):
        x = 120.0 + 25.0 * i
        y = 140.0 + 18.0 * i
        actions.append(np.array([min(x, 480.0), min(y, 480.0)], dtype=np.float32))
    return actions


def test_zero_perturbation_is_bit_identical_to_raw_gym_pusht() -> None:
    """Zero perturbation matches raw gym-pusht pixels and agent_pos bit-for-bit."""
    raw_env = _make_raw_env()
    wrapped_env = PerturbedPushTWrapper(_make_raw_env(), PerturbationConfig())
    actions = _deterministic_actions(10)

    try:
        raw_obs, raw_info = raw_env.reset(seed=7)
        wrap_obs, wrap_info = wrapped_env.reset(seed=7)

        assert np.array_equal(wrap_obs["pixels"], raw_obs["pixels"])
        assert np.array_equal(wrap_obs["agent_pos"], raw_obs["agent_pos"])
        assert wrap_obs["pixels"].dtype == raw_obs["pixels"].dtype == np.uint8
        assert wrap_obs["agent_pos"].dtype == raw_obs["agent_pos"].dtype
        assert wrap_info["is_success"] == raw_info["is_success"]

        raw_render = raw_env.render()
        wrap_render = wrapped_env.render()
        assert isinstance(raw_render, np.ndarray) and isinstance(wrap_render, np.ndarray)
        assert np.array_equal(wrap_render, raw_render)

        for action in actions:
            r_obs, r_rew, r_term, r_trunc, r_info = raw_env.step(action)
            w_obs, w_rew, w_term, w_trunc, w_info = wrapped_env.step(action)
            assert np.array_equal(w_obs["pixels"], r_obs["pixels"])
            assert np.array_equal(w_obs["agent_pos"], r_obs["agent_pos"])
            assert float(w_rew) == float(r_rew)
            assert w_term == r_term and w_trunc == r_trunc
            assert w_info["is_success"] == r_info["is_success"]
    finally:
        raw_env.close()
        wrapped_env.close()


@pytest.mark.parametrize("obs_delay", [1, 2, 3])
def test_obs_delay_both_and_vision_modes_exact_frame_alignment(obs_delay: int) -> None:
    """obs_delay=k returns exact frame from max(0, t-k) for both vs vision-only delay modes."""
    raw_env = _make_raw_env()
    both_env = PerturbedPushTWrapper(
        _make_raw_env(), PerturbationConfig(obs_delay=obs_delay, delay_mode="both")
    )
    vision_env = PerturbedPushTWrapper(
        _make_raw_env(), PerturbationConfig(obs_delay=obs_delay, delay_mode="vision")
    )
    actions = _deterministic_actions(8)

    try:
        raw_history: list[dict[str, np.ndarray]] = []
        r0, _ = raw_env.reset(seed=3)
        raw_history.append({"pixels": r0["pixels"].copy(), "agent_pos": r0["agent_pos"].copy()})

        b0, _ = both_env.reset(seed=3)
        v0, _ = vision_env.reset(seed=3)
        assert np.array_equal(b0["pixels"], raw_history[0]["pixels"])
        assert np.array_equal(b0["agent_pos"], raw_history[0]["agent_pos"])
        assert np.array_equal(v0["pixels"], raw_history[0]["pixels"])
        assert np.array_equal(v0["agent_pos"], raw_history[0]["agent_pos"])

        for t, action in enumerate(actions, start=1):
            r_obs, _, _, _, _ = raw_env.step(action)
            raw_history.append(
                {"pixels": r_obs["pixels"].copy(), "agent_pos": r_obs["agent_pos"].copy()}
            )
            b_obs, _, _, _, _ = both_env.step(action)
            v_obs, _, _, _, _ = vision_env.step(action)

            delayed_idx = max(0, t - obs_delay)
            # Delay-mode 'both': both pixels and agent_pos come from t - k (clamped at 0)
            assert np.array_equal(b_obs["pixels"], raw_history[delayed_idx]["pixels"])
            assert np.array_equal(b_obs["agent_pos"], raw_history[delayed_idx]["agent_pos"])

            # Delay-mode 'vision': pixels delayed by k, agent_pos stays fresh at t
            assert np.array_equal(v_obs["pixels"], raw_history[delayed_idx]["pixels"])
            assert np.array_equal(v_obs["agent_pos"], raw_history[t]["agent_pos"])

        # Sanity check: agent actually moved so delayed vs fresh observations are genuinely distinct
        assert not np.array_equal(
            raw_history[-1]["agent_pos"], raw_history[-1 - obs_delay]["agent_pos"]
        )
        assert not np.array_equal(raw_history[-1]["pixels"], raw_history[-1 - obs_delay]["pixels"])
    finally:
        raw_env.close()
        both_env.close()
        vision_env.close()


def test_multi_episode_reset_flushes_delay_buffer_and_rng_with_zero_leakage() -> None:
    """Consecutive episodes must flush delay buffers and RNG completely on env.reset()."""
    cfg = PerturbationConfig(obs_delay=3, delay_mode="both", noise_std=10.0, occlusion_px=24)
    reused_env = PerturbedPushTWrapper(_make_raw_env(), cfg)
    fresh_env = PerturbedPushTWrapper(_make_raw_env(), cfg)
    actions = _deterministic_actions(8)

    try:
        # Episode 1 on reused_env: fill delay buffer with frames from seed=0
        reused_env.reset(seed=0)
        for action in actions:
            reused_env.step(action)

        # Episode 2 on reused_env (seed=1) must match a brand-new wrapper starting on seed=1
        obs_reused, _ = reused_env.reset(seed=1)
        obs_fresh, _ = fresh_env.reset(seed=1)
        assert np.array_equal(obs_reused["pixels"], obs_fresh["pixels"])
        assert np.array_equal(obs_reused["agent_pos"], obs_fresh["agent_pos"])

        for action in actions[:6]:
            o_r, r_r, t_r, tr_r, _ = reused_env.step(action)
            o_f, r_f, t_f, tr_f, _ = fresh_env.step(action)
            assert np.array_equal(o_r["pixels"], o_f["pixels"])
            assert np.array_equal(o_r["agent_pos"], o_f["agent_pos"])
            assert float(r_r) == float(r_f)
            assert t_r == t_f and tr_r == tr_f
    finally:
        reused_env.close()
        fresh_env.close()


def test_noise_and_occlusion_bounds_determinism_and_no_simulator_mutation() -> None:
    """Noise and 24x24 occlusion stay in uint8 [0, 255] without mutating sim state."""
    raw_env = _make_raw_env()
    noise_env_a = PerturbedPushTWrapper(_make_raw_env(), PerturbationConfig(noise_std=15.0))
    noise_env_b = PerturbedPushTWrapper(_make_raw_env(), PerturbationConfig(noise_std=15.0))
    occ_env = PerturbedPushTWrapper(_make_raw_env(), PerturbationConfig(occlusion_px=24))
    actions = _deterministic_actions(6)

    try:
        raw_obs, _ = raw_env.reset(seed=11)
        na_obs, _ = noise_env_a.reset(seed=11)
        nb_obs, _ = noise_env_b.reset(seed=11)
        occ_obs, _ = occ_env.reset(seed=11)

        # Determinism & valid uint8 bounds on reset
        assert np.array_equal(na_obs["pixels"], nb_obs["pixels"])
        assert na_obs["pixels"].dtype == np.uint8
        assert occ_obs["pixels"].dtype == np.uint8
        assert na_obs["pixels"].shape == (96, 96, 3)
        assert occ_obs["pixels"].shape == (96, 96, 3)
        assert not np.array_equal(na_obs["pixels"], raw_obs["pixels"])

        # Exact 24x24 black occlusion patch present in occ_obs, absent in raw simulator obs
        occ_box = occ_env.last_occlusion_box
        assert occ_box is not None
        top, left, height, width = occ_box
        assert (height, width) == (24, 24)
        assert 0 <= top <= 96 - 24 and 0 <= left <= 96 - 24
        assert np.all(occ_obs["pixels"][top : top + 24, left : left + 24, :] == 0)

        # Outside the occlusion patch, pixels remain bit-identical to raw_obs
        mask = np.ones((96, 96), dtype=bool)
        mask[top : top + 24, left : left + 24] = False
        assert np.array_equal(occ_obs["pixels"][mask], raw_obs["pixels"][mask])

        # Underlying simulator state is completely untouched by visual perturbations
        raw_unwrapped: Any = raw_env.unwrapped
        noise_unwrapped: Any = noise_env_a.unwrapped
        occ_unwrapped: Any = occ_env.unwrapped
        assert np.array_equal(noise_unwrapped.get_obs()["pixels"], raw_obs["pixels"])
        assert np.array_equal(occ_unwrapped.get_obs()["pixels"], raw_obs["pixels"])

        diffs: list[np.ndarray] = []
        for action in actions:
            r_obs, r_rew, _, _, _ = raw_env.step(action)
            na_obs, na_rew, _, _, _ = noise_env_a.step(action)
            nb_obs, _, _, _, _ = noise_env_b.step(action)
            occ_obs, occ_rew, _, _, _ = occ_env.step(action)

            assert np.array_equal(na_obs["pixels"], nb_obs["pixels"])
            assert na_obs["pixels"].dtype == np.uint8
            assert occ_obs["pixels"].dtype == np.uint8
            assert float(na_rew) == float(r_rew)
            assert float(occ_rew) == float(r_rew)
            assert np.array_equal(na_obs["agent_pos"], r_obs["agent_pos"])
            assert np.array_equal(occ_obs["agent_pos"], r_obs["agent_pos"])
            assert np.array_equal(noise_unwrapped.get_obs()["pixels"], r_obs["pixels"])
            assert np.array_equal(occ_unwrapped.get_obs()["pixels"], r_obs["pixels"])
            assert np.array_equal(
                np.array(occ_unwrapped.block.position), np.array(raw_unwrapped.block.position)
            )
            diffs.append(na_obs["pixels"].astype(np.float32) - r_obs["pixels"].astype(np.float32))

        # Empirical noise std should be realistic (below 15 due to [0, 255] clipping on white bg)
        emp_std = float(np.std(np.concatenate([d.ravel() for d in diffs])))
        assert 7.0 < emp_std < 16.0
    finally:
        raw_env.close()
        noise_env_a.close()
        noise_env_b.close()


def test_wrapper_rejects_oversized_occlusion_and_comparison_frame_shape() -> None:
    """Fail fast on invalid occlusion sizes and verify side-by-side comparison frame output."""
    env = _make_raw_env()
    try:
        with pytest.raises(ValueError, match="occlusion_px"):
            PerturbedPushTWrapper(env, PerturbationConfig(occlusion_px=97))

        obs, _ = env.reset(seed=0)
        gt = env.render()
        assert isinstance(gt, np.ndarray)
        composite = render_comparison_frame(gt, obs["pixels"])
        assert composite.dtype == np.uint8
        assert composite.shape == (192, 388, 3)
    finally:
        env.close()
