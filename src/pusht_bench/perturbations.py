"""Closed-loop deployment perturbation wrapper for gym_pusht/PushT-v0."""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np

from pusht_bench.schemas import PerturbationConfig

_WRAPPER_RNG_SALT = 0x50555348  # ASCII "PUSH" — decorrelates wrapper RNG from env RNG


def _resize_nearest(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Pure-NumPy nearest-neighbor resize for uint8 RGB images."""
    src_h, src_w = img.shape[:2]
    y_idx = np.linspace(0, src_h - 1, target_h).astype(np.intp)
    x_idx = np.linspace(0, src_w - 1, target_w).astype(np.intp)
    return img[np.ix_(y_idx, x_idx)]


def render_comparison_frame(gt_frame: np.ndarray, obs_pixels: np.ndarray) -> np.ndarray:
    """Composite a 192x388 side-by-side frame: [Ground Truth | Policy View]."""
    target_size = 192
    if gt_frame.shape[:2] == (target_size * 2, target_size * 2):
        left = (
            gt_frame.reshape(target_size, 2, target_size, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
        )
    elif gt_frame.shape[:2] == (target_size, target_size):
        left = gt_frame.astype(np.uint8, copy=False)
    else:
        left = _resize_nearest(gt_frame, target_size, target_size).astype(np.uint8, copy=False)

    if obs_pixels.shape[:2] == (target_size // 2, target_size // 2):
        right = np.repeat(np.repeat(obs_pixels, 2, axis=0), 2, axis=1).astype(np.uint8, copy=False)
    elif obs_pixels.shape[:2] == (target_size, target_size):
        right = obs_pixels.astype(np.uint8, copy=False)
    else:
        right = _resize_nearest(obs_pixels, target_size, target_size).astype(np.uint8, copy=False)

    divider = np.full((target_size, 4, 3), 40, dtype=np.uint8)
    return np.concatenate([left, divider, right], axis=1)


class PerturbedPushTWrapper(gym.Wrapper):
    """Inject observation delay, Gaussian sensor noise, and black occlusion patches.

    Semantics:
    - Zero perturbation (`obs_delay=0, noise_std=0.0, occlusion_px=0`) passes through raw
      `gym-pusht` observations bit-identically with zero simulator mutation.
    - Visual corruptions (Gaussian noise, then black occlusion patch) are applied at sensor
      capture time on a copy of `obs["pixels"]` before entering the delay buffer.
    - `obs_delay=k` returns the frame captured at step `max(0, t - k)`:
      * `delay_mode="both"` delays both `pixels` and `agent_pos` by `k` steps.
      * `delay_mode="vision"` delays only `pixels` by `k` steps while keeping fresh `agent_pos`.
    - `reset(seed=...)` completely flushes the delay ring buffers and deterministically reseeds
      the wrapper's isolated RNG so consecutive episodes have zero state leakage.
    """

    def __init__(self, env: gym.Env, config: PerturbationConfig) -> None:
        super().__init__(env)
        self.config = config

        obs_space = env.observation_space
        if not isinstance(obs_space, gym.spaces.Dict) or not {
            "pixels",
            "agent_pos",
        }.issubset(obs_space.spaces.keys()):
            raise ValueError(
                "PerturbedPushTWrapper requires a Dict observation space with "
                "'pixels' and 'agent_pos' (obs_type='pixels_agent_pos')."
            )

        pixels_space = obs_space.spaces["pixels"]
        if pixels_space.shape is None or len(pixels_space.shape) != 3:
            raise ValueError(f"Expected 3D image observation space, got {pixels_space.shape!r}.")
        obs_h, obs_w = int(pixels_space.shape[0]), int(pixels_space.shape[1])
        if config.occlusion_px > min(obs_h, obs_w):
            raise ValueError(
                f"occlusion_px={config.occlusion_px} exceeds observation image dimensions "
                f"({obs_h}x{obs_w})."
            )

        buf_len = config.obs_delay + 1
        self._pixel_buffer: deque[np.ndarray] = deque(maxlen=buf_len)
        self._pos_buffer: deque[np.ndarray] = deque(maxlen=buf_len)
        self._occ_buffer: deque[tuple[int, int, int, int] | None] = deque(maxlen=buf_len)
        self._rng: np.random.Generator = np.random.default_rng()
        self._last_obs_pixels: np.ndarray | None = None
        self._last_occlusion_box: tuple[int, int, int, int] | None = None

    @property
    def last_obs_pixels(self) -> np.ndarray | None:
        """Return a copy of the most recently delivered pixel observation."""
        return None if self._last_obs_pixels is None else self._last_obs_pixels.copy()

    @property
    def last_occlusion_box(self) -> tuple[int, int, int, int] | None:
        """Return (top, left, height, width) of the most recently delivered occlusion patch."""
        return self._last_occlusion_box

    def _corrupt_pixels(
        self, pixels: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        """Apply capture-time Gaussian noise and/or black occlusion patch to a pixel copy."""
        out = np.array(pixels, copy=True)
        if self.config.noise_std > 0.0:
            noise = self._rng.normal(0.0, self.config.noise_std, size=out.shape)
            out = np.clip(np.rint(out.astype(np.float32) + noise), 0.0, 255.0).astype(np.uint8)

        occ_box: tuple[int, int, int, int] | None = None
        occ = self.config.occlusion_px
        if occ > 0:
            h, w = out.shape[:2]
            if occ > h or occ > w:
                raise ValueError(f"occlusion_px={occ} exceeds observation shape ({h}, {w}).")
            top = int(self._rng.integers(0, h - occ + 1))
            left = int(self._rng.integers(0, w - occ + 1))
            out[top : top + occ, left : left + occ, :] = 0
            occ_box = (top, left, occ, occ)

        return out, occ_box

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)

        if seed is not None:
            seed_seq = np.random.SeedSequence([int(seed) & 0xFFFFFFFFFFFFFFFF, _WRAPPER_RNG_SALT])
            self._rng = np.random.default_rng(seed_seq)

        self._pixel_buffer.clear()
        self._pos_buffer.clear()
        self._occ_buffer.clear()

        if not self.config.is_active:
            self._last_obs_pixels = np.array(obs["pixels"], copy=True)
            self._last_occlusion_box = None
            return obs, info

        corrupted_pixels, occ_box = self._corrupt_pixels(obs["pixels"])
        pos_copy = np.array(obs["agent_pos"], copy=True)

        buf_len = self.config.obs_delay + 1
        for _ in range(buf_len):
            self._pixel_buffer.append(corrupted_pixels.copy())
            self._pos_buffer.append(pos_copy.copy())
            self._occ_buffer.append(occ_box)

        out_pixels = self._pixel_buffer[0].copy()
        out_pos = self._pos_buffer[0].copy()
        self._last_obs_pixels = out_pixels.copy()
        self._last_occlusion_box = self._occ_buffer[0]
        return {"pixels": out_pixels, "agent_pos": out_pos}, info

    def step(self, action: Any) -> tuple[dict[str, np.ndarray], Any, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        if not self.config.is_active:
            self._last_obs_pixels = np.array(obs["pixels"], copy=True)
            self._last_occlusion_box = None
            return obs, reward, terminated, truncated, info

        if not self._pixel_buffer:
            raise RuntimeError("PerturbedPushTWrapper.step() called before reset().")

        corrupted_pixels, occ_box = self._corrupt_pixels(obs["pixels"])
        fresh_pos = np.array(obs["agent_pos"], copy=True)

        self._pixel_buffer.append(corrupted_pixels)
        self._pos_buffer.append(fresh_pos)
        self._occ_buffer.append(occ_box)

        out_pixels = self._pixel_buffer[0].copy()
        out_pos = (
            self._pos_buffer[0].copy() if self.config.delay_mode == "both" else fresh_pos.copy()
        )
        self._last_obs_pixels = out_pixels.copy()
        self._last_occlusion_box = self._occ_buffer[0]
        return {"pixels": out_pixels, "agent_pos": out_pos}, reward, terminated, truncated, info
