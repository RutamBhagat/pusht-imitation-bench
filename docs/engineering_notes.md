# Engineering & Debugging Notes

A chronological record of non-obvious failures, silent misconfigurations, and falsified hypotheses encountered while building `pusht-imitation-bench` on `huggingface/lerobot==0.7.1`, `gym-pusht==0.1.8`, PyTorch (`cu130` / RTX 5080 `sm_120`), and `uv`. Each entry captures the symptom, how the root cause was narrowed down, primary sources, the fix, and the verification signal.

---

## 1. Environment, Dependency Resolution & Packaging (Slice 1)

### 1.1 Downstream `uv` projects do not inherit `lerobot`'s `torchcodec` CPU routing
- **Symptom / Risk:** Installing `lerobot[pusht]` on Linux via `uv` pulls PyPI's default `torchcodec` wheel (compiled against CUDA 13 runtime libraries), which either bloats CPU-only CI/Colab installs or triggers `libtorchcodec` ABI errors at video-decode time.
- **Root Cause & Narrowing:** `uv` does not inherit `[tool.uv.sources]` from upstream packages, and ignores `[tool.uv.sources]` entries for purely transitive dependencies not declared directly by the root project.
- **Sources:**
  - `huggingface/lerobot` issues [#3199](https://github.com/huggingface/lerobot/issues/3199) and [#4393](https://github.com/huggingface/lerobot/issues/4393)
  - `astral-sh/uv` extra-conflict pattern ([#6830](https://github.com/astral-sh/uv/issues/6830))
- **Fix:** Split `[project] dependencies` (lightweight inference/eval/reporting — no `lerobot[pusht]` or `torchcodec`) from optional `[project.optional-dependencies].train` in `pyproject.toml`. Promoted `torchcodec` directly into the `train` extra with a Linux marker so `[tool.uv.sources]` routes it explicitly to `pytorch-cpu`, alongside mutually exclusive `cpu` / `cu130` extras declared in `[tool.uv] conflicts`.
- **Verification:** `uv sync --frozen --extra cpu --group dev --dry-run` resolves `torch+cpu` with zero CUDA or `torchcodec` wheels; local `--extra train --extra cu130` resolves `torch+cu130` + `torchcodec+cpu` and decodes `lerobot/pusht` frames cleanly with `_video_backend="torchcodec"`.

### 1.2 `gym-pusht` `pygame` overwriting `lerobot[pusht]`'s `pygame-ce`
- **Symptom / Risk:** `gym-pusht==0.1.8` declares `pygame<2.7.0,>=2.5.2`, colliding in the same `pygame` import namespace with `lerobot[pusht]`'s `pygame-ce>=2.5.8,<2.6.0`. Additionally, headless X11/Wayland sessions spawn GUI windows if SDL is not configured.
- **Fix:** Added `exclude-dependencies = ["pygame"]` under `[tool.uv]` in `pyproject.toml`, pinned `pygame-ce>=2.5.8,<2.6.0` in core dependencies, and defaulted `SDL_VIDEODRIVER=dummy` in `src/pusht_bench/cli.py`.
- **Verification:** `uv.lock` contains `pygame-ce==2.5.9` and zero `pygame` packages; headless `gym_pusht/PushT-v0` rollouts render `rgb_array` frames with zero GUI popups.

### 1.3 Trackio auto-sync enabled by default in LeRobot v0.7.1
- **Symptom / Risk:** When local Hugging Face CLI auth is active, `lerobot-train` defaults to syncing experiments to `<user>/lerobot-trackio`.
- **Source:** `huggingface/lerobot` [#5217](https://github.com/huggingface/lerobot/issues/5217).
- **Fix:** `TrainRecipe.to_lerobot_cli_args()` in `src/pusht_bench/schemas.py` unconditionally injects `--trackio.enable=false` and `--policy.push_to_hub=false`, enforced by unit tests in `tests/test_eval_contract.py`, `tests/test_act_slice3.py`, and `tests/test_diffusion_slice4.py`.

---

## 2. Evaluation Semantics & `lerobot-eval` Parity (Slice 2)

### 2.1 `gym-pusht` reward normalization cliff (`max_reward == 1.0`, not `0.95`)
- **Symptom / Risk:** Treating `max_reward >= 0.95` as task success misclassifies failed episodes as successes.
- **Root Cause & Narrowing:** Inspected `gym_pusht/envs/pusht.py`: `reward = np.clip(coverage / self.success_threshold, 0.0, 1.0)` where `success_threshold = 0.95`, and `terminated = is_success = coverage > 0.95`. Thus `max_reward = 0.97` corresponds to `coverage = 92.2%` (`is_success = False`), and success occurs only at `max_reward == 1.0`.
- **Fix:** `src/pusht_bench/eval_harness.py` records `success` strictly from `info["is_success"]`, stores `max_coverage = max_reward * 0.95`, and defines Near-Miss Rate as `(not success) and (max_reward >= 0.85)`.
- **Verification:** `test_pusht_50_seed_deterministic_reset_and_reward_threshold` in `tests/test_eval_contract.py` explicitly positions the T-block both inside (`coverage > 0.95`, `reward == 1.0`, `is_success == True`) and just outside (`0.85 <= coverage <= 0.95`, `reward < 1.0`, `is_success == False`) the goal pose.

### 2.2 Global vs. per-episode RNG seeding for stochastic Diffusion rollouts
- **Symptom / Risk:** Seeding `env.reset(seed=i)` alone does not make Diffusion Policy episodes deterministic or reproducible across subset runs, because denoising calls `torch.randn` at every replanning step. Meanwhile, upstream `lerobot-eval` calls `set_seed(cfg.seed)` once globally before the episode loop.
- **Source:** `huggingface/lerobot` [#3274](https://github.com/huggingface/lerobot/issues/3274), [#5525](https://github.com/huggingface/lerobot/issues/5525), and `lerobot/scripts/lerobot_eval.py`.
- **Fix:** `evaluate_policy()` defaults to `--rng-mode per-episode` (seeding `torch.manual_seed(seed)` + `torch.cuda.manual_seed_all(seed)` and resetting policy/processors before every episode) for all 50-seed benchmark runs, while supporting `--rng-mode global` specifically to match upstream `lerobot-eval --eval.batch_size=1 --eval.use_async_envs=false` in parity tests.

---

## 3. ACT Training Presets & Pre-Init Config Overrides (Slice 3)

### 3.1 `use_policy_training_preset=True` silently overwrites `--optimizer.*` CLI flags
- **Symptom / Risk:** Passing `--optimizer.lr=...` to `lerobot-train` is silently discarded unless `--use_policy_training_preset=false` is also passed — and disabling the preset loses ACT's native dual param-group AdamW setup (separate LR for the pretrained ResNet18 backbone vs. transformer).
- **Root Cause & Narrowing:** Verified directly in `lerobot/configs/train.py` (`TrainPipelineConfig.validate()`): when `use_policy_training_preset=True` and not resuming, `self.optimizer = active_cfg.get_optimizer_preset()` overwrites any `--optimizer.*` CLI values.
- **Fix:** Configured ACT learning rates through policy-level preset fields (`--policy.optimizer_lr=5e-5`, `--policy.optimizer_lr_backbone=1e-5`) in `configs/act_*.yaml`, verified via `draccus.parse(TrainPipelineConfig, ...)` in `tests/test_act_slice3.py`.

### 3.2 Post-`from_pretrained` `ACTConfig` mutations bypass dataclass `__post_init__`
- **Symptom / Risk:** Eval-time overrides (`--n-action-steps`, `--temporal-ensemble-coeff`) must mutate `ACTConfig` before `ACTPolicy.from_pretrained(path, config=cfg)` so `self._action_queue` and `self.temporal_ensembler` construct properly in `ACTPolicy.__init__`. However, mutating fields after `PreTrainedConfig.from_pretrained()` skips `ACTConfig.__post_init__()` validation, allowing invalid combinations (e.g., `n_action_steps > chunk_size` or `n_action_steps > 1` with temporal ensembling).
- **Fix:** Added explicit bounds/compatibility checks before `from_pretrained` and post-load assertions (`_action_queue.maxlen`, `temporal_ensembler.chunk_size`, `temporal_ensemble_coeff`) in `src/pusht_bench/eval_harness.py`, covered by `test_act_pre_init_eval_overrides` in `tests/test_act_slice3.py`.

### 3.3 ACT under-convergence at 35k steps (`batch_size=32`)
- **Symptom:** The first ACT ablation (`act_c20_a8_noaug`) reached only `24.0%` success (`44.0%` near-miss) at 35k steps with L1 loss still decreasing linearly (`0.116 -> 0.083 -> 0.069 -> 0.064`).
- **Fix:** Because `ACTConfig.get_scheduler_preset()` is `None` (constant LR) and LeRobot `--resume=true` restores exact `EpisodeAwareSampler` epoch/offset, RNG, and Adam state, we extended `act_c20_a8_noaug` to `60,000` steps (`1.92M` samples, ~75 epochs, ~17 min total on RTX 5080) where success climbed to `44.0%` (at `050000`) / `42.0%` (at `060000`). Locked all three ACT YAML recipes to `steps: 60000` *before* training `act_c100_default` and `act_c20_a8_photoaug` so training sample counts remain strictly matched.

---

## 4. Diffusion Policy EMA, U-Net Sizing & DDPM/DDIM Diagnostics (Slice 4)

### 4.1 LeRobot v0.7.1 `DiffusionConfig` default drift: unfrozen BatchNorm breaks EMA
- **Symptom / Risk:** Inspecting LeRobot v0.7.1's `configuration_diffusion.py` before launching training revealed that defaults had shifted not only in horizon (`horizon=64, n_action_steps=32, crop_shape=None`), but also in vision normalization: `pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1"` with `use_group_norm=False` (unfrozen `nn.BatchNorm2d`).
- **Root Cause & Narrowing:** Checked `lerobot/optim/ema.py`: `EMA.__init__()` tracks only trainable `named_parameters()` (`param.requires_grad`), **not** `BatchNorm2d` `running_mean`/`running_var` buffers. Unlike ACT (which uses `FrozenBatchNorm2d`), Diffusion Policy updates BatchNorm layers live while EMA averages only convolutional weights, creating a train/eval buffer mismatch.
- **Sources:**
  - `huggingface/lerobot` PR [#3202](https://github.com/huggingface/lerobot/pull/3202) (changed defaults to pretrained ResNet18 + `use_group_norm=False` for real-robot tasks without EMA) and PR [#4323](https://github.com/huggingface/lerobot/pull/4323) (added `--ema.type=warmup`)
  - Official PushT reference `lerobot/diffusion_pusht/config.json` (`pretrained_backbone_weights: null`, `use_group_norm: true`)
  - Chi et al. (`real-stanford/diffusion_policy`, `train_diffusion_unet_hybrid_workspace.yaml`): *"EMA destroys performance when used with BatchNorm; replace BatchNorm with GroupNorm."*
- **Secondary Bug Found While Fixing (`schemas.py` `None` serialization):** Setting `pretrained_backbone_weights: null` in YAML initially serialized via `str(None)` to `--policy.pretrained_backbone_weights=None`. Testing against `draccus.parse(TrainPipelineConfig, ...)` showed Draccus parses `None` as the truthy string `"None"` (crashing `DiffusionRgbEncoder`), whereas `"null"` parses to Python `None`.
- **Fix:** Updated `_format_cli_value()` in `src/pusht_bench/schemas.py` to emit `"null"` for `None`, and explicitly pinned `pretrained_backbone_weights: null` + `use_group_norm: true` + `use_separate_rgb_encoder_per_camera: false` in `configs/diffusion_pusht.yaml`.
- **Verification:** `test_diffusion_recipe_pins_canonical_pusht_and_parses_draccus` passes; EMA checkpoint `050000` hit `90.0%` on disjoint validation seeds `1000..1009` and `64.0%` on benchmark seeds `0..49` (matching upstream `lerobot/diffusion_pusht`'s `63.8–65.4%`).

### 4.2 263M vs. 76M U-Net throughput, latency, and Colab checkpoint budget
- **Symptom / Measurement:** A 100-step timing probe on RTX 5080 (`batch_size=64`, `ema.type=warmup`) showed LeRobot's default `down_dims=[512, 1024, 2048]` (`263M` params) ran at `14.9 step/s` (fp32) / `15.9 step/s` (bf16 — memory-bandwidth bound in Adam + fp32 EMA updates), projecting ~112 min for 100k steps (exceeding our ≤2.5 h total GPU budget), a `~1.05 GB` safetensors checkpoint, and `584 ms` DDPM-100 inference latency.
- **Narrowing & Source:** Original `real-stanford/diffusion_policy` `ConditionalUnet1D` defaults to `down_dims=[256, 512, 1024]` (`76M` params — still 1.5× larger than ACT's 52M params for a 2D action vector). Probing `[256, 512, 1024]` yielded `35.1 step/s` (`0.000 s` dataloader wait, `1.92 GB` VRAM), `227 ms` DDPM-100 latency, and `46 ms` DDIM-20 latency.
- **Fix:** Pinned `down_dims: [256, 512, 1024]` in `configs/diffusion_pusht.yaml`.
- **Verification:** Full 100k-step training (~264 epochs, including 4 periodic evals) finished in **52m 29s**, produced a Colab-friendly **291 MB** checkpoint, matched official 64% PushT success, and placed `DDPM-100` (`229 ms` p95) vs. `DDIM-20` (`47 ms` p95) cleanly straddling the `100 ms` 10 Hz real-time tick budget.

### 4.3 Cross-test cuDNN autotuner cache flake in GPU `lerobot-eval` parity test
- **Symptom:** After adding `tests/test_diffusion_slice4.py`, running the full suite caused `tests/test_eval_contract.py::test_eval_harness_matches_lerobot_eval_parity` to fail on `sum_reward` (`3.7535` vs `3.7866`, `abs=5e-3`), even though `max_reward` matched within `1e-3` and running the test in isolation passed cleanly.
- **Root Cause & Narrowing:** `test_diffusion_ddim_override_deterministic_gpu` ran earlier in the same Python process with `torch.backends.cudnn.benchmark = False`, populating PyTorch's in-process cuDNN algorithm cache before `evaluate_policy(..., rng_mode="global")` enabled `cudnn.benchmark = True`. Upstream `lerobot-eval` ran in a fresh subprocess with a cold cuDNN cache, picking slightly different convolution kernels whose ~1e-4 per-step float differences compounded over 300 physics steps × 100 DDPM steps.
- **Fix:** Updated `test_eval_harness_matches_lerobot_eval_parity` in `tests/test_eval_contract.py` to invoke `pusht-bench eval` in its own subprocess (mirroring `lerobot-eval`), guaranteeing identical cold cuDNN initialization and testing the CLI end-to-end.
- **Verification:** Full `pytest tests/ -v` passes 10/10 tests reliably.

### 4.4 Falsified Bug Hypothesis: Why `DDIM-100` (`46%`) trailed `DDPM-100` (`64%`) and `DDIM-20` (`64%`)
- **Symptom:** On the 50-seed sweep (`0..49`), `DDIM-100` scored `46.0%` (`23/50`, `avg_max_reward=0.9358`) vs. `64.0%` (`32/50`) for both `DDPM-100` (`0.9772`) and `DDIM-20` (`0.9890`), and `60.0%` for `DDIM-10` (`0.9569`).
- **Initial Hypothesis (Falsified):** With `squaredcos_cap_v2` and `timestep_spacing="leading"`, `DDIM-100` starts at `t=99` where `alphas_cumprod[99] = 2.43e-7` (`sqrt(alpha) = 4.9e-4`), whereas `DDIM-20` starts at `t=95` (`3.88e-3`) and `DDIM-10` at `t=90` (`1.95e-2`). We suspected `clip_sample=True` at `t=99` with `eta=0` was saturating `pred_x0` to `±1` corners and corrupting the deterministic trajectory.
- **Diagnostic Experiment:** Evaluated `DDPM-100`, `DDIM-100`, `DDIM-50`, `DDIM-20`, and `DDIM-10` on a real PushT observation across 200 samples and from the *exact same* initial Gaussian noise $z_T$:
  - `abs > 0.99` saturation was **`0.0%`** across all five schedulers, with nearly identical action means/stds.
  - From identical $z_T$, single-step ODE divergence vs. `DDIM-100` was tiny: `0.0015` (`DDIM-50`, ~0.4 px), `0.0061` (`DDIM-20`, ~1.5 px), `0.0106` (`DDIM-10`, ~2.7 px) — proving **zero scheduler bug**.
- **Actual Explanation:**
  1. **N=50 variance near PushT's 95% coverage cliff:** `DDIM-100` vs. `DDPM-100` binary success is not statistically significant (McNemar $p = 0.0636$; overlapping 95% Wilson CIs `[33.0%, 59.6%]` vs. `[50.1%, 75.9%]`). Even `DDIM-20` vs. `DDPM-100` (both `64%`) flipped on `24/50` episodes (`12` each way). Fifteen of `DDIM-100`'s failed episodes reached `max_reward ∈ [0.955, 0.997]` (`76%` reached `≥0.95` reward; `86%` reached `≥0.85`).
  2. **Closed-loop chaotic contact sensitivity & stochastic vs. deterministic sampling:** In contact-rich 2D pushing, 1–2 px action differences compound over 200+ steps, and deterministic `DDIM` (`eta=0`) lacks `DDPM`'s intermediate Langevin noise for escaping minor score-estimation drift.
- **Decision:** Keep all four runs reported transparently; use Pareto-optimal `DDIM-20` (`64.0%`, `0.9890` avg max reward, `46.9 ms` p95) as the Diffusion baseline for Slice 5 closed-loop perturbation stress-tests.

---

## 5. Closed-Loop Perturbation Wrapper, GIF Compression & Stress-Test Diagnostics (Slice 5)

### 5.1 Avoiding Gymnasium `ObservationWrapper` double-reset / double-append and shared-RNG pitfalls
- **Symptom / Risk:** Common Gymnasium `ObservationWrapper` delay-buffer templates either (a) call both `self.env.reset(seed=seed)` and `super().reset(seed=seed)` (resetting the underlying environment twice), (b) pre-fill the ring buffer inside `reset()` and then call `self.observation(obs)` (introducing an off-by-one extra append), or (c) draw stochastic noise/occlusion from `self.env.np_random` or global `np.random` (breaking reproducibility or coupling wrapper perturbations to simulator state initialization).
- **Root Cause & Narrowing:** Verified `gymnasium.ObservationWrapper` and `gymnasium.Wrapper.reset` directly in `.venv` (`Wrapper.reset` delegates directly to `self.env.reset`), and audited `gym_pusht/envs/pusht.py` (`PushTEnv.reset` consumes `self.np_random` only for initial state placement; `step()` is deterministic pymunk physics).
- **Sources:**
  - Gymnasium wrapper API (`gymnasium.Wrapper` / `FrameStackObservation` conventions, [farama.org](https://gymnasium.farama.org/api/wrappers/))
  - Real-Time Chunking (Black et al., NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339)) & Delay-Aware Diffusion Policy (DA-DP) literature on observation-execution lag
- **Fix:** Implemented `PerturbedPushTWrapper` in `src/pusht_bench/perturbations.py` directly on `gym.Wrapper` (never double-resetting or double-appending), using `deque(maxlen=obs_delay + 1)` flushed cleanly on every `reset()`, capture-time visual corruption on fresh array copies before buffering, and an isolated per-episode `np.random.Generator` seeded via `SeedSequence([seed, 0x50555348])`.
- **Verification:** `tests/test_perturbations.py` (7 parametrized tests) verifies zero-perturbation bit-parity against raw `gym-pusht`, exact `max(0, t - k)` alignment for `k ∈ {1, 2, 3}` in both `both` and `vision` delay modes, zero leakage across consecutive episodes, and strict simulator immutability.

### 5.2 Full-frame Gaussian noise GIF bloat (`24 MB` per 3-GIF folder)
- **Symptom:** Exporting 300-frame side-by-side `[Ground Truth | Policy View]` GIFs via raw `imageio.mimsave(..., fps=10)` for `stress_act_noise15` produced `24 MB` across 3 GIFs (`6.6–8.6 MB` each), compared to `0.9–1.2 MB` for delay runs and `1.8 MB` for occlusion.
- **Root Cause & Narrowing:** LZW compression in the GIF format relies on large constant runs and inter-frame similarity; injecting independent per-pixel Gaussian noise (`noise_std=15.0`) on every step destroys both spatial and temporal compressibility across 256-color dithered palettes.
- **Fix:** Added `_write_gif(..., compact=True)` in `src/pusht_bench/eval_harness.py` (enabled automatically when `noise_std > 0.0`), striding every 2nd frame at `duration=200 ms` (`5 fps` — preserving exact 10 Hz real-time wall-clock speed, always retaining the final frame) with 32-color `FASTOCTREE` non-dithered `PIL` quantization (`optimize=True`).
- **Verification:** Reduced `assets/rollouts/stress_act_noise15` from `24 MB` → `4.5 MB` and `assets/rollouts/stress_diffusion_noise15` to `3.6 MB` while visually confirming sharp Gaussian noise speckles and clean ground-truth rendering in extracted preview frames.

### 5.3 Matched-cadence (`n_action_steps=8`) closed-loop perturbation takeaways
- **Observation staleness (`delay=0..3 both`, $k$ to $k+7$ steps effective chunk staleness):** Both policies degrade monotonically, with Diffusion EMA (`DDIM-20`) retaining a `+24.0 pp` lead at `delay=3` (`32.0%` vs. ACT `8.0%`, McNemar $p=0.00183$). Notably, ACT's near-miss rate surges from `28.0%` (clean) to `62.0%` at `delay=3`: stale end-to-end state does not stop coarse pushing, it triggers fine-alignment overshoot right below PushT's 95% coverage threshold.
- **Proprioception vs. camera lag (`delay=2 vision` vs. `delay=2 both`):** Keeping fresh `agent_pos` while delaying RGB frames by 200 ms recovers `+0.0980` avg max reward (`[+0.0159, +0.1875]`) for ACT (`40.0%` vs. `32.0%`) and `+0.0534` (`[-0.0031, +0.1141]`) for Diffusion (`0.9440` vs. `0.8906`), isolating proprioceptive latency from camera latency.
- **Gaussian pixel noise (`noise_std=15.0`) exposes a `+46.0 pp` architectural gap:** Diffusion (`52.0%`, `0.9422`, McNemar $p=0.263$ vs. clean) barely degrades — benefiting from `n_obs_steps=2` temporal averaging across two noisy frames, `GroupNorm` + `SpatialSoftmax` keypoints trained with `RandomCrop(84, 84)`, and iterative denoising — whereas ACT (`n_obs_steps=1`, ImageNet `FrozenBatchNorm2d` dense feature tokens) collapses to `6.0%` (`0.6149`, Diffusion vs. ACT McNemar $p=2.38\times10^{-7}$).
- **Dynamic `24×24` black occlusion (`occlusion_px=24`) breaks both policies (`0.0%` / `0.0%`):** Neither model saw cutout/random-erasing augmentation during training, and PushT's white `(255, 255, 255)` background contains zero black objects. A pure-black `(0, 0, 0)` square introduces an extreme out-of-distribution edge contrast that hijacks Diffusion's learned-from-scratch `SpatialSoftmax` keypoints (`0.1535` avg max reward vs. ACT's `0.2848`, $\Delta=-0.1313\;[-0.1968, -0.0714]$).

---

## 6. Automated Reporting, CPU-Only CI & Colab Packaging (Slice 6)

### 6.1 Preventing `uv run` from stripping `--extra cpu` in GitHub Actions CI
- **Symptom / Risk:** Running `uv sync --frozen --extra cpu --group dev` followed by a bare `uv run ruff ...` or `uv run pytest ...` causes `uv` to re-sync the virtual environment back to default extras (without `--extra cpu`), stripping `torch+cpu` and attempting to pull default PyPI CUDA wheels (~3+ GB) on GitHub's CPU-only runner.
- **Root Cause & Narrowing:** `uv run` automatically reconciles `.venv` against the extras passed on its own command line unless `--no-sync` (or matching `--extra cpu`) is specified.
- **Fix:** In `.github/workflows/ci.yml`, execute `uv sync --frozen --extra cpu --group dev` once with `astral-sh/setup-uv@v7` (`enable-cache: true`), then invoke every subsequent step with `uv run --no-sync ...`, plus an explicit CI assertion verifying `'+cpu' in torch.__version__`, `'pygame-ce'` installed, and neither `'torchcodec'` nor `'pygame'` present in installed distributions.
- **Verification:** Simulated the full workflow locally in an isolated venv (`UV_PROJECT_ENVIRONMENT=/tmp/pusht-ci-venv`): resolved only `83` packages (`torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, zero CUDA/torchcodec/pygame), and passed `ruff check`, `ruff format --check`, `ty check`, and all 19 CPU tests (`pytest -m "not gpu"`).

### 6.2 `pip` in Google Colab ignores `[tool.uv] exclude-dependencies = ["pygame"]`
- **Symptom / Risk:** Locally and in CI, `uv` honors `[tool.uv] exclude-dependencies = ["pygame"]` in `pyproject.toml`, preventing `gym-pusht==0.1.8`'s `pygame` dependency from overwriting `pygame-ce`. In Google Colab, `pip install "git+https://..."` ignores `[tool.uv]` sections, installing both `pygame` and `pygame-ce` into the same `site-packages/pygame/` namespace.
- **Fix:** Core `[project] dependencies` exclude `lerobot[pusht]` / `lerobot[dataset]` / `torchcodec` so Colab skips video-decoding ABI issues automatically, and Cell 2 of `notebooks/demo_eval.ipynb` explicitly runs `pip uninstall -y pygame` followed by `pip install --force-reinstall --no-deps "pygame-ce>=2.5.8,<2.6.0"` after setting `SDL_VIDEODRIVER=dummy`.

### 6.3 Same-seed multi-policy comparison GIFs & visual figure QA
- **Detail:** Single-run `best/median/worst` GIFs select different seeds per model (`seed2` for BC-MLP, `seed13` for ACT, etc.). Generated three dedicated same-seed composite GIFs (`comparison_clean_seed29.gif`, `comparison_delay3_seed14.gif`, `comparison_noise15_seed13.gif`) for the `README.md` lead, and visually audited every rendered PNG in `assets/` to eliminate tick/annotation/legend collisions (wrapping `BC-MLP` / `ACT c=100` labels, separating `DDIM-20` vs. `DDPM-100` Pareto callouts, and moving the Panel A staleness legend to `upper right`).

### 6.4 Colab `metadata.widgets` breaking GitHub notebook rendering & `gh` OAuth `workflow` scope
- **Symptom 1 (GitHub push):** Initial `gh repo create --push` failed with `refusing to allow an OAuth App to create or update workflow .github/workflows/ci.yml without workflow scope` because the local `gh` OAuth token held `repo, gist, read:org` without `workflow`. Switching the remote to SSH (`git@github.com:RutamBhagat/pusht-imitation-bench.git`) pushed `main` cleanly and triggered `CI (CPU-Only)`, which passed in `70s`.
- **Symptom 2 (Colab `.ipynb` → GitHub rendering):** Executing `notebooks/demo_eval.ipynb` on a Colab Tesla T4 runtime (`PyTorch 2.14.1+cu130`, 6/6 cells passed with zero `torchcodec`/`pygame` errors: `Diffusion DDIM-20` `4/5` vs. `ACT` `1/5` clean; `1/5` vs. `0/5` at `obs_delay=2`) injected `metadata.widgets` and `application/vnd.jupyter.widget-view+json` outputs from `huggingface_hub` download progress bars—which causes GitHub's nbconvert renderer to reject the notebook with *"the 'state' key is missing from 'metadata.widgets'"*.
- **Fix:** Stripped `metadata.widgets` and `widget-view+json` progress-bar outputs before committing the executed `notebooks/demo_eval.ipynb` (`1.72 MB`) while preserving all stdout streams, the rendered Markdown summary table, and all 4 base64 inline rollout GIFs.

---

## 7. Inference-Time Real-Time Chunking (RTC) for $\epsilon$-Prediction Diffusion (Slice 7)

### 7.1 LeRobot v0.7.1 `RTCProcessor` Flow-Matching-only scope & detached-forward VJP bug
- **Symptom / Risk:** Upstream `lerobot/policies/rtc/modeling_rtc.py` (`RTCProcessor`) is written exclusively for Flow-Matching velocity policies (`x1_t = x_t - time * v_t`), is not wired into `DiffusionPolicy` (`huggingface/lerobot` [#3869](https://github.com/huggingface/lerobot/issues/3869)), and contains a subtle autograd bug on lines 211–218:
  ```python
  with torch.enable_grad():
      v_t = original_denoise_step_partial(x_t)
      x_t.requires_grad_(True)
      x1_t = x_t - time * v_t
      ...
      correction = torch.autograd.grad(x1_t, x_t, grad_outputs)[0]
  ```
  Because `x_t.requires_grad_(True)` is called *after* `original_denoise_step_partial(x_t)`, `v_t` is detached from `x_t`, zeroing out the network Jacobian $\partial v_\theta / \partial x_t$. In VP-diffusion ($\hat{x}_0 = (x_t - \sqrt{1-\bar{\alpha}_t}\epsilon_\theta)/\sqrt{\bar{\alpha}_t}$), a detached U-Net fails in two ways: (1) it leaves $\partial \hat{x}_0 / \partial x_t = \frac{1}{\sqrt{\bar{\alpha}_t}} I$ (`16×` too large at `t=95` instead of cancelling via Tweedie's MMSE Jacobian $\approx \sqrt{\bar{\alpha}_t} I$), and (2) it propagates **zero** gradient across the 1D Conv U-Net receptive field into unconstrained future timesteps (`W == 0`).
- **Sources:**
  - Installed `lerobot/policies/rtc/modeling_rtc.py` (v0.7.1) and `huggingface/lerobot` [#3869](https://github.com/huggingface/lerobot/issues/3869)
  - Black, Galliker & Levine, *Real-Time Execution of Action Chunking Flow Policies* (NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339); [`Physical-Intelligence/real-time-chunking-kinetix`](https://github.com/Physical-Intelligence/real-time-chunking-kinetix))
  - Song et al., *Pseudoinverse-Guided Diffusion Models for Inverse Problems* ($\Pi\text{GDM}$, ICLR 2023)
- **Fix:** Implemented `sample_guided_ddim()` and `DiffusionRTCController` in `src/pusht_bench/rtc.py` setting `x_in = sample.detach().requires_grad_(True)` *before* invoking `unet(x_in, t_batch, global_cond=cond)` and computing exact VP score-to-$\epsilon$ $\Pi\text{GDM}$ guidance.
- **Verification:** `test_pigdm_autograd_vjp_propagates_through_unet_and_zero_guidance_matches_ddim` in `tests/test_rtc.py` explicitly compares true VJP against the detached-U-Net bug, asserting non-zero gradients on `W[8] == 0.0` future indices (`> 1e-4` vs. `0.0` for detached) and bit-identical output when `prev_chunk=None` or `max_guidance_weight=0.0`.

### 7.2 VP-DDIM $\epsilon$-space score guidance vs. direct $x_{t-1}$ step guidance
- **Diagnostic Probe:** Before running closed-loop rollouts, we probed two $\Pi\text{GDM}$ VP-DDIM formulations on a real PushT chunk transition (`seed=1000`, `d=2`, `DDIM-20`):
  1. **VP score-to-$\epsilon$ guidance (`DDIMScheduler.step` native):** With posterior variance $r_t^2 = 1 - \bar{\alpha}_t$, $\nabla_{x_t}\log p_t(y\mid x_t) = r_t^{-2} g$, yielding $\tilde{\epsilon}_\theta = \epsilon_\theta - w_t\,g$ with clipped weight $w_t = \min\!\left(\beta,\, \frac{1}{\sqrt{1 - \bar{\alpha}_t}}\right)$ passed directly into `DDIMScheduler.step`. On a real transition, seam jump dropped **-52% to -57%** (`0.0686 → 0.0329` at $\beta=2.5$, `0.0295` at $\beta=5.0$) while keeping actions strictly on-manifold (`[-0.53, 0.66]`), and only started over-steering above $\beta=10.0$ (`0.0432`), matching Black et al. Appendix A.2.
  2. **Direct $x_{t-1}$ step (`x_{t-1} += β√ᾱ_t g`, Song et al. Alg. 1):** At $\beta \in [1.0, 5.0]$, clamping the prefix directly on the final `t=0` step drove prefix error to `0.0118` *without* letting the U-Net smooth the adjacent future step `start + d`, actually **increasing** chunk-boundary jump from `0.0686` → `0.0966–0.1174`.
- **Decision:** Adopted native VP $\epsilon$-space score guidance (`pigdm_guidance_weight`) in `src/pusht_bench/rtc.py`.

### 7.3 `torch.inference_mode()` autograd incompatibility & non-tensor preprocessed keys
- **Symptom 1 (`torch.inference_mode()`):** `eval_harness.py`'s existing `_select_action_step` wrapped policy calls in `with torch.inference_mode():`. Inside `inference_mode()`, `torch.enable_grad()` cannot record autograd graphs on inference tensors.
  - **Fix:** Bypassed `torch.inference_mode()` when `rtc_controller is not None` (outer loop uses `torch.no_grad()`, inside which `torch.enable_grad()` cleanly constructs the U-Net VJP graph).
- **Symptom 2 (`AttributeError: 'float' object has no attribute 'detach'`):** During the first GPU sanity check of `DiffusionRTCController(mode="sync", inference_delay=2)`, `_clone_obs_dict` assumed every key in the preprocessed observation dictionary was a `Tensor`, failing on non-tensor metadata preserved by LeRobot's preprocessor pipeline.
  - **Fix:** Guarded cloning with `v.detach().clone() if isinstance(v, Tensor) else v`, after which `sync d=2` matched Slice 5's `stress_diffusion_delay2_both.json` to `diff = 0.00e+00` across seeds `0..2` (and across all 50 seeds `0..49`: `48.0%`, `0.8906`).

### 7.4 Leak-free validation calibration (`seeds 1000..1009`) & closed-loop `N=50` RTC findings
- **Validation Calibration (`d=2, 3` on disjoint seeds `1000..1009`):** Sweeping $\beta \in \{1.0, 2.5, 5.0\}$ on `1000..1009` before touching `0..49` yielded mean validation success: **`β=1.0` (`75.0%`, `80%`/`70%`)** > `β=5.0` (`55.0%`, `50%`/`60%`, highest reward `0.9587` and lowest jump `14.58`/`17.06 px`) > `β=2.5` (`50.0%`, `40%`/`60%`), vs. `async_naive` (`60.0%`), `sync` (`50.0%`), and `async_repaint` (`40.0%`). Locked `β = 1.0` strictly from validation success before running `0..49`.
- **50-Seed Benchmark Takeaways (`0..49`, frozen `DDIM-20` EMA, `s=8`):**
  - **Eliminates delay-induced collapse:** `Async ΠGDM RTC (β=1.0)` holds success flat at **`70.0% / 68.0% / 72.0%`** across `d = 1, 2, 3`, beating `Sync Delayed` (`50.0% / 48.0% / 32.0%`) by **`+40.0 pp`** at `d = 3` (`23/3` discordant wins, McNemar $p = 8.80 \times 10^{-5}$, $\Delta\text{reward} = +0.1097\;[+0.0401, +0.1810]$) and beating `Async Naive` (`72.0% / 64.0% / 52.0%`) by **`+20.0 pp`** at `d = 3` ($p = 0.0525$) while cutting near-misses in half (`20%` vs `40%`) and reducing chunk-boundary jump (`-1.19 px [-2.04, -0.32]` at `d=3`; `-1.11 px [-1.89, -0.35]` at `d=2`).
  - **Why `Sync d=1` has a smaller raw jump (`7.43 px`) than `Async d=1` (`13.12 px`):** Under `d=1` synchronous lag, the delayed policy replans from a 1-step stale state and outputs a lagged position closer to the agent's just-executed position rather than advancing cleanly ahead; as delay grows to `d=3`, stale overshoots flip this (`Sync 20.96 px` vs. `ΠGDM RTC 19.17 px`, $\Delta = -2.20\text{ px}\;[-3.60, -0.73]$).
  - **VJP latency overhead (`1.97×`):** Backpropagating through the 76M 1D U-Net across all 20 DDIM steps raises chunk-query p95 latency from `46.9 ms` (`Sync`/`Async Naive`) and `51.7 ms` (`RePaint`, `1.10×`) to **`92.2–92.6 ms`** (`1.97×`) — still inside the `100 ms` 10 Hz control tick, though with only `~7 ms` headroom.

---

## 8. Multi-Seed Training Replication & Hierarchical Variance Audit (Slice 8)

### 8.1 `lerobot-train` shifts periodic validation seeds with `cfg.seed` (`start_seed=cfg.seed`)
- **Symptom / Risk:** Inspecting `lerobot/scripts/lerobot_train.py` before launching multi-seed training revealed that built-in periodic evaluation calls `eval_policy_all(..., start_seed=cfg.seed)`. Consequently, training with `--seed=1001` evaluates periodic checkpoints on episodes `1001..1010` and `--seed=1002` evaluates on `1002..1011`, rather than the fixed disjoint validation set `1000..1009` used by `seed=1000` (confirmed directly in the `seed=1002` training log's `per_episode` output).
- **Fix:** Kept all 4 multi-seed YAML recipes (`configs/act_c20_a8_noaug_seed{1001,1002}.yaml`, `configs/diffusion_pusht_seed{1001,1002}.yaml`) bit-identical to `seed=1000` in every hyperparameter, and performed checkpoint selection offline via `evaluate_policy()` strictly on the fixed disjoint validation set `1000..1009` across every saved milestone (`010000..060000` for ACT; `025000..100000/pretrained_model_ema` with `DDPM-100` for Diffusion):
  - **ACT `seed=1001`:** `060000` (`50.0%`, `0.9097` reward) > `050000` (`40.0%`, `0.6984`) > `040000` (`20.0%`).
  - **ACT `seed=1002`:** `060000` (`40.0%`, `0.7849` reward) > `050000` (`30.0%`, `0.8405`) = `030000` (`30.0%`, `0.7752`).
  - **Diffusion EMA `seed=1001`:** `100000` (`80.0%`, `0.9593` reward) > `050000` (`70.0%`, `0.9678`) > `075000` (`60.0%`).
  - **Diffusion EMA `seed=1002`:** `050000` (`60.0%`, `0.9944` reward) > `100000` (`60.0%`, `0.9532`) > `025000`/`075000` (`40.0%`).

### 8.2 Two-way crossed hierarchical bootstrap vs. flat pooled bootstrap & `K = 3` statistical caveat
- **Design Rationale:** Evaluating $K = 3$ independent training seeds on the exact same $N = 50$ PushT initial-condition seeds yields a $K \times N$ **crossed random-effects** matrix ($Y_{k,j} = \mu + \alpha_k + \beta_j + \epsilon_{k,j}$), with true grand-mean variance $\text{Var}(\bar{Y}) = \sigma_\alpha^2 / K + \sigma_\beta^2 / N + \sigma_\epsilon^2 / (KN)$.
  - A flat bootstrap pooling all `150` rollouts ignores training-seed clustering ($\alpha_k$) and severely underestimates CI width (pseudo-replication).
  - Resampling eval seeds independently inside each drawn training seed underestimates the shared initial-pose variance ($\sigma_\beta^2 / N$) by a factor of $K$.
  - Resampling Level 1 ($K$ training seeds with replacement) and Level 2 ($N$ matched eval seeds jointly with replacement) in `hierarchical_bootstrap_summary()` matches the exact crossed variance structure, while `hierarchical_diff_bootstrap_ci()` pairs Level 1 (`paired_training_seeds=True`) *only* when comparing identical checkpoints across two eval regimes (e.g., `DDIM-20` vs. `DDPM-100`) and resamples Level 1 independently (`paired_training_seeds=False`) across distinct architectures (`Diffusion` vs. `ACT`).
- **Sources:**
  - Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice* (`rliable`, NeurIPS 2021, [arXiv:2108.13264](https://arxiv.org/abs/2108.13264); [`google-research/rliable`](https://github.com/google-research/rliable))
  - Saravanan et al., *Application of the hierarchical bootstrap to multi-level data in neuroscience* (*Neuron* 2020)
- **Honest $K = 3$ Caveat:** With $K = 3$ training seeds, Level-1 resampling draws from only $\binom{2K - 1}{K} = \binom{5}{3} = 10$ unique training-seed multisets. Accordingly, we report every single training seed (`1000 / 1001 / 1002`), sample `Mean ± SD`, `rliable` IQM (`scipy.stats.trim_mean(..., 0.25)` over 150 rollouts), and hierarchical 95% CIs transparently as descriptive uncertainty intervals.
- **Verification:** `tests/test_multiseed_stats.py` verifies IQM exactness against `scipy.stats.trim_mean`, proves hierarchical CI width exceeds flat pooled bootstrap by `>3.5×` under pure between-seed variance, and confirms shared eval-difficulty cancellation.

### 8.3 Multi-seed audit revises the single-seed `DDIM-20 == DDPM-100` tie & exposes deterministic `DDIM (η=0)` sticking
- **Key Empirical Discovery:** On `seed=1000` alone, `DDIM-20` (`64.0%`, `0.9890`) tied `DDPM-100` (`64.0%`, `0.9772`, `p = 1.0`). Across `K = 3` training seeds (`150` rollouts each), a materially sharper picture emerged:
  - **Stochastic `DDPM-100` is rock-solid across training seeds:** `64% / 72% / 70%` (**`68.7% ± 4.2%`**, IQM **`0.9996`**), decisively beating ACT (`44% / 54% / 48%` → **`48.7% ± 5.0%`**) by **`+20.0 pp [+6.0, +34.7]`** (`P(A > B) = 99.7%`).
  - **Deterministic `DDIM` (`η = 0`) exhibits `2.4×–3.2×` higher cross-seed variance:** `DDIM-20` scores `64% / 44% / 56%` (**`54.7% ± 10.1%`**, `-14.0 pp [-32.7, +6.0]` vs. `DDPM-100`) and `DDIM-10` scores `60% / 36% / 58%` (**`51.3% ± 13.3%`**), yet both preserve nearly identical continuous reward (`0.9457` and `0.9410` vs. `0.9518`, Δ `-0.0060 [-0.0503, +0.0300]`, IQM `0.9950` vs. `0.9996`).
  - **Implicit stochastic dithering under `noise σ = 15`:** Across all 3 seeds, ACT collapses uniformly (`6% / 10% / 0%` → **`5.3% ± 5.0%`**), whereas Diffusion `DDIM-20` achieves **`58.0% ± 6.0%`** (`52% / 58% / 64%`, `+52.7 pp [+38.7, +66.0]`, `P = 100.0%` over ACT) — *outperforming* clean `DDIM-20` on both `seed=1001` (`44% → 58%`) and `seed=1002` (`56% → 64%`). Mechanistically, deterministic `DDIM (η = 0)` lacks `DDPM`'s intermediate Langevin noise and can stall on symmetric contact equilibria just below PushT's 95% coverage cliff; small zero-mean pixel noise perturbs the conditioning slightly enough to break sticking while `GroupNorm` + `n_obs_steps=2` + `RandomCrop` reject corruption cleanly.

### 8.4 Exact checkpoint resume after server restart (`diffusion_pusht_seed1001`)
- **Event:** A harness server restart terminated `diffusion_pusht_seed1001` shortly after checkpoint `050000` was written (`outputs/diffusion_pusht_seed1001/checkpoints/last -> 050000`).
- **Fix & Verification:** Resumed directly via `lerobot-train --resume=true --config_path=outputs/diffusion_pusht_seed1001/checkpoints/last/pretrained_model/train_config.json`, which verified and restored `training_step.json` (`50000`), `ema_state.safetensors`, `optimizer_state.safetensors`, `scheduler_state.json` (cosine LR schedule), `rng_state.safetensors`, and `EpisodeAwareSampler` epoch/offset cleanly through step `100000` (`DDPM-100` `72.0%` on `0..49`).

