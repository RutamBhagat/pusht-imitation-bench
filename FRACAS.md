# FRACAS: Failure Reporting, Analysis, and Corrective Action

This log records non-obvious failures, silent misconfigurations, and falsified hypotheses from `pusht-imitation-bench`. The codebase runs on `huggingface/lerobot==0.7.1`, `gym-pusht==0.1.8`, PyTorch (`cu130` on RTX 5080 `sm_120`), and `uv`. Each entry states the failure, root cause, corrective action, and verification signal.

[Environment](#1-environment-packaging-and-tooling) | [Evaluation](#2-evaluation-harness-perturbations-and-statistical-integrity) | [ACT](#3-act-training-and-inference-configuration) | [Diffusion](#4-diffusion-policy-training-ema-and-model-sizing) | [RTC](#5-real-time-chunking-rtc-for-diffusion-policy) | [Hypotheses](#6-falsified-hypotheses-and-empirical-failure-analyses)

---

## 1. Environment, Packaging, and Tooling

### F-01: Downstream `uv` Projects Do Not Inherit `torchcodec` CPU Routing

- **Failure**: Installing `lerobot[pusht]` on Linux with `uv` pulls the default PyPI `torchcodec` wheel built against CUDA 13 libraries. That wheel bloats CPU CI and Colab installs or triggers `libtorchcodec` ABI errors during video decoding.

- **Root Cause**: `uv` does not inherit `[tool.uv.sources]` from upstream packages. It also ignores `[tool.uv.sources]` entries for transitive dependencies that the root project omits.

- **Sources**: `huggingface/lerobot` [#3199](https://github.com/huggingface/lerobot/issues/3199), [#4393](https://github.com/huggingface/lerobot/issues/4393), and `astral-sh/uv` [#6830](https://github.com/astral-sh/uv/issues/6830).

- **Corrective Action**: Split lightweight `[project] dependencies` from `[project.optional-dependencies].train` in `pyproject.toml`. Declare `torchcodec` directly in `train` with a Linux marker, route it to `pytorch-cpu`, and set `cpu`/`cu130` conflicts in `[tool.uv]`.

- **Verification**: `uv sync --frozen --extra cpu --group dev --dry-run` resolves `torch+cpu` with zero CUDA or `torchcodec` wheels. Local `--extra train --extra cu130` resolves `torch+cu130` plus `torchcodec+cpu` and decodes `lerobot/pusht` frames cleanly with `_video_backend="torchcodec"`.

### F-02: `gym-pusht` `pygame` Collides With `pygame-ce` Locally and in Colab

- **Failure**: `gym-pusht==0.1.8` requires `pygame<2.7.0,>=2.5.2`, which overwrites `pygame-ce>=2.5.8,<2.6.0` in the same `pygame` import namespace. Headless X11 or Wayland sessions also open GUI windows without an SDL video driver setting.

- **Root Cause**: Locally, `uv` resolves both packages unless `pyproject.toml` excludes `pygame`. In Google Colab, `pip install` ignores `[tool.uv]` exclusion rules completely.

- **Corrective Action**: Add `exclude-dependencies = ["pygame"]` in `pyproject.toml`, pin `pygame-ce>=2.5.8,<2.6.0`, and default `SDL_VIDEODRIVER=dummy` in `src/pusht_bench/cli.py`. In `notebooks/demo_eval.ipynb` Cell 2, run `pip uninstall -y pygame` and reinstall `pygame-ce>=2.5.8,<2.6.0` with `--force-reinstall --no-deps`.

- **Verification**: `uv.lock` contains `pygame-ce==2.5.9` and zero `pygame` entries. Headless `gym_pusht/PushT-v0` rollouts render `rgb_array` frames with zero GUI popups locally and on Colab Tesla T4.

### F-03: `uv run` Strips `--extra cpu` in GitHub Actions CI

- **Failure**: Calling bare `uv run ruff` or `uv run pytest` after `uv sync --frozen --extra cpu --group dev` drops `torch+cpu`. `uv` then tries to download over 3 GB of default CUDA wheels on CPU runners.

- **Root Cause**: `uv run` reconciles `.venv` against its own CLI extras unless the command includes `--no-sync` or `--extra cpu`.

- **Corrective Action**: Sync once in `.github/workflows/ci.yml` with `astral-sh/setup-uv@v7` (`enable-cache: true`), then pass `--no-sync` to every `uv run` step. Add a CI check verifying `'+cpu' in torch.__version__`, `pygame-ce` presence, and `torchcodec`/`pygame` absence.

- **Verification**: Local simulation in `UV_PROJECT_ENVIRONMENT=/tmp/pusht-ci-venv` resolved 83 packages (`torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`). `ruff check`, `ruff format --check`, `ty check`, and all 19 CPU tests (`pytest -m "not gpu"`) passed.

### F-04: LeRobot v0.7.1 Enables Trackio Auto-Sync by Default

- **Failure**: When local Hugging Face CLI auth exists, `lerobot-train` syncs runs to `<user>/lerobot-trackio` by default.

- **Source**: `huggingface/lerobot` [#5217](https://github.com/huggingface/lerobot/issues/5217).

- **Corrective Action**: Inject `--trackio.enable=false` and `--policy.push_to_hub=false` unconditionally inside `TrainRecipe.to_lerobot_cli_args()` in `src/pusht_bench/schemas.py`.

- **Verification**: Unit tests in `tests/test_eval_contract.py`, `tests/test_act_slice3.py`, and `tests/test_diffusion_slice4.py` assert both flags on every recipe.

### F-05: OAuth Workflow Push Rejection and Colab Widget Metadata Rendering Errors

- **Failure**: `gh repo create --push` failed because the OAuth token lacked the `workflow` scope for `.github/workflows/ci.yml`. Executing `notebooks/demo_eval.ipynb` on Colab T4 (`PyTorch 2.14.1+cu130`) also broke GitHub notebook rendering with a missing `state` key error.

- **Root Cause**: The `gh` OAuth token held `repo, gist, read:org` without `workflow`. In Colab, `huggingface_hub` download progress bars injected `metadata.widgets` and `application/vnd.jupyter.widget-view+json` blocks that GitHub `nbconvert` rejects.

- **Corrective Action**: Switch the Git remote to SSH (`git@github.com:RutamBhagat/pusht-imitation-bench.git`). Strip `metadata.widgets` and `widget-view+json` outputs from `notebooks/demo_eval.ipynb` while keeping stdout, the summary table, and 4 inline GIFs.

- **Verification**: SSH push triggered `CI (CPU-Only)`, which passed in 70 s. The committed `1.72 MB` notebook renders cleanly on GitHub with 6/6 executed T4 cells (`Diffusion DDIM-20` `4/5` vs. `ACT` `1/5` clean, and `1/5` vs. `0/5` at `obs_delay=2`).

### F-06: Gaussian Noise GIF Bloat and Unmatched Single-Run Comparison Rollouts

- **Failure**: Exporting 300-frame `[Ground Truth | Policy View]` GIFs with raw `imageio.mimsave(..., fps=10)` for `stress_act_noise15` produced 24 MB across 3 files (`6.6 to 8.6 MB` each). Single-run `best/median/worst` GIFs also selected different seeds per model, preventing direct visual comparison.

- **Root Cause**: Per-pixel Gaussian noise (`noise_std=15.0`) destroys LZW spatial and temporal compression across 256-color dithered GIF palettes. Delay GIFs stayed at `0.9 to 1.2 MB`, and occlusion stayed at `1.8 MB`.

- **Corrective Action**: Add `_write_gif(..., compact=True)` in `src/pusht_bench/eval_harness.py` when `noise_std > 0.0`. Stride every 2nd frame at `duration=200 ms` (`5 fps`, preserving 10 Hz speed and final frame) with 32-color non-dithered `FASTOCTREE` `PIL` quantization (`optimize=True`). Generate same-seed composite GIFs (`comparison_clean_seed29.gif`, `comparison_delay3_seed14.gif`, `comparison_noise15_seed13.gif`) and fix figure label collisions across `assets/`.

- **Verification**: `assets/rollouts/stress_act_noise15` shrank from `24 MB` to `4.5 MB`, and `stress_diffusion_noise15` dropped to `3.6 MB`. Preview frames retained sharp noise speckles and clean ground-truth rendering.

---

## 2. Evaluation Harness, Perturbations, and Statistical Integrity

### F-07: `gym-pusht` Success Requires `max_reward == 1.0`, Not `0.95`

- **Failure**: Treating `max_reward >= 0.95` as task success marks failed episodes as successes.

- **Root Cause**: In `gym_pusht/envs/pusht.py`, `reward = np.clip(coverage / self.success_threshold, 0.0, 1.0)` with `success_threshold = 0.95`, and `terminated = is_success = coverage > 0.95`. Thus `max_reward = 0.97` equals `92.2%` coverage (`is_success = False`), and success occurs only at `max_reward == 1.0`.

- **Corrective Action**: In `src/pusht_bench/eval_harness.py`, record `success` only from `info["is_success"]`, store `max_coverage = max_reward * 0.95`, and define Near-Miss Rate as `(not success) and (max_reward >= 0.85)`.

- **Verification**: `test_pusht_50_seed_deterministic_reset_and_reward_threshold` in `tests/test_eval_contract.py` places the T-block both inside (`coverage > 0.95`, `reward == 1.0`, `is_success == True`) and outside (`0.85 <= coverage <= 0.95`, `reward < 1.0`, `is_success == False`) the goal pose.

### F-08: Global RNG Seeding Breaks Per-Episode Diffusion Reproducibility

- **Failure**: Seeding `env.reset(seed=i)` alone does not reproduce Diffusion Policy rollouts across episode subsets.

- **Root Cause**: Denoising calls `torch.randn` at every replanning step. Upstream `lerobot-eval` calls `set_seed(cfg.seed)` once globally before the episode loop, coupling episode RNG state to execution order.

- **Sources**: `huggingface/lerobot` [#3274](https://github.com/huggingface/lerobot/issues/3274), [#5525](https://github.com/huggingface/lerobot/issues/5525), and `lerobot/scripts/lerobot_eval.py`.

- **Corrective Action**: Default `evaluate_policy()` to `--rng-mode per-episode` (calling `torch.manual_seed(seed)`, `torch.cuda.manual_seed_all(seed)`, and resetting policy and processors before each episode). Keep `--rng-mode global` for parity checks against `lerobot-eval --eval.batch_size=1 --eval.use_async_envs=false`.

- **Verification**: Every 50-seed benchmark run reproduces exact per-seed trajectories, while global mode matches upstream `lerobot-eval`.

### F-09: Cross-Test cuDNN Autotuner Cache Flakes GPU Parity Tests

- **Failure**: Running full `pytest` after adding `tests/test_diffusion_slice4.py` broke `test_eval_harness_matches_lerobot_eval_parity` on `sum_reward` (`3.7535` vs. `3.7866`, `abs=5e-3`). The same test passed in isolation, and `max_reward` stayed within `1e-3`.

- **Root Cause**: `test_diffusion_ddim_override_deterministic_gpu` ran earlier with `torch.backends.cudnn.benchmark = False` and populated the in-process cuDNN kernel cache. Upstream `lerobot-eval` ran in a fresh subprocess with a cold cache, picking different kernels whose `~1e-4` float deltas compounded over `300 x 100` steps.

- **Corrective Action**: Update `test_eval_harness_matches_lerobot_eval_parity` in `tests/test_eval_contract.py` to launch `pusht-bench eval` in its own subprocess, matching `lerobot-eval` cold cuDNN startup.

- **Verification**: Full `pytest tests/ -v` passes 10/10 tests reliably.

### F-10: `ObservationWrapper` Templates Cause Double Resets, Buffer Off-by-One Errors, and Shared RNG

- **Failure**: Common Gymnasium `ObservationWrapper` delay-buffer patterns reset the environment twice, append an extra frame on `reset()`, or draw noise from `self.env.np_random` or global `np.random`.

- **Root Cause**: `Wrapper.reset` delegates directly to `self.env.reset`, so calling both resets twice. In `gym_pusht/envs/pusht.py`, `PushTEnv.reset` uses `self.np_random` for initial poses while `step()` runs deterministic `pymunk` physics, so sharing RNG couples perturbations to simulator state.

- **Sources**:
  - Gymnasium wrapper API ([farama.org](https://gymnasium.farama.org/api/wrappers/)).
  - Real-Time Chunking (Black et al., NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339)) and Delay-Aware Diffusion Policy (DA-DP).

- **Corrective Action**: Subclass `gym.Wrapper` directly in `PerturbedPushTWrapper` (`src/pusht_bench/perturbations.py`). Flush `deque(maxlen=obs_delay + 1)` on every `reset()`, corrupt fresh array copies before buffering, and seed a private per-episode `np.random.Generator` via `SeedSequence([seed, 0x50555348])`.

- **Verification**: Seven parametrized tests in `tests/test_perturbations.py` confirm zero-perturbation bit parity, exact `max(0, t - k)` delay alignment (`k` in `{1, 2, 3}` for `both` and `vision`), zero cross-episode leakage, and simulator immutability.

### F-11: `lerobot-train` Shifts Periodic Validation Seeds With `cfg.seed`

- **Failure**: Built-in periodic evaluation in `lerobot/scripts/lerobot_train.py` calls `eval_policy_all(..., start_seed=cfg.seed)`. Training with `--seed=1001` evaluates `1001..1010` and `--seed=1002` evaluates `1002..1011`, drifting away from the fixed `1000..1009` validation set.

- **Corrective Action**: Keep all multi-seed YAML configs (`configs/act_c20_a8_noaug_seed{1001,1002}.yaml`, `configs/diffusion_pusht_seed{1001,1002}.yaml`) identical to `seed=1000` in every hyperparameter. Select checkpoints offline with `evaluate_policy()` strictly on `1000..1009` across all milestones (`010000..060000` for ACT, and `025000..100000/pretrained_model_ema` with `DDPM-100` for Diffusion).

- **Verification**: Offline validation picked these checkpoints before touching benchmark seeds `0..49`:
  - ACT `seed=1001`: `060000` (`50.0%`, `0.9097`) > `050000` (`40.0%`, `0.6984`) > `040000` (`20.0%`).
  - ACT `seed=1002`: `060000` (`40.0%`, `0.7849`) > `050000` (`30.0%`, `0.8405`) = `030000` (`30.0%`, `0.7752`).
  - Diffusion EMA `seed=1001`: `100000` (`80.0%`, `0.9593`) > `050000` (`70.0%`, `0.9678`) > `075000` (`60.0%`).
  - Diffusion EMA `seed=1002`: `050000` (`60.0%`, `0.9944`) > `100000` (`60.0%`, `0.9532`) > `025000`/`075000` (`40.0%`).

### F-12: Flat Pooled Bootstrap Underestimates Multi-Seed Uncertainty (`K = 3` Crossed Design)

- **Failure**: Pooling all 150 rollouts (`K = 3` seeds x `N = 50` evals) into a flat bootstrap ignores seed clustering. That pseudo-replication shrinks confidence intervals, while independent per-seed eval resampling shrinks shared pose variance by `K`.

- **Analysis**: Evaluating `K` training seeds on identical `N` initial poses forms a crossed random-effects matrix:

```text
Y_{k,j} = mu + alpha_k + beta_j + eps_{k,j}
Var(Y_bar) = sigma_alpha^2 / K + sigma_beta^2 / N + sigma_eps^2 / (K * N)
```

- **Sources**:
  - Agarwal et al., *rliable* (NeurIPS 2021, [arXiv:2108.13264](https://arxiv.org/abs/2108.13264), [`google-research/rliable`](https://github.com/google-research/rliable)).
  - Saravanan et al., *Application of the hierarchical bootstrap to multi-level data in neuroscience* (*Neuron* 2020).

- **Corrective Action**: Resample Level 1 (`K` training seeds) and Level 2 (`N` matched eval seeds jointly) with replacement in `hierarchical_bootstrap_summary()`. In `hierarchical_diff_bootstrap_ci()`, set `paired_training_seeds=True` only for identical checkpoints across eval regimes (`DDIM-20` vs. `DDPM-100`) and `False` across architectures (`Diffusion` vs. `ACT`).

- **Descriptive `K = 3` Caveat**: With `K = 3`, Level-1 resampling draws from only `C(5, 3) = 10` unique training-seed multisets. Report per-seed scores (`1000 / 1001 / 1002`), sample `Mean ± SD`, `rliable` IQM (`scipy.stats.trim_mean(..., 0.25)`), and hierarchical 95% CIs as descriptive intervals.

- **Verification**: `tests/test_multiseed_stats.py` checks IQM exactness against `scipy.stats.trim_mean` and confirms shared eval-difficulty cancellation. It also proves hierarchical CI width exceeds flat bootstrap by `>3.5x` under pure between-seed variance.

---

## 3. ACT Training and Inference Configuration

### F-13: `use_policy_training_preset=True` Silently Overwrites `--optimizer.*` Flags

- **Failure**: Passing `--optimizer.lr=...` to `lerobot-train` has no effect unless `--use_policy_training_preset=false` also appears. Disabling the preset drops the dual param-group AdamW setup that separates the ResNet18 backbone LR from the transformer LR.

- **Root Cause**: In `lerobot/configs/train.py` (`TrainPipelineConfig.validate()`), when `use_policy_training_preset=True` and not resuming, `self.optimizer = active_cfg.get_optimizer_preset()` overwrites CLI `--optimizer.*` flags.

- **Corrective Action**: Set ACT learning rates through policy-level preset fields (`--policy.optimizer_lr=5e-5`, `--policy.optimizer_lr_backbone=1e-5`) in `configs/act_*.yaml`.

- **Verification**: `tests/test_act_slice3.py` parses the generated CLI arguments through `draccus.parse(TrainPipelineConfig, ...)` and confirms both parameter-group LRs.

### F-14: Post-Load `ACTConfig` Edits Bypass `__post_init__` Validation

- **Failure**: Eval-time overrides (`--n-action-steps`, `--temporal-ensemble-coeff`) must edit `ACTConfig` before `ACTPolicy.from_pretrained(path, config=cfg)` so `self._action_queue` and `self.temporal_ensembler` build correctly. Mutating fields after `PreTrainedConfig.from_pretrained()` skips `ACTConfig.__post_init__()` and permits invalid pairs such as `n_action_steps > chunk_size` or `n_action_steps > 1` with temporal ensembling.

- **Corrective Action**: Add explicit bounds and compatibility checks before `from_pretrained` plus post-load assertions on `_action_queue.maxlen`, `temporal_ensembler.chunk_size`, and `temporal_ensemble_coeff` in `src/pusht_bench/eval_harness.py`.

- **Verification**: `test_act_pre_init_eval_overrides` in `tests/test_act_slice3.py` validates both valid overrides and rejected invalid combinations.

### F-15: ACT Under-Converges at 35k Steps (`batch_size=32`)

- **Failure**: The first ACT ablation (`act_c20_a8_noaug`) reached only `24.0%` success (`44.0%` near-miss) at 35k steps while L1 loss still fell linearly (`0.116 -> 0.083 -> 0.069 -> 0.064`).

- **Corrective Action**: `ACTConfig.get_scheduler_preset()` uses constant LR (`None`), and `--resume=true` restores `EpisodeAwareSampler`, RNG, and Adam state. Extend `act_c20_a8_noaug` to `60,000` steps (`1.92M` samples, `~75` epochs, `~17 min` on RTX 5080). Lock all three ACT recipes to `steps: 60000` before training `act_c100_default` and `act_c20_a8_photoaug` to match sample counts.

- **Verification**: `act_c20_a8_noaug` climbed to `44.0%` at `050000` and `42.0%` at `060000`.

---

## 4. Diffusion Policy Training, EMA, and Model Sizing

### F-16: `DiffusionConfig` Default Drift Pairs Unfrozen BatchNorm With EMA, and Draccus Rejects `"None"`

- **Failure**: LeRobot v0.7.1 shifted `DiffusionConfig` defaults to `horizon=64`, `n_action_steps=32`, `crop_shape=None`, `pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1"`, and `use_group_norm=False` (unfrozen `nn.BatchNorm2d`). Pinning `pretrained_backbone_weights: null` in YAML then triggered a second bug: `str(None)` emitted `--policy.pretrained_backbone_weights=None`, which crashed `DiffusionRgbEncoder`.

- **Root Cause**: In `lerobot/optim/ema.py`, `EMA.__init__()` tracks trainable `named_parameters()` only, skipping `BatchNorm2d` `running_mean` and `running_var` buffers and causing train/eval mismatch. Separately, Draccus parses `"None"` as a truthy string rather than Python `None`, requiring `"null"`.

- **Sources**:
  - `huggingface/lerobot` PR [#3202](https://github.com/huggingface/lerobot/pull/3202), PR [#4323](https://github.com/huggingface/lerobot/pull/4323), and `lerobot/diffusion_pusht/config.json`.
  - Chi et al. (`real-stanford/diffusion_policy`, `train_diffusion_unet_hybrid_workspace.yaml`: EMA breaks with BatchNorm and needs GroupNorm).

- **Corrective Action**: Update `_format_cli_value()` in `src/pusht_bench/schemas.py` to emit `"null"` for `None`. Pin `pretrained_backbone_weights: null`, `use_group_norm: true`, and `use_separate_rgb_encoder_per_camera: false` in `configs/diffusion_pusht.yaml`.

- **Verification**: `test_diffusion_recipe_pins_canonical_pusht_and_parses_draccus` passes. EMA checkpoint `050000` reached `90.0%` on validation seeds `1000..1009` and `64.0%` on benchmark seeds `0..49`, matching upstream `lerobot/diffusion_pusht` (`63.8% to 65.4%`).

### F-17: Default 263M U-Net Exceeds GPU Time, Checkpoint Size, and 10 Hz Latency Budgets

- **Failure**: A 100-step RTX 5080 probe (`batch_size=64`, `ema.type=warmup`) showed default `down_dims=[512, 1024, 2048]` (`263M` params) ran at `14.9 step/s` (fp32) and `15.9 step/s` (bf16). Adam and fp32 EMA memory bandwidth projected `~112 min` for 100k steps (over our `<=2.5 h` budget), a `~1.05 GB` checkpoint, and `584 ms` DDPM-100 latency.

- **Analysis**: Original `real-stanford/diffusion_policy` `ConditionalUnet1D` uses `down_dims=[256, 512, 1024]` (`76M` params, still `1.5x` larger than 52M ACT for 2D actions). Probing `[256, 512, 1024]` reached `35.1 step/s` (`0.000 s` dataloader wait, `1.92 GB` VRAM), `227 ms` DDPM-100 latency, and `46 ms` DDIM-20 latency.

- **Corrective Action**: Pin `down_dims: [256, 512, 1024]` in `configs/diffusion_pusht.yaml`.

- **Verification**: Full 100k-step training (`~264` epochs with 4 periodic evals) finished in `52m 29s` with a `291 MB` checkpoint and `64.0%` success. In evaluation, `DDPM-100` (`229 ms` p95) and `DDIM-20` (`47 ms` p95) straddle the `100 ms` 10 Hz tick budget.

### F-18: Server Restart Interrupted Multi-Seed Training (`diffusion_pusht_seed1001`)

- **Failure**: A harness server restart killed `diffusion_pusht_seed1001` right after writing checkpoint `050000` (`outputs/diffusion_pusht_seed1001/checkpoints/last -> 050000`).

- **Corrective Action**: Resume with `lerobot-train --resume=true --config_path=outputs/diffusion_pusht_seed1001/checkpoints/last/pretrained_model/train_config.json`.

- **Verification**: LeRobot restored `training_step.json` (`50000`), `ema_state.safetensors`, `optimizer_state.safetensors`, `scheduler_state.json` (cosine LR), `rng_state.safetensors`, and `EpisodeAwareSampler` state through step `100000` (`DDPM-100` `72.0%` on `0..49`).

---

## 5. Real-Time Chunking (RTC) for Diffusion Policy

### F-19: LeRobot `RTCProcessor` Targets Flow Matching Only and Detaches the Network VJP

- **Failure**: Upstream `lerobot/policies/rtc/modeling_rtc.py` (`RTCProcessor`) supports Flow-Matching velocity policies only (`x1_t = x_t - time * v_t`) and leaves `DiffusionPolicy` unsupported (`huggingface/lerobot` [#3869](https://github.com/huggingface/lerobot/issues/3869)). Lines 211 to 218 also detach the denoiser VJP:

```python
with torch.enable_grad():
    v_t = original_denoise_step_partial(x_t)
    x_t.requires_grad_(True)
    x1_t = x_t - time * v_t
    ...
    correction = torch.autograd.grad(x1_t, x_t, grad_outputs)[0]
```

- **Root Cause**: Calling `x_t.requires_grad_(True)` after `original_denoise_step_partial(x_t)` detaches `v_t` and zeroes `dv_theta / dx_t`. In VP-diffusion (`x0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t)`), a detached U-Net fails in two ways. It leaves `dx0_hat / dx_t = I / sqrt(alpha_bar_t)` (`16x` too large at `t=95` instead of Tweedie MMSE `sqrt(alpha_bar_t) * I`) and sends zero gradient to future steps (`W == 0`).

- **Sources**:
  - Installed `lerobot/policies/rtc/modeling_rtc.py` (v0.7.1) and Song et al. ($\Pi\text{GDM}$, ICLR 2023).
  - Black, Galliker & Levine (NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339), [`Physical-Intelligence/real-time-chunking-kinetix`](https://github.com/Physical-Intelligence/real-time-chunking-kinetix)).

- **Corrective Action**: Implement `sample_guided_ddim()` and `DiffusionRTCController` in `src/pusht_bench/rtc.py`. Set `x_in = sample.detach().requires_grad_(True)` before calling `unet(x_in, t_batch, global_cond=cond)` to compute exact VP score-to-epsilon $\Pi\text{GDM}$ guidance.

- **Verification**: `test_pigdm_autograd_vjp_propagates_through_unet_and_zero_guidance_matches_ddim` in `tests/test_rtc.py` asserts non-zero gradients at `W[8] == 0.0` (`> 1e-4` vs. `0.0` when detached) and bit-identical output when `prev_chunk=None` or `max_guidance_weight=0.0`.

### F-20: Direct `x_{t-1}` Guidance Worsens Chunk Seams vs. VP Epsilon-Space Score Guidance

- **Failure**: Probing Song et al. Algorithm 1 direct step guidance (`x_{t-1} += beta * sqrt(alpha_bar_t) * g`) on PushT (`seed=1000`, `d=2`, `DDIM-20`) raised seam jump from `0.0686` to `0.0966 to 0.1174` across `beta in [1.0, 5.0]`.

- **Root Cause**: Clamping the prefix on the final `t=0` step lowered prefix error to `0.0118`. However, it stopped the U-Net from smoothing the adjacent future step `start + d`.

- **Analysis**: Native VP score-to-epsilon guidance (`DDIMScheduler.step` with `r_t^2 = 1 - alpha_bar_t`, `eps_tilde = eps_theta - w_t * g`, and `w_t = min(beta, 1 / sqrt(1 - alpha_bar_t))`) cut seam jump by `52% to 57%` (`0.0686 -> 0.0329` at `beta=2.5`, `0.0295` at `beta=5.0`). Actions stayed on-manifold (`[-0.53, 0.66]`), and over-steering started only above `beta=10.0` (`0.0432`), matching Black et al. Appendix A.2.

- **Corrective Action**: Adopt native VP epsilon-space score guidance (`pigdm_guidance_weight`) in `src/pusht_bench/rtc.py`.

### F-21: `torch.inference_mode()` Autograd Block, Non-Tensor Obs Keys, and RTC Calibration Diagnostics

- **Failure**: `_select_action_step` wrapped policy calls in `torch.inference_mode()`, which blocks `torch.enable_grad()` from recording U-Net VJPs. Next, `_clone_obs_dict` threw `AttributeError: 'float' object has no attribute 'detach'` on non-tensor metadata from the LeRobot preprocessor.

- **Corrective Action**: Bypass `torch.inference_mode()` when `rtc_controller is not None` (use outer `torch.no_grad()` with inner `torch.enable_grad()`). Guard cloning with `v.detach().clone() if isinstance(v, Tensor) else v`.

- **Verification**: `sync d=2` matched `stress_diffusion_delay2_both.json` to `diff = 0.00e+00` on seeds `0..2` and matched `48.0%` (`0.8906`) across `0..49`.

- **Validation Calibration (`1000..1009`, `d=2, 3`)**: Mean validation success ranked `β=1.0` (`75.0%`: `80%`/`70%`) > `async_naive` (`60.0%`) > `β=5.0` (`55.0%`: `50%`/`60%`, reward `0.9587`, jump `14.58`/`17.06 px`) > `β=2.5` (`50.0%`: `40%`/`60%`) = `sync` (`50.0%`) > `async_repaint` (`40.0%`). We locked `β = 1.0` before touching `0..49`.

- **Jump & Latency Diagnostics (`0..49`)**: At `d=1`, `Sync` showed smaller raw jump (`7.43 px`) than `Async` (`13.12 px`) because stale replanning outputs lagged targets near the agent. By `d=3`, stale overshoots flipped this (`Sync 20.96 px` vs. `PiGDM RTC 19.17 px`, `Δ = -2.20 px [-3.60, -0.73]`). Computing 20-step U-Net VJPs raised chunk-query p95 latency `1.97x` (`46.9 ms` to `92.2 to 92.6 ms`, vs. `51.7 ms` for RePaint), leaving `~7 ms` inside the `100 ms` tick.

---

## 6. Falsified Hypotheses and Empirical Failure Analyses

### F-22: Falsified Hypothesis: `DDIM-100` (`46%`) Did Not Have a Scheduler Clipping Bug

- **Symptom**: On `0..49`, `DDIM-100` scored `46.0%` (`23/50`, reward `0.9358`) vs. `64.0%` (`32/50`) for `DDPM-100` (`0.9772`) and `DDIM-20` (`0.9890`), and `60.0%` for `DDIM-10` (`0.9569`).

- **Falsified Hypothesis**: With `squaredcos_cap_v2` and `timestep_spacing="leading"`, `DDIM-100` starts at `t=99` (`alphas_cumprod[99] = 2.43e-7`, `sqrt(alpha) = 4.9e-4`) vs. `t=95` (`3.88e-3`) for `DDIM-20` and `t=90` (`1.95e-2`) for `DDIM-10`. We suspected `clip_sample=True` at `t=99` with `eta=0` saturated `pred_x0` to `±1` corners.

- **Diagnostic Probe**: Running all five samplers (`DDPM-100`, `DDIM-100/50/20/10`) across 200 samples from identical noise `z_T` showed `0.0%` saturation (`abs > 0.99`). Action distributions stayed nearly identical, and single-step ODE divergence vs. `DDIM-100` stayed tiny: `0.0015` (`DDIM-50`, `~0.4 px`), `0.0061` (`DDIM-20`, `~1.5 px`), and `0.0106` (`DDIM-10`, `~2.7 px`).

- **Actual Cause**: First, `DDIM-100` vs. `DDPM-100` was not significant at `N=50` (McNemar `p = 0.0636`, Wilson CIs `[33.0%, 59.6%]` vs. `[50.1%, 75.9%]`), and 15 failed `DDIM-100` episodes hit `max_reward` in `[0.955, 0.997]` (`76% >= 0.95`, `86% >= 0.85`). Even tied `DDIM-20` vs. `DDPM-100` flipped on `24/50` episodes (`12` each way). Second, 1 to 2 px differences compound over 200+ contact steps, and deterministic `DDIM` (`eta=0`) lacks `DDPM` Langevin noise to escape score drift.

- **Decision**: Report all four samplers openly and use Pareto-optimal `DDIM-20` (`64.0%`, `0.9890`, `46.9 ms` p95) for stress tests.

### F-23: Revised Hypothesis: Multi-Seed Replication Breaks `DDIM-20 == DDPM-100` Parity and Exposes `DDIM (η=0)` Sticking

- **Symptom**: On `seed=1000` alone, `DDIM-20` (`64.0%`, `0.9890`) tied `DDPM-100` (`64.0%`, `0.9772`, `p = 1.0`). Across `K = 3` training seeds (`150` rollouts each), `DDPM-100` stayed consistent at `68.7% ± 4.2%` (`64% / 72% / 70%`, IQM `0.9996`), beating ACT (`48.7% ± 5.0%`, `44% / 54% / 48%`) by `+20.0 pp [+6.0, +34.7]` (`P(A > B) = 99.7%`).

- **Analysis**: Deterministic `DDIM` (`η = 0`) showed `2.4x to 3.2x` higher cross-seed variance: `DDIM-20` scored `54.7% ± 10.1%` (`64% / 44% / 56%`, `-14.0 pp [-32.7, +6.0]` vs. `DDPM-100`) and `DDIM-10` scored `51.3% ± 13.3%` (`60% / 36% / 58%`). Yet continuous reward stayed nearly equal (`0.9457` and `0.9410` vs. `0.9518`, Δ `-0.0060 [-0.0503, +0.0300]`, IQM `0.9950` vs. `0.9996`).

- **Dithering Confirmation (`noise σ = 15`)**: Across 3 seeds, ACT collapsed uniformly (`6% / 10% / 0%` to `5.3% ± 5.0%`), while Diffusion `DDIM-20` reached `58.0% ± 6.0%` (`52% / 58% / 64%`, `+52.7 pp [+38.7, +66.0]`, `P = 100.0%`). `DDIM-20` under pixel noise beat clean `DDIM-20` on `seed=1001` (`44% -> 58%`) and `seed=1002` (`56% -> 64%`). Small zero-mean noise breaks symmetric contact sticking below the 95% coverage cliff, while `GroupNorm`, `n_obs_steps=2`, and `RandomCrop` reject visual corruption.

### F-24: Zero-Shot `24x24` Black Occlusion Hijacks `SpatialSoftmax` Keypoints

- **Failure**: Dynamic `24x24` black patches broke both policies (`0.0% / 0.0%`). Diffusion scored lower avg max reward (`0.1535`) than ACT (`0.2848`, `Δ = -0.1313 [-0.1968, -0.0714]`).

- **Root Cause**: Neither policy trained with cutout or random-erasing augmentation, and the white `(255, 255, 255)` PushT canvas contains zero black objects. A pure-black `(0, 0, 0)` square creates extreme out-of-distribution edge contrast that hijacks the from-scratch `SpatialSoftmax` keypoints in Diffusion.

- **Recommended Action**: Add random-erasing or cutout augmentation during training for future occlusion-hardened recipes.
