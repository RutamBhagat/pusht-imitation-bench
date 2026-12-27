# `pusht-imitation-bench`

[![CI (CPU-Only)](https://github.com/RutamBhagat/pusht-imitation-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/RutamBhagat/pusht-imitation-bench/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RutamBhagat/pusht-imitation-bench/blob/main/notebooks/demo_eval.ipynb)

Controlled, seed-locked closed-loop benchmark comparing **Single-Step Behavioral Cloning (BC-MLP with SpatialSoftmax)**, **Action Chunking with Transformers (ACT)**, and **Diffusion Policy (EMA)** on `lerobot/pusht` (`gym-pusht==0.1.8`, `lerobot==0.7.1`). Every policy is trained natively from scratch on the same dataset and evaluated across **identical fixed seeds (`N = 50`, seeds `0..49`)** with deterministic per-episode PyTorch RNG seeding, dual latency telemetry (worst-case chunk-query p95 vs. amortized step latency), paired significance testing (McNemar exact + 10,000-resample paired bootstrap), and matched-cadence deployment perturbation stress-tests.

---

## Side-by-Side Closed-Loop Rollouts (Matched Seeds)

### Clean Rollout Comparison (`seed = 29`)
`BC-MLP (r=0.90, fail)` vs. `ACT c=20, a=8 (r=0.97, near-miss)` vs. `Diffusion EMA DDIM-20 (success in 121 steps)`

![Clean side-by-side comparison on seed 29](assets/rollouts/comparison_clean_seed29.gif)

### Deployment Perturbation Comparisons (Matched Replanning Cadence `n_action_steps = 8`)

| 300 ms End-to-End Delay (`obs_delay=3, both`, `seed=14`) | Gaussian Pixel Noise (`σ=15`, `seed=13`) |
| :---: | :---: |
| ![Delay=3 comparison on seed 14](assets/rollouts/comparison_delay3_seed14.gif) | ![Noise=15 comparison on seed 13](assets/rollouts/comparison_noise15_seed13.gif) |

*(Additional best/median/worst rollouts—including `[Ground Truth | Policy View]` stress-test composites—are stored under [`assets/rollouts/`](assets/rollouts/).)*

---

## Experimental Design & Key Findings

1. **Generative action chunking decisively outperforms deterministic chunking and single-step BC on multimodal PushT:** With matched `n_action_steps=8` (0.8 s replanning cadence), **Diffusion Policy EMA (`DDIM-20`)** reaches **64.0%** `[50.1%, 75.9%]` success (`0.9890` avg max reward, **0% failures below `0.85`**) vs. **44.0%** `[31.2%, 57.7%]` for **ACT (`c=20, a=8`)** (+20.0 pp, McNemar `p = 0.0414`, paired bootstrap Δreward `+0.1705 [+0.0931, +0.2530]`) and **12.0%** `[5.6%, 23.8%]` for fair **`SpatialSoftmax` BC-MLP** (McNemar `p = 2.56e-6`).
2. **ACT's performance is governed by action-chunk horizon & receding-horizon replanning—not photometric augmentation:** Shrinking ACT from LeRobot's default `c=100, a=100` (**0.0%**) to `c=20, a=8` (**44.0%**) yields a +44.0 pp jump (McNemar `p = 4.77e-7`). Adding absolute-action-safe photometric-only augmentation (`RandomAffine` omitted) produces no statistically significant difference (**38.0%** vs. **44.0%**, `p = 0.7011`). An eval-time replanning sweep on the same `c=20` checkpoint reveals a sharp inverted-U: `a=20` (**14.0%**, open-loop drift) → `a=8` (**44.0%**) → `a=1` (**0.0%**, per-step multimodal dithering) → `a=1 + TE=0.01` (**10.0%**).
3. **Amortized latency hides real-time control-tick violations; `DDIM-20` achieves Pareto optimality:** `DDPM-100` (`64.0%`) looks real-time under amortized latency (`29.24 ms/step`), yet blocks the 10 Hz control loop for **`229.19 ms` p95** every 8th step (2.3× over the 100 ms tick budget). Switching the same EMA checkpoint to true `DDIM-20` preserves **`64.0%`** success (`0.9890` avg max reward) at **`46.86 ms` p95** (**4.9× faster**, well inside 100 ms), while `DDIM-10` reaches **`60.0%`** at **`24.12 ms` p95** (**9.5× faster**).
4. **Deployment perturbations expose distinct failure modes across architectures:**
   - **Observation staleness (`k = 0..3` steps, `0–300 ms`, inducing `k` to `k+7` steps effective chunk staleness):** Both models degrade monotonically, with Diffusion EMA retaining a +24.0 pp lead at `k=3` (`32.0%` vs. ACT `8.0%`, McNemar `p = 0.0018`). ACT's near-miss rate surges from `28%` to `62%` due to fine-alignment overshoot right below PushT's 95% coverage threshold. Keeping fresh proprioception (`delay=2, vision-only`) recovers `+0.0980 [+0.0133, +0.1859]` avg max reward for ACT (`40.0%` vs. `32.0%`).
   - **Gaussian sensor noise (`σ = 15`):** Exposes a **+46.0 pp** architectural gap—Diffusion EMA (`52.0%`, `p = 0.2632` vs. clean) benefits from `n_obs_steps=2` temporal averaging, `GroupNorm`, and `RandomCrop(84, 84)`, whereas single-frame ImageNet `FrozenBatchNorm2d` ACT collapses to `6.0%` (McNemar `p = 2.38e-7`).
   - **Dynamic `24×24` black occlusion:** Breaks both policies (`0.0% / 0.0%`), demonstrating severe out-of-distribution sensitivity without cutout/random-erasing augmentation (`0.2848` ACT vs. `0.1535` Diffusion avg max reward).
5. **Inference-time $\Pi\text{GDM}$ Real-Time Chunking (RTC) eliminates delay-induced collapse with zero retraining:** Applying soft-masked $\Pi\text{GDM}$ prefix guidance directly to our frozen `DDIM-20` EMA checkpoint (`s = 8`, validation-calibrated `β = 1.0`, `exp` mask) recovers **`+40.0 pp`** over synchronous delayed execution at `d = 3` (`300 ms`: **`72.0%`** vs. `32.0%`, McNemar `p = 8.80e-5`, Δreward `+0.1097 [+0.0401, +0.1810]`) and **`+20.0 pp`** over unguided asynchronous stitching (`52.0%`, `p = 0.0525`), holding success flat across `d = 1..3` (`70.0% → 68.0% → 72.0%`) while reducing chunk-boundary action jumps vs. `Async Naive` (`-1.19 px [-2.04, -0.32]` at `d = 3`). Hard RePaint prefix replacement (`58.0–64.0%`) smooths boundaries further (`16.90 px` at `d = 3`) at low overhead (`51.7 ms` p95) but trails soft-masked $\Pi\text{GDM}$ RTC by `-6 to -12 pp` across all delays. Backpropagating VJPs through the 1D U-Net increases chunk-query p95 latency by **`1.97×`** (`46.9 ms → 92.2–92.6 ms`), staying just inside the 10 Hz (`100 ms`) real-time budget.

---

## Quantitative Results

All numbers below are generated directly from committed [`results/*.json`](results/) via `uv run pusht-bench report --print-markdown` (zero hand-typed entries). Success is recorded strictly from `gym-pusht`'s `info["is_success"]` (`coverage > 0.95`, i.e., normalized `max_reward == 1.0`), and **Near-Miss Rate** measures `(not success) and (max_reward >= 0.85)` (`80.8%–95.0%` coverage).

### Core Benchmark Results (`N = 50` Matched Seeds: `0..49`)

| Policy | Success Rate (95% Wilson CI) | Avg Max Reward (Cov) | Near-Miss (≥0.85) | Chunk Query p50 / p95 | Amortized / Step |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BC-MLP (SpatialSoftmax) | **12.0%** [5.6%, 23.8%] | 0.6088 (57.8%) | 30.0% | 0.99 / 1.02 ms | 1.00 ms |
| ACT (c=100, a=100) | **0.0%** [0.0%, 7.1%] | 0.5032 (47.8%) | 20.0% | 2.70 / 3.12 ms | 0.41 ms |
| ACT (c=20, a=8, no aug) | **44.0%** [31.2%, 57.7%] | 0.8185 (77.8%) | 28.0% | 2.63 / 2.74 ms | 0.69 ms |
| ACT (c=20, a=8, photo aug) | **38.0%** [25.9%, 51.8%] | 0.8388 (79.7%) | 40.0% | 2.60 / 2.70 ms | 0.68 ms |
| Diffusion EMA (DDPM-100) | **64.0%** [50.1%, 75.9%] | 0.9772 (92.8%) | 32.0% | 228.87 / 229.19 ms | 29.24 ms |
| Diffusion EMA (DDIM-100) | **46.0%** [33.0%, 59.6%] | 0.9358 (88.9%) | 40.0% | 228.56 / 228.84 ms | 29.15 ms |
| Diffusion EMA (DDIM-20) | **64.0%** [50.1%, 75.9%] | 0.9890 (94.0%) | 36.0% | 46.68 / 46.86 ms | 6.17 ms |
| Diffusion EMA (DDIM-10) | **60.0%** [46.2%, 72.4%] | 0.9569 (90.9%) | 34.0% | 24.02 / 24.12 ms | 3.29 ms |

### ACT Eval-Time Replanning Sweep (`act_c20_a8_noaug`, checkpoint `050000`)

| Setting | Success Rate (95% Wilson CI) | Avg Max Reward (Cov) | Near-Miss (≥0.85) | Chunk Query p50 / p95 | Amortized / Step |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ACT c=20 (`a=20`, open-loop) | **14.0%** [7.0%, 26.2%] | 0.7153 (68.0%) | 48.0% | 2.63 / 2.77 ms | 0.51 ms |
| ACT c=20 (`a=8`, receding) | **44.0%** [31.2%, 57.7%] | 0.8185 (77.8%) | 28.0% | 2.61 / 2.69 ms | 0.68 ms |
| ACT c=20 (`a=1`, per-step) | **0.0%** [0.0%, 7.1%] | 0.2569 (24.4%) | 10.0% | 2.59 / 2.67 ms | 2.60 ms |
| ACT c=20 (`a=1`, `TE=0.01`) | **10.0%** [4.3%, 21.4%] | 0.5720 (54.3%) | 24.0% | 2.65 / 2.72 ms | 2.66 ms |

### Closed-Loop Perturbation Stress-Test (Matched Cadence `n_action_steps = 8`)

| Condition | ACT (c=20, a=8) Success [95% CI] | ACT Reward (NM) | Diffusion DDIM-20 Success [95% CI] | Diffusion Reward (NM) |
| :--- | :---: | :---: | :---: | :---: |
| Clean (`delay=0`) | 44.0% [31.2%, 57.7%] | 0.8185 (28%) | **64.0%** [50.1%, 75.9%] | 0.9890 (36%) |
| Obs Delay `k=1` (100 ms, both) | 30.0% [19.1%, 43.8%] | 0.8285 (46%) | **50.0%** [36.6%, 63.4%] | 0.9433 (38%) |
| Obs Delay `k=2` (200 ms, both) | 32.0% [20.8%, 45.8%] | 0.7418 (30%) | **48.0%** [34.8%, 61.5%] | 0.8906 (28%) |
| Obs Delay `k=3` (300 ms, both) | 8.0% [3.2%, 18.8%] | 0.7521 (62%) | **32.0%** [20.8%, 45.8%] | 0.8455 (36%) |
| Camera Lag `k=2` (vision-only) | 40.0% [27.6%, 53.8%] | 0.8399 (36%) | **48.0%** [34.8%, 61.5%] | 0.9440 (40%) |
| Gaussian Noise (`σ=15`) | 6.0% [2.1%, 16.2%] | 0.6149 (36%) | **52.0%** [38.5%, 65.2%] | 0.9422 (34%) |
| Black Occlusion (`24×24 px`) | 0.0% [0.0%, 7.1%] | 0.2848 (2%) | **0.0%** [0.0%, 7.1%] | 0.1535 (0%) |

### Inference-Time Real-Time Chunking (RTC) Delay Mitigation (Frozen Diffusion EMA DDIM-20, `s=8`, `β=1.0`, `N=50`)

*(Guidance weight `β = 1.0` was selected strictly on disjoint validation seeds `1000..1009` prior to evaluating benchmark seeds `0..49`; zero model retraining.)*

| Execution Mode & Delay | Success Rate (95% Wilson CI) | Avg Max Reward (Cov) | Near-Miss (≥0.85) | Boundary Jump (mean / p95) | Chunk Query p95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sync Delayed (d=0, clean) | **64.0%** [50.1%, 75.9%] | 0.9890 (94.0%) | 36.0% | 10.55 / 26.36 px | 46.75 ms |
| Sync Delayed (d=1) | **50.0%** [36.6%, 63.4%] | 0.9433 (89.6%) | 38.0% | 7.43 / 19.60 px | 46.93 ms |
| Sync Delayed (d=2) | **48.0%** [34.8%, 61.5%] | 0.8906 (84.6%) | 28.0% | 12.68 / 32.84 px | 46.90 ms |
| Sync Delayed (d=3) | **32.0%** [20.8%, 45.8%] | 0.8455 (80.3%) | 36.0% | 20.96 / 50.32 px | 47.03 ms |
| Async Naive (d=1) | **72.0%** [58.3%, 82.5%] | 0.9641 (91.6%) | 22.0% | 13.12 / 34.49 px | 46.90 ms |
| Async Naive (d=2) | **64.0%** [50.1%, 75.9%] | 0.9657 (91.7%) | 30.0% | 17.70 / 50.65 px | 47.02 ms |
| Async Naive (d=3) | **52.0%** [38.5%, 65.2%] | 0.9561 (90.8%) | 40.0% | 20.23 / 56.83 px | 46.82 ms |
| Async RePaint (d=1) | **64.0%** [50.1%, 75.9%] | 0.9659 (91.8%) | 28.0% | 12.70 / 33.76 px | 51.67 ms |
| Async RePaint (d=2) | **58.0%** [44.2%, 70.6%] | 0.9605 (91.2%) | 34.0% | 15.23 / 42.01 px | 51.68 ms |
| Async RePaint (d=3) | **60.0%** [46.2%, 72.4%] | 0.9512 (90.4%) | 30.0% | 16.90 / 46.98 px | 51.61 ms |
| Async PiGDM RTC (d=1, β=1.0) | **70.0%** [56.2%, 80.9%] | 0.9721 (92.4%) | 26.0% | 13.29 / 33.47 px | 92.23 ms |
| Async PiGDM RTC (d=2, β=1.0) | **68.0%** [54.2%, 79.2%] | 0.9553 (90.8%) | 24.0% | 16.65 / 44.60 px | 92.29 ms |
| Async PiGDM RTC (d=3, β=1.0) | **72.0%** [58.3%, 82.5%] | 0.9552 (90.7%) | 20.0% | 19.17 / 55.78 px | 92.64 ms |

### Matched-Seed Paired Statistical Tests (McNemar Exact & 10,000-Resample Paired Bootstrap)

| Comparison (A vs B) | Δ Success (pp) | Discordant (A-only / B-only) | McNemar p-value | Δ Avg Max Reward [95% Bootstrap CI] |
| :--- | :---: | :---: | :---: | :---: |
| Core: Diffusion (DDIM-20) vs ACT (c=20, a=8) | +20.0 pp | 15 / 5 | 0.0414 (`*`) | +0.1705 [+0.0931, +0.2530] |
| Core: Diffusion (DDIM-20) vs BC-MLP | +52.0 pp | 29 / 3 | 2.56e-06 (`***`) | +0.3801 [+0.2812, +0.4801] |
| Core: ACT (c=20, a=8) vs BC-MLP | +32.0 pp | 20 / 4 | 0.0015 (`**`) | +0.2097 [+0.0814, +0.3385] |
| ACT Horizon: c=20, a=8 vs c=100, a=100 | +44.0 pp | 22 / 0 | 4.77e-07 (`***`) | +0.3153 [+0.1931, +0.4356] |
| ACT Aug: Photo-aug vs No-aug (c=20, a=8) | -6.0 pp | 12 / 15 | 0.7011 (`n.s.`) | +0.0203 [-0.0774, +0.1228] |
| ACT Sweep: a=8 vs a=20 (open-loop) | +30.0 pp | 16 / 1 | 2.75e-04 (`***`) | +0.1032 [-0.0038, +0.2098] |
| ACT Sweep: a=8 vs a=1 (per-step) | +44.0 pp | 22 / 0 | 4.77e-07 (`***`) | +0.5616 [+0.4640, +0.6574] |
| Diffusion Sampler: DDIM-20 vs DDPM-100 | +0.0 pp | 12 / 12 | 1.0000 (`n.s.`) | +0.0118 [-0.0063, +0.0356] |
| Diffusion Sampler: DDIM-100 vs DDPM-100 | -18.0 pp | 5 / 14 | 0.0636 (`n.s.`) | -0.0413 [-0.0827, -0.0070] |
| Stress: Diffusion delay=3 vs Clean | -32.0 pp | 3 / 19 | 8.55e-04 (`***`) | -0.1434 [-0.2053, -0.0854] |
| Stress: ACT delay=3 vs Clean | -36.0 pp | 0 / 18 | 7.63e-06 (`***`) | -0.0664 [-0.1370, -0.0025] |
| Stress: Diffusion vs ACT at delay=3 (both) | +24.0 pp | 13 / 1 | 0.0018 (`**`) | +0.0934 [-0.0026, +0.1947] |
| Stress: ACT delay=2 (vision) vs delay=2 (both) | +8.0 pp | 11 / 7 | 0.4807 (`n.s.`) | +0.0980 [+0.0133, +0.1859] |
| Stress: Diffusion noise σ=15 vs Clean | -12.0 pp | 7 / 13 | 0.2632 (`n.s.`) | -0.0468 [-0.0844, -0.0150] |
| Stress: ACT noise σ=15 vs Clean | -38.0 pp | 1 / 20 | 2.10e-05 (`***`) | -0.2036 [-0.3205, -0.0878] |
| Stress: Diffusion vs ACT at noise σ=15 | +46.0 pp | 23 / 0 | 2.38e-07 (`***`) | +0.3273 [+0.2299, +0.4286] |
| RTC: PiGDM vs Sync (d=1) | +20.0 pp | 16 / 6 | 0.0525 (`n.s.`) | +0.0288 [-0.0153, +0.0715] |
| RTC: PiGDM vs Sync (d=2) | +20.0 pp | 16 / 6 | 0.0525 (`n.s.`) | +0.0648 [-0.0066, +0.1327] |
| RTC: PiGDM vs Sync (d=3) | +40.0 pp | 23 / 3 | 8.80e-05 (`***`) | +0.1097 [+0.0401, +0.1810] |
| RTC: Async Naive vs Sync (d=3) | +20.0 pp | 15 / 5 | 0.0414 (`*`) | +0.1105 [+0.0430, +0.1804] |
| RTC: Hard RePaint vs Sync (d=3) | +28.0 pp | 19 / 5 | 0.0066 (`**`) | +0.1057 [+0.0459, +0.1690] |
| RTC: PiGDM vs Async Naive (d=3) | +20.0 pp | 16 / 6 | 0.0525 (`n.s.`) | -0.0008 [-0.0288, +0.0280] |
| RTC: PiGDM vs Hard RePaint (d=3) | +12.0 pp | 15 / 9 | 0.3075 (`n.s.`) | +0.0040 [-0.0449, +0.0494] |

---

## Figures

### Benchmark Comparison & Threshold Sensitivity
![Benchmark Comparison](assets/benchmark_comparison.png)

![Max-Coverage Threshold Sensitivity Curve](assets/reward_ecdf.png)

### Real-Time Latency Pareto, Deployment Perturbations & Real-Time Chunking (RTC)
![Latency vs Success Pareto Frontier](assets/latency_pareto.png)

![Closed-Loop Perturbation Stress-Test](assets/perturbation_robustness.png)

![Inference-Time Real-Time Chunking Delay Mitigation](assets/rtc_delay_mitigation.png)

---

## Pretrained Checkpoints & Engineering Notes

- **Hugging Face Checkpoints (LeRobot v0.7.1 native format with `policy_preprocessor.json` / `policy_postprocessor.json`):**
  - ACT (`c=20, a=8, no aug`, checkpoint `050000`): [`RutamBhagat/pusht-act-c20`](https://huggingface.co/RutamBhagat/pusht-act-c20)
  - Diffusion Policy EMA (`horizon=16, a=8, GroupNorm, down_dims=[256,512,1024]`, checkpoint `050000/pretrained_model_ema`): [`RutamBhagat/pusht-diffusion`](https://huggingface.co/RutamBhagat/pusht-diffusion)
- **Engineering & Debugging Log:** See [`docs/engineering_notes.md`](docs/engineering_notes.md) for primary-source root-cause analyses of every non-obvious issue encountered (downstream `uv` `torchcodec` CPU routing, `gym-pusht`'s `pygame` collision, `DiffusionConfig` unfrozen BatchNorm vs. EMA mismatch, Draccus `None` → `"null"` serialization, cuDNN autotuner parity isolation, and falsifying a `DDIM-100` scheduler-bug hypothesis).

---

## Hardware, Software & Training Provenance

| Component | Exact Version / Configuration |
| :--- | :--- |
| Host OS & GPU | Ubuntu 24.04.5 LTS (`x86_64`), NVIDIA GeForce RTX 5080 (16 GB VRAM, `sm_120`) |
| NVIDIA Driver / CUDA | Driver `595.99.02` (CUDA `13.2`), PyTorch `cu130` wheels |
| Core ML Stack | Python `3.12.3`, `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`, `torchcodec==0.17.0+cpu` |
| Robotics / Sim | `lerobot==0.7.1`, `gym-pusht==0.1.8`, `pygame-ce==2.5.9` (`pygame` excluded via `uv`) |
| Tooling | `uv 0.13.9`, `ruff`, `ty` (`>=1.5,<2`), `pytest`, `pydantic v2`, `scipy` |
| Training Recipes | BC-MLP (`20` epochs, `49 s`); 3× ACT (`60k` steps, `batch_size=32`, `1.92M` samples each, `~17 min/run`); Diffusion EMA (`100k` steps, `batch_size=64`, `76M` U-Net, `52.5 min`). Total GPU budget: **~1.7 hours**. |
| Checkpoint Selection | Strictly selected on disjoint validation seeds (`1000..1009`) prior to evaluating benchmark seeds (`0..49`). |

---

## Reproduction

### 1. Environment Setup (`uv`)
```bash
# GPU training + evaluation (Linux + CUDA 13 driver >= 580.65)
uv sync --extra train --extra cu130 --group dev

# Lightweight CPU-only evaluation, reporting & CI (zero CUDA / torchcodec wheels)
uv sync --frozen --extra cpu --group dev
```

### 2. Training (All Policies Native on `lerobot/pusht`, Zero Trackio/Hub Auto-Sync)
```bash
# Single-step BC-MLP (ResNet18 + 32-keypoint SpatialSoftmax)
uv run --no-sync pusht-bench train-bc-mlp --output-dir outputs/bc_mlp --epochs 20 --batch-size 128

# Unconfounded ACT ablations (matched batch_size=32, 60k steps)
uv run --no-sync pusht-bench train configs/act_c100_default.yaml
uv run --no-sync pusht-bench train configs/act_c20_a8_noaug.yaml
uv run --no-sync pusht-bench train configs/act_c20_a8_photoaug.yaml

# Canonical Diffusion Policy with warmup EMA
uv run --no-sync pusht-bench train configs/diffusion_pusht.yaml
```

### 3. Seed-Locked Evaluation & Perturbation Stress-Tests
```bash
# Clean 50-seed Diffusion DDIM-20 evaluation
SDL_VIDEODRIVER=dummy uv run --no-sync pusht-bench eval \
  outputs/diffusion_pusht/checkpoints/050000/pretrained_model_ema \
  --run-id diffusion_ddim20_clean --noise-scheduler ddim --num-inference-steps 20

# Closed-loop 300 ms observation delay stress-test (matched a=8)
SDL_VIDEODRIVER=dummy uv run --no-sync pusht-bench eval \
  outputs/diffusion_pusht/checkpoints/050000/pretrained_model_ema \
  --run-id stress_diffusion_delay3_both --noise-scheduler ddim --num-inference-steps 20 \
  --obs-delay 3 --delay-mode both

# Inference-time PiGDM Real-Time Chunking (zero retraining, d=3, beta=1.0)
SDL_VIDEODRIVER=dummy uv run --no-sync pusht-bench eval \
  outputs/diffusion_pusht/checkpoints/050000/pretrained_model_ema \
  --run-id rtc_async_pigdm_d3 --noise-scheduler ddim --num-inference-steps 20 \
  --execution-mode async_rtc --inference-delay 3 --rtc-guidance-weight 1.0 --rtc-schedule exp
```

### 4. Regenerate Figures, Tables & Run Checks (CPU-Only)
```bash
uv run --no-sync pusht-bench report
uv run --no-sync ruff check src/ tests/
uv run --no-sync ruff format --check src/ tests/
uv run --no-sync ty check src/ tests/
SDL_VIDEODRIVER=dummy uv run --no-sync pytest -m "not gpu" -v
```

---

## Failure Modes, Limitations & Future Work

- **Multimodal averaging plateau for deterministic policies:** On PushT, pushing the T-block from left vs. right induces genuinely multimodal action distributions. Even with a tuned receding horizon (`c=20, a=8`), deterministic L1-trained ACT plateaus at `44.0%` (`0.8185` avg max reward) and frequently stalls in fine-alignment near-misses (`28–40%`) just below the 95% coverage threshold—whereas score-based Diffusion Policy cleanly models multimodal contact trajectories (`64.0%`, `0.9890` avg max reward).
- **Single training seed vs. 50-seed evaluation variance:** Each recipe is trained with one fixed training seed (`seed=1000`) to fit within a ~2-hour single-GPU budget; all reported confidence intervals and McNemar / paired-bootstrap tests quantify closed-loop rollout variance across 50 matched initial states (`0..49`), not across multiple independent training runs. Furthermore, the non-significant `DDIM-100` (`46%`) vs. `DDPM-100` (`64%`, `p = 0.0636`) gap highlights how N=50 evaluation still carries meaningful variance near PushT's strict binary coverage cliff (`15` `DDIM-100` failures landed in `max_reward ∈ [0.955, 0.997]`).
- **2D planar contact scope:** `gym-pusht` was selected deliberately to isolate action-chunking, multimodal modeling, latency, and closed-loop observation-staleness dynamics with high statistical power and zero hardware/EGL fragility. Extending these stress-tests to 3D bimanual manipulation (e.g., ALOHA / LIBERO) and physical hardware latency remains important future work.
- **Zero-shot occlusion fragility (`0.0%`):** Neither ACT nor Diffusion Policy tolerates unmodeled high-contrast `24×24` black occlusion patches (`0.2848` / `0.1535` avg max reward), motivating explicit random-erasing/cutout augmentation and multi-view redundancy.
- **Inference-time RTC VJP overhead & smoothness-vs-success trade-off:** Slice 7 demonstrates that training-free soft-masked $\Pi\text{GDM}$ Real-Time Chunking (Black, Galliker & Levine, NeurIPS 2025, [`arXiv:2506.07339`](https://arxiv.org/abs/2506.07339); Song et al., ICLR 2023) recovers `+40.0 pp` (`72.0%` vs. `32.0%`, `p = 8.80e-5`) under 300 ms delay on our frozen `DDIM-20` checkpoint without retraining. However, computing U-Net VJPs at every denoising step doubles chunk-query latency (`46.9 ms → 92.6 ms` p95, `1.97×`), leaving little margin inside a 10 Hz (`100 ms`) control tick, and higher guidance clipping (`β = 5.0` on validation) smooths chunk seams further at the cost of increased near-misses compared to `β = 1.0`. Training-time action-prefix conditioning (which amortizes prefix consistency into the denoiser weights with zero inference-time autograd overhead) is the natural follow-up for faster control loops.
