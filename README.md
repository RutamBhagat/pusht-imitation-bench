# `pusht-imitation-bench`

[![CI (CPU-Only)](https://github.com/RutamBhagat/pusht-imitation-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/RutamBhagat/pusht-imitation-bench/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RutamBhagat/pusht-imitation-bench/blob/main/notebooks/demo_eval.ipynb)

`pusht-imitation-bench` benchmarks **Single-Step Behavioral Cloning (`BC-MLP` with `SpatialSoftmax`)**, **Action Chunking with Transformers (`ACT`)**, and **Diffusion Policy (`EMA`)** on `lerobot/pusht`.

The suite runs on `gym-pusht==0.1.8` and `lerobot==0.7.1`. It trains every policy from scratch on the same dataset. It evaluates 50 fixed seeds (`0..49`) with deterministic per-episode PyTorch RNG seeding. Each run logs chunk-query p95 latency, amortized step latency, paired statistical tests, and closed-loop perturbation stress tests.

[Rollouts](#side-by-side-closed-loop-rollouts) | [Key Findings](#key-findings) | [Quantitative Results](#quantitative-results) | [Figures](#figures) | [Checkpoints](#pretrained-checkpoints-and-engineering-notes) | [Provenance](#hardware-software-and-training-provenance) | [Reproduction](#reproduction) | [Limitations](#limitations-and-future-work)

---

## Side-by-Side Closed-Loop Rollouts

### Clean Rollout Comparison (`seed = 29`)

`BC-MLP (r=0.90, fail)` vs. `ACT c=20, a=8 (r=0.97, near-miss)` vs. `Diffusion EMA DDIM-20 (success in 121 steps)`

![Clean side-by-side comparison on seed 29](assets/rollouts/comparison_clean_seed29.gif)

### Deployment Perturbation Comparisons (Matched Cadence `n_action_steps = 8`)

| 300 ms End-to-End Delay (`obs_delay=3, both`, `seed=14`) | Gaussian Pixel Noise (`σ=15`, `seed=13`) |
| :---: | :---: |
| ![Delay=3 comparison on seed 14](assets/rollouts/comparison_delay3_seed14.gif) | ![Noise=15 comparison on seed 13](assets/rollouts/comparison_noise15_seed13.gif) |

> [!NOTE]
> Find more best, median, and worst rollouts in [`assets/rollouts/`](assets/rollouts/). That folder also includes `[Ground Truth | Policy View]` stress-test composites.

---

## Key Findings

### 1. Generative Action Chunking Beats Deterministic Baselines

At a matched `n_action_steps=8` (0.8 s replanning cadence), **Diffusion EMA (`DDIM-20`)** reaches **64.0%** `[50.1%, 75.9%]` success. It achieves `0.9890` avg max reward with **0% failures below `0.85`**.

**ACT (`c=20, a=8`)** reaches **44.0%** `[31.2%, 57.7%]` success (`+20.0 pp`, McNemar `p = 0.0414`, paired bootstrap Δreward `+0.1705 [+0.0931, +0.2530]`). Fair **`SpatialSoftmax` BC-MLP** reaches **12.0%** `[5.6%, 23.8%]` success (McNemar `p = 2.56e-6`).

### 2. ACT Depends on Chunk Horizon and Replanning Cadence

ACT performance depends on chunk horizon and receding-horizon replanning rather than photometric augmentation. Shrinking ACT from the default LeRobot `c=100, a=100` (**0.0%**) to `c=20, a=8` (**44.0%**) adds `+44.0 pp` (McNemar `p = 4.77e-7`).

Absolute-action-safe photometric augmentation (without `RandomAffine`) produces no statistically significant difference (**38.0%** vs. **44.0%**, `p = 0.7011`).

An eval-time replanning sweep on the same `c=20` checkpoint forms a sharp inverted-U curve:

- `a=20`: **14.0%** (open-loop drift)
- `a=8`: **44.0%** (receding-horizon peak)
- `a=1`: **0.0%** (per-step multimodal dithering)
- `a=1 + TE=0.01`: **10.0%** (partial smoothing via temporal ensembling)

### 3. Amortized Latency Hides Real-Time Control Violations

`DDPM-100` (`64.0%`) looks real-time under amortized latency (`29.24 ms/step`). Yet it blocks the 10 Hz control loop for **`229.19 ms` p95** every 8th step (`2.3x` over the 100 ms tick budget).

Switching the same EMA checkpoint to `DDIM-20` preserves **`64.0%`** success (`0.9890` avg max reward) at **`46.86 ms` p95**. That cuts chunk latency by **`4.9x`** and stays inside 100 ms. `DDIM-10` reaches **`60.0%`** at **`24.12 ms` p95** (**`9.5x`** faster).

### 4. Closed-Loop Perturbations Expose Distinct Failure Modes

- **Observation delay (`k = 0..3` steps, `0 to 300 ms`):** Delay induces `k` to `k+7` steps of effective chunk staleness. Both policies drop steadily, and Diffusion EMA holds a `+24.0 pp` lead at `k=3` (`32.0%` vs. ACT `8.0%`, McNemar `p = 0.0018`). ACT near-miss rate jumps from `28%` to `62%` due to fine-alignment overshoot below the 95% PushT coverage threshold. Fresh proprioception (`delay=2, vision-only`) recovers `+0.0980 [+0.0133, +0.1859]` avg max reward for ACT (`40.0%` vs. `32.0%`).

- **Gaussian pixel noise (`σ = 15`):** Noise exposes a **+46.0 pp** architectural gap. Diffusion EMA holds `52.0%` (`p = 0.2632` vs. clean) through `n_obs_steps=2` temporal averaging, `GroupNorm`, and `RandomCrop(84, 84)`. Single-frame ImageNet `FrozenBatchNorm2d` ACT collapses to `6.0%` (McNemar `p = 2.38e-7`).

- **Dynamic `24x24` black occlusion:** Both policies fail completely (`0.0% / 0.0%`). ACT scores `0.2848` avg max reward and Diffusion scores `0.1535`, showing severe out-of-distribution sensitivity without cutout or random-erasing augmentation.

### 5. Inference-Time PiGDM Real-Time Chunking Removes Delay Collapse

Soft-masked $\Pi\text{GDM}$ prefix guidance runs directly on the frozen `DDIM-20` EMA checkpoint (`s = 8`, validation-calibrated `β = 1.0`, `exp` mask) with zero retraining.

At `d = 3` (`300 ms`), $\Pi\text{GDM}$ RTC recovers **`+40.0 pp`** over synchronous delayed execution (**`72.0%`** vs. `32.0%`, McNemar `p = 8.80e-5`, Δreward `+0.1097 [+0.0401, +0.1810]`). It also beats unguided asynchronous stitching by **`+20.0 pp`** (`52.0%`, `p = 0.0525`) and lowers chunk-boundary jumps (`-1.19 px [-2.04, -0.32]`).

Success stays flat across `d = 1..3` (`70.0%`, `68.0%`, `72.0%`). Hard RePaint prefix replacement (`58.0% to 64.0%`) smooths boundaries further (`16.90 px` at `d = 3`, `51.7 ms` p95), but trails $\Pi\text{GDM}$ RTC by `-6 to -12 pp` across all delays. Backpropagating VJPs through the 1D U-Net increases chunk-query p95 latency by **`1.97x`** (`46.9 ms` to `92.2-92.6 ms`), staying just inside the 10 Hz (`100 ms`) budget.

### 6. Multi-Seed Replication Validates Core Claims and Revises DDIM Parity

We replicated `act_c20_a8_noaug` and `diffusion_pusht` across training seeds `1000, 1001, 1002` (`K = 3` seeds x `N = 50` evals = `150` rollouts per policy). Every seed uses identical hyperparameters and disjoint validation selection (`1000..1009`).

- **Stochastic Diffusion (`DDPM-100`) beats ACT on every seed:** Diffusion averages **`68.7% ± 4.2%`** (`64% / 72% / 70%`, rliable IQM `0.9996`) vs. **`48.7% ± 5.0%`** for ACT (`44% / 54% / 48%`, IQM `0.9792`). The hierarchical bootstrap gain is **`+20.0 pp [+6.0, +34.7]`** (`P(A > B) = 99.7%`, Δreward `+0.1141 [+0.0412, +0.1945]`).

- **Deterministic `DDIM` (`η = 0`) carries `2.4x to 3.2x` higher cross-seed variance than `DDPM-100`:** `seed=1000` tied `DDPM-100` (`64%` vs. `64%`). Across 3 seeds, `DDIM-20` averages **`54.7% ± 10.1%`** (`64% / 44% / 56%`, `-14.0 pp [-32.7, +6.0]`) and `DDIM-10` averages **`51.3% ± 13.3%`** (`60% / 36% / 58%`). Continuous reward stays nearly tied (`0.9457` vs. `0.9518`, Δ `-0.0060 [-0.0503, +0.0300]`, IQM `0.9950` vs. `0.9996`).

- **Gaussian noise (`σ = 15`) robustness repeats across all 3 seeds (`+52.7 pp`, `P = 100.0%`):** ACT drops across every seed (`6% / 10% / 0%` to **`5.3% ± 5.0%`**). Diffusion `DDIM-20` holds **`58.0% ± 6.0%`** (`52% / 58% / 64%`, IQM `0.9968`). It beats clean `DDIM-20` on 2 of 3 seeds. Zero-mean pixel noise acts as dithering and breaks deterministic `DDIM (η = 0)` contact sticking.

- **300 ms observation delay (`k = 3`) hurts both policies on every seed:** Diffusion drops `-28.7 pp` and ACT drops `-30.7 pp`. Diffusion keeps a consistent reward lead (`0.8528 ± 0.0092` vs. `0.7258 ± 0.0701`, Δ `+0.1270 [+0.0371, +0.2306]`, binary gap `+8.0 pp [-8.0, +22.7]`).

---

## Quantitative Results

`uv run pusht-bench report --print-markdown` generates all numbers below directly from committed [`results/*.json`](results/) files without hand-typed entries.

> [!IMPORTANT]
> The evaluation harness records success strictly from `gym-pusht` `info["is_success"]` (`coverage > 0.95`, normalized `max_reward == 1.0`). **Near-Miss Rate** measures `(not success) and (max_reward >= 0.85)` (`80.8% to 95.0%` coverage).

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

### ACT Eval-Time Replanning Sweep (`act_c20_a8_noaug`, Checkpoint `050000`)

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
| Black Occlusion (`24x24 px`) | 0.0% [0.0%, 7.1%] | 0.2848 (2%) | **0.0%** [0.0%, 7.1%] | 0.1535 (0%) |

### Inference-Time Real-Time Chunking (RTC) Delay Mitigation (Frozen Diffusion EMA DDIM-20, `s=8`, `β=1.0`, `N=50`)

> [!NOTE]
> We selected guidance weight `β = 1.0` strictly on disjoint validation seeds `1000..1009` before evaluating benchmark seeds `0..49`. No model retraining occurs.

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

### Multi-Seed Training Replication (`K = 3` Training Seeds x `N = 50` Eval Seeds = `150` Rollouts)

> [!NOTE]
> We selected the best checkpoint for each training seed strictly on disjoint validation seeds `1000..1009` before evaluating `0..49`. Selected checkpoints: ACT `050000 / 060000 / 060000` and Diffusion EMA `050000 / 100000 / 050000`. Hierarchical 95% CIs resample `K = 3` training seeds and `N = 50` matched eval seeds with replacement. See [`FRACAS.md`](FRACAS.md) for the `K = 3` descriptive-CI note.

| Policy & Condition | Per-Seed Success (1000 / 1001 / 1002) | Mean ± SD | Hier. 95% CI | Avg Max Reward ± SD [Hier. 95% CI] | rliable IQM [Hier. 95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ACT (c=20, a=8): Clean | 44% / 54% / 48% | **48.7% ± 5.0%** | [36.7%, 60.7%] | 0.8377 ± 0.0309 [0.7619, 0.9030] | 0.9792 [0.8941, 0.9955] |
| Diffusion EMA (DDPM-100): Clean | 64% / 72% / 70% | **68.7% ± 4.2%** | [58.0%, 79.3%] | 0.9518 ± 0.0220 [0.9139, 0.9815] | 0.9996 [0.9958, 1.0000] |
| Diffusion EMA (DDIM-20): Clean | 64% / 44% / 56% | **54.7% ± 10.1%** | [40.0%, 68.7%] | 0.9457 ± 0.0433 [0.8922, 0.9880] | 0.9950 [0.9759, 0.9991] |
| Diffusion EMA (DDIM-10): Clean | 60% / 36% / 58% | **51.3% ± 13.3%** | [35.3%, 66.0%] | 0.9410 ± 0.0282 [0.8975, 0.9783] | 0.9959 [0.9737, 0.9992] |
| ACT (c=20, a=8): Delay k=3 | 8% / 28% / 18% | **18.0% ± 10.0%** | [6.7%, 31.3%] | 0.7258 ± 0.0701 [0.6187, 0.8218] | 0.8516 [0.6795, 0.9563] |
| Diffusion EMA (DDIM-20): Delay k=3 | 32% / 24% / 22% | **26.0% ± 5.3%** | [16.0%, 37.3%] | 0.8528 ± 0.0092 [0.8018, 0.9003] | 0.9436 [0.8742, 0.9764] |
| ACT (c=20, a=8): Noise σ=15 | 6% / 10% / 0% | **5.3% ± 5.0%** | [0.0%, 12.7%] | 0.5738 ± 0.0728 [0.4642, 0.6764] | 0.6145 [0.4400, 0.7562] |
| Diffusion EMA (DDIM-20): Noise σ=15 | 52% / 58% / 64% | **58.0% ± 6.0%** | [46.0%, 70.0%] | 0.9351 ± 0.0078 [0.9036, 0.9622] | 0.9968 [0.9836, 0.9997] |

### Multi-Seed Cross-Seed Replication Audit (Two-Level Hierarchical Bootstrap)

| Comparison (A vs B) | Seed Pairing | Δ Success [Hier. 95% CI] | P(A > B) | Δ Avg Reward [Hier. 95% CI] | Δ IQM Reward [Hier. 95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Clean: Diffusion (DDPM-100) vs ACT (c=20, a=8) | Indep. seeds | **+20.0 pp** [+6.0, +34.7] | 99.7% | +0.1141 [+0.0412, +0.1945] | +0.0204 [+0.0035, +0.1016] |
| Clean: Diffusion (DDIM-20) vs ACT (c=20, a=8) | Indep. seeds | **+6.0 pp** [-10.0, +21.3] | 75.8% | +0.1081 [+0.0298, +0.1913] | +0.0158 [-0.0029, +0.0942] |
| Sampler Parity: Diffusion DDIM-20 vs DDPM-100 | Paired seeds | **-14.0 pp** [-32.7, +6.0] | 6.9% | -0.0060 [-0.0503, +0.0300] | -0.0046 [-0.0212, +0.0009] |
| Sampler Speedup: Diffusion DDIM-10 vs DDPM-100 | Paired seeds | **-17.3 pp** [-36.7, +2.0] | 3.5% | -0.0108 [-0.0539, +0.0302] | -0.0036 [-0.0222, +0.0007] |
| Delay k=3: Diffusion (DDIM-20) vs ACT (c=20, a=8) | Indep. seeds | **+8.0 pp** [-8.0, +22.7] | 84.4% | +0.1270 [+0.0371, +0.2306] | +0.0920 [-0.0145, +0.2531] |
| Noise σ=15: Diffusion (DDIM-20) vs ACT (c=20, a=8) | Indep. seeds | **+52.7 pp** [+38.7, +66.0] | 100.0% | +0.3613 [+0.2582, +0.4720] | +0.3823 [+0.2411, +0.5566] |
| Degradation (Delay k=3 vs Clean): Diffusion (DDIM-20) | Paired seeds | **-28.7 pp** [-42.0, -14.0] | 0.1% | -0.0930 [-0.1584, -0.0330] | -0.0514 [-0.1172, -0.0180] |
| Degradation (Delay k=3 vs Clean): ACT (c=20, a=8) | Paired seeds | **-30.7 pp** [-42.7, -18.0] | 0.0% | -0.1119 [-0.2351, -0.0059] | -0.1275 [-0.2894, -0.0088] |
| Degradation (Noise σ=15 vs Clean): Diffusion (DDIM-20) | Paired seeds | **+3.3 pp** [-14.7, +20.7] | 65.0% | -0.0106 [-0.0539, +0.0272] | +0.0018 [-0.0091, +0.0155] |
| Degradation (Noise σ=15 vs Clean): ACT (c=20, a=8) | Paired seeds | **-43.3 pp** [-56.0, -31.3] | 0.0% | -0.2639 [-0.3730, -0.1582] | -0.3647 [-0.5217, -0.2142] |

---

## Figures

### Benchmark Comparison & Threshold Sensitivity

![Benchmark Comparison](assets/benchmark_comparison.png)

![Max-Coverage Threshold Sensitivity Curve](assets/reward_ecdf.png)

### Real-Time Latency Pareto, Deployment Perturbations & Real-Time Chunking (RTC)

![Latency vs Success Pareto Frontier](assets/latency_pareto.png)

![Closed-Loop Perturbation Stress-Test](assets/perturbation_robustness.png)

![Inference-Time Real-Time Chunking Delay Mitigation](assets/rtc_delay_mitigation.png)

### Multi-Seed Training Replication & Hierarchical Variance Audit

![Multi-Seed Training Replication & Hierarchical Variance Audit](assets/multiseed_variance.png)

---

## Pretrained Checkpoints and Engineering Notes

### Hugging Face Checkpoints

Both checkpoints use native LeRobot v0.7.1 format with `policy_preprocessor.json` and `policy_postprocessor.json`:

- **ACT (`c=20, a=8, no aug`, checkpoint `050000`):** [`RutamBhagat/pusht-act-c20`](https://huggingface.co/RutamBhagat/pusht-act-c20)
- **Diffusion Policy EMA (`horizon=16, a=8, GroupNorm, down_dims=[256,512,1024]`, checkpoint `050000/pretrained_model_ema`):** [`RutamBhagat/pusht-diffusion`](https://huggingface.co/RutamBhagat/pusht-diffusion)

### Engineering and Debugging Log

Read [`FRACAS.md`](FRACAS.md) for primary-source root-cause notes on every non-obvious issue we hit. Covered topics include downstream `uv` `torchcodec` CPU routing, `gym-pusht` `pygame` collision, `DiffusionConfig` unfrozen BatchNorm vs. EMA mismatch, Draccus `None` to `"null"` serialization, cuDNN autotuner parity isolation, and our falsified `DDIM-100` scheduler-bug hypothesis.

---

## Hardware, Software, and Training Provenance

| Component | Exact Version / Configuration |
| :--- | :--- |
| Host OS & GPU | Ubuntu 24.04.5 LTS (`x86_64`), NVIDIA GeForce RTX 5080 (16 GB VRAM, `sm_120`) |
| NVIDIA Driver / CUDA | Driver `595.99.02` (CUDA `13.2`), PyTorch `cu130` wheels |
| Core ML Stack | Python `3.12.3`, `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`, `torchcodec==0.17.0+cpu` |
| Robotics / Sim | `lerobot==0.7.1`, `gym-pusht==0.1.8`, `pygame-ce==2.5.9` (`pygame` excluded via `uv`) |
| Tooling | `uv 0.13.9`, `ruff`, `ty` (`>=1.5,<2`), `pytest`, `pydantic v2`, `scipy` |
| Core Training (`seed=1000`) | BC-MLP (`20` epochs, `49 s`), 3x ACT (`60k` steps, `bs=32`, `~17 min/run`), Diffusion EMA (`100k` steps, `bs=64`, `76M` U-Net, `52.5 min`) |
| Multi-Seed Replication (`1001, 1002`) | +2x ACT (`~34.5 min`) and +2x Diffusion EMA (`~105 min`). Total GPU budget: **~4.0 hours** |
| Checkpoint Selection | Offline on disjoint validation seeds (`1000..1009`) before evaluating benchmark seeds (`0..49`), avoiding `start_seed=cfg.seed` shift |

---

## Reproduction

### 1. Set Up the Environment

Install GPU training and evaluation dependencies (Linux with CUDA 13 driver `>= 580.65`):

```bash
uv sync --extra train --extra cu130 --group dev
```

For CPU-only evaluation, reporting, and CI without CUDA or `torchcodec` wheels:

```bash
uv sync --frozen --extra cpu --group dev
```

> [!TIP]
> The CPU-only setup installs from the frozen lockfile. It runs reporting, lint checks, type checks, and non-GPU unit tests.

### 2. Train Policies

All training recipes run natively on `lerobot/pusht` with Trackio and Hugging Face Hub auto-sync disabled.

Train the single-step BC-MLP baseline (`ResNet18` + 32-keypoint `SpatialSoftmax`):

```bash
uv run --no-sync pusht-bench train-bc-mlp --output-dir outputs/bc_mlp --epochs 20 --batch-size 128
```

Train the three matched ACT ablations (`batch_size=32`, `60k` steps):

```bash
uv run --no-sync pusht-bench train configs/act_c100_default.yaml
uv run --no-sync pusht-bench train configs/act_c20_a8_noaug.yaml
uv run --no-sync pusht-bench train configs/act_c20_a8_photoaug.yaml
```

Train the canonical Diffusion Policy with warmup EMA and the multi-seed replications:

```bash
uv run --no-sync pusht-bench train configs/diffusion_pusht.yaml
uv run --no-sync pusht-bench train configs/act_c20_a8_noaug_seed1001.yaml
uv run --no-sync pusht-bench train configs/act_c20_a8_noaug_seed1002.yaml
uv run --no-sync pusht-bench train configs/diffusion_pusht_seed1001.yaml
uv run --no-sync pusht-bench train configs/diffusion_pusht_seed1002.yaml
```

### 3. Run Seed-Locked Evaluations

Evaluate clean 50-seed Diffusion `DDIM-20`:

```bash
SDL_VIDEODRIVER=dummy uv run --no-sync pusht-bench eval \
  outputs/diffusion_pusht/checkpoints/050000/pretrained_model_ema \
  --run-id diffusion_ddim20_clean --noise-scheduler ddim --num-inference-steps 20
```

Run the 300 ms closed-loop observation delay stress test (matched `a=8`):

```bash
SDL_VIDEODRIVER=dummy uv run --no-sync pusht-bench eval \
  outputs/diffusion_pusht/checkpoints/050000/pretrained_model_ema \
  --run-id stress_diffusion_delay3_both --noise-scheduler ddim --num-inference-steps 20 \
  --obs-delay 3 --delay-mode both
```

Run inference-time $\Pi\text{GDM}$ Real-Time Chunking with zero retraining (`d=3`, `beta=1.0`):

```bash
SDL_VIDEODRIVER=dummy uv run --no-sync pusht-bench eval \
  outputs/diffusion_pusht/checkpoints/050000/pretrained_model_ema \
  --run-id rtc_async_pigdm_d3 --noise-scheduler ddim --num-inference-steps 20 \
  --execution-mode async_rtc --inference-delay 3 --rtc-guidance-weight 1.0 --rtc-schedule exp
```

### 4. Regenerate Figures and Run Checks (CPU-Only)

```bash
uv run --no-sync pusht-bench report
uv run --no-sync ruff check src/ tests/
uv run --no-sync ruff format --check src/ tests/
uv run --no-sync ty check src/ tests/
SDL_VIDEODRIVER=dummy uv run --no-sync pytest -m "not gpu" -v
```

---

## Project Structure

```text
.
├── assets/               # Publication figures and best/median/worst rollout GIFs
├── configs/              # Validated YAML training recipes for ACT and Diffusion
├── notebooks/            # Interactive Colab evaluation notebook
├── results/              # Committed 50-seed evaluation JSON files and report summary
├── src/pusht_bench/      # CLI, eval harness, perturbations, RTC, stats, and reporting
├── tests/                # Unit, contract, perturbation, RTC, and multi-seed tests
└── FRACAS.md             # Failure reporting, root-cause analyses, and fixes
```

---

## Limitations and Future Work

### Multimodal Averaging Plateau in Deterministic Policies

Pushing the T-block from the left or right creates multimodal action distributions. Even with a tuned horizon (`c=20, a=8`), deterministic L1-trained ACT plateaus at `44.0%` (`0.8185` avg max reward). It often stalls in fine-alignment near-misses (`28% to 40%`) just below the 95% coverage threshold. Score-based Diffusion Policy models multimodal contact trajectories cleanly (`64.0%`, `0.9890` avg max reward).

### Finite Multi-Seed Power and Deterministic DDIM Sensitivity

Slice 8 replicates both flagship recipes across `K = 3` training seeds (`150` matched rollouts per policy and condition). Two caveats remain. First, hierarchical bootstrap 95% CIs over `K = 3` seeds sample only $\binom{5}{3} = 10$ unique training-seed multisets. Per Agarwal et al. (*rliable*, NeurIPS 2021), treat those intervals as descriptive ranges alongside per-seed scores and `Mean ± SD`.

Second, stochastic `DDPM-100` stays strong across seeds (`68.7% ± 4.2%`, `+20.0 pp` over ACT). Deterministic `DDIM` (`η = 0`) shows much higher cross-seed variance (`54.7% ± 10.1%` for `DDIM-20`, `51.3% ± 13.3%` for `DDIM-10`). Future real-time runs should test stochastic DDIM (`η > 0`) or higher-order SDE samplers.

### 2D Planar Contact Scope

We chose `gym-pusht` to isolate action chunking, multimodal modeling, latency, and observation delay. It offers high statistical power without hardware fragility. Extending these stress tests to 3D bimanual manipulation (such as ALOHA or LIBERO) and real robot latency remains future work.

### Zero-Shot Occlusion Fragility

Neither ACT nor Diffusion Policy handles unmodeled high-contrast `24x24` black occlusion patches (`0.0% / 0.0%`, `0.2848 / 0.1535` avg max reward). Future training recipes should add random-erasing or cutout augmentation and multi-view cameras.

### Inference-Time RTC VJP Overhead and Smoothness Trade-Off

Slice 7 tests training-free soft-masked $\Pi\text{GDM}$ Real-Time Chunking on our frozen `DDIM-20` checkpoint without retraining. It follows Black, Galliker & Levine (NeurIPS 2025, [`arXiv:2506.07339`](https://arxiv.org/abs/2506.07339)) and Song et al. (ICLR 2023). Under 300 ms delay, it recovers `+40.0 pp` (`72.0%` vs. `32.0%`, `p = 8.80e-5`).

However, computing U-Net VJPs at every denoising step doubles chunk-query latency (`46.9 ms` to `92.6 ms` p95, `1.97x`). That leaves little margin inside a 10 Hz (`100 ms`) control tick. Stronger guidance clipping (`β = 5.0` on validation) smooths chunk seams further, but increases near-misses relative to `β = 1.0`. Training-time action-prefix conditioning folds prefix consistency into denoiser weights with zero autograd overhead. It is the natural follow-up for faster control loops.
