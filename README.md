# Few-step diffusion sampling with progressive distillation (CAC project)

Class-conditional diffusion model on Fashion-MNIST (16 x 16 pixels, Shirt class made rare: 300 images vs 3000 for the other classes).

- Limitation chosen: slow sampling (many network passes per image).
- Fix: progressive distillation (64 -> 32 -> 16 -> 8 -> 4 steps), v-parameterization.
- Compared against: baseline model (DDIM and DDPM samplers) and a control baseline trained for the same extra iterations.
- Metrics: FID, latency, and minority-class F1 of a classifier trained with the synthetic images.
- Demo: Gradio app (class picker, speed comparison, benchmark tab).

## Project layout

| Path | What |
|---|---|
| fastdiff/model.py | class-conditional U-Net |
| fastdiff/diffusion.py | schedule, samplers, distillation target |
| fastdiff/train_teacher.py | baseline training (also the control) |
| fastdiff/distill.py | progressive distillation rounds |
| fastdiff/fid.py | FID with pytorch-fid Inception weights |
| fastdiff/benchmark.py | FID and latency for all models, figures |
| fastdiff/downstream.py | minority-class classifier study |
| fastdiff/run_all.py | whole pipeline |
| fastdiff/app.py | Gradio demo |
| tests/ | unit tests of the distillation algebra |
| checkpoints/ | trained models (profile cpu) |
| results/cpu/ | CSV, JSON, figures and summary.md from the cpu run |
| MANUAL.md | user manual for evaluators |
| CAC1_Phase3_Allen_Binoy.ipynb | Phase 3 notebook with outputs (description, interpretation, summary, comments) |
| docs/ | complete project document (Phases 1 to 4), Phase 3 report, manual (Word and PDF), demo screenshots |

## How to run

Evaluators: **start with [MANUAL.md](MANUAL.md)**. It has step-by-step instructions for installing, starting the demo, navigating it, reading the results and re-running the experiments (Windows, macOS and Linux). A Word copy is in docs/.

Profiles: smoke (tiny, under 10 minutes, writes results/smoke), cpu (the profile used for the committed results), full (larger, meant for a GPU).

## Notes on the committed results

- They come from one run on a CPU-only machine with a single core (the Phase 3 notebook). The FID and F1 values are identical to those of the earlier command-line run (`python -m fastdiff.run_all --profile cpu`); latency differs slightly between runs because it depends on machine load.
- Models are small and trained briefly, so absolute FID values are high and cannot be compared with published numbers.
- Each model was trained once and FID uses 300 generated images. Differences of a few FID points are not reliable.
- Latency depends on the machine and is noisy. Re-run to get numbers for your own machine.

### Results summary (profile: cpu)

## FID vs steps and latency

| group | sampler | nfe | fid | ms_per_image | n_images |
|---|---|---|---|---|---|
| real held-out | none | 0 | 33.90 | 0.00 | 300 |
| baseline | ddim | 4 | 99.34 | 3.73 | 300 |
| baseline | ddim | 8 | 82.21 | 8.30 | 300 |
| baseline | ddim | 16 | 67.13 | 15.86 | 300 |
| baseline | ddim | 64 | 56.08 | 70.95 | 300 |
| baseline | ddpm | 64 | 50.87 | 73.13 | 300 |
| control | ddim | 4 | 87.20 | 4.46 | 300 |
| control | ddim | 8 | 67.82 | 8.43 | 300 |
| distilled | ddim | 4 | 81.84 | 4.09 | 300 |
| distilled | ddim | 8 | 73.63 | 8.06 | 300 |
| distilled | ddim | 16 | 64.71 | 17.36 | 300 |
| distilled | ddim | 32 | 58.95 | 32.41 | 300 |

## Minority-class F1 (class 6, Shirt)

| condition | minority_f1_mean | minority_f1_std | macro_f1_mean | accuracy_mean | generation_seconds |
|---|---|---|---|---|---|
| real only (imbalanced) | 0.075 | 0.073 | 0.789 | 0.821 | - |
| + oversampling (duplicates) | 0.438 | 0.154 | 0.837 | 0.848 | - |
| + synthetic: baseline DDIM (4 steps) | 0.252 | 0.110 | 0.815 | 0.835 | 3.9 |
| + synthetic: baseline DDIM (8 steps) | 0.327 | 0.065 | 0.823 | 0.837 | 8.3 |
| + synthetic: baseline DDIM (64 steps) | 0.268 | 0.082 | 0.819 | 0.838 | 61.0 |
| + synthetic: distilled (4 steps) | 0.227 | 0.099 | 0.814 | 0.835 | 3.8 |
| + synthetic: distilled (8 steps) | 0.248 | 0.074 | 0.816 | 0.836 | 7.5 |
