# User Manual for Evaluators

CAC project: few-step diffusion sampling with progressive distillation. Student: Allen Binoy, Reg. No. 2548005, Class 5MDS.

## 1. What this project does

A diffusion model makes an image by running a neural network many times in a row, which is slow. This project speeds it up with progressive distillation: a student model is trained to do in one step what the teacher does in two. The number of steps is cut from 64 to 4. The student is compared with a baseline model and with a control model (the baseline trained for the same number of extra iterations). It is also tested on a practical task: making extra images of a rare product class (Shirt) for a classifier.

## 2. Where to find each phase

| Phase | What it is | Where to look |
|---|---|---|
| 1 Comparative study | Report on Transformer, GAN, VAE and Diffusion | docs/Allen_Binoy_CAC_Project_Report.docx, Phase 1 section |
| 2 Bottleneck selection | Proposal: slow sampling, progressive distillation, hypotheses | Same Word file, Phase 2 section |
| 3 Implementation and benchmarking | Code, logged metrics (FID, latency, classifier F1) | Folder fastdiff/, folder results/cpu/, the notebook CAC1_Phase3_Allen_Binoy.ipynb, and the Phase 3 section of the Word file (also docs/Allen_Binoy_CAC_Phase3.docx) |
| 4 Real-world demo | Gradio web app for generating images of a rare class | File fastdiff/app.py. How to run it: section 4 of this manual. Report: Phase 4 section |

## 3. What you need

- Python 3.10 or newer.
- An internet connection to install the packages. PyTorch is a large download.
- No GPU. The demo runs on an ordinary CPU.
- The demo needs no dataset download. The trained models are in the folder checkpoints/.

## 4. Run the demo

**Step 1.** Open a terminal in the project folder, the folder that contains README.md and the folder fastdiff. On Windows: open the folder in File Explorer, click the address bar, type cmd and press Enter.

**Step 2.** Create a virtual environment. This keeps the packages separate from your other Python work.

```
python -m venv .venv
```

**Step 3.** Install the packages. Use the line for your system.

Windows:

```
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS or Linux:

```
.venv/bin/python -m pip install -r requirements.txt
```

**Step 4 (optional).** Run the unit tests. The expected result is 2 passed.

Windows:

```
.venv\Scripts\python -m pytest
```

macOS or Linux:

```
.venv/bin/python -m pytest
```

**Step 5.** Start the demo.

Windows:

```
.venv\Scripts\python -m fastdiff.app --profile cpu
```

macOS or Linux:

```
.venv/bin/python -m fastdiff.app --profile cpu
```

The terminal prints an address, usually http://127.0.0.1:7860. Open it in a browser. Press Ctrl+C in the terminal to stop the demo.

## 5. Navigate the demo

| Tab | What you see | What to do |
|---|---|---|
| Generate | Controls for class, number of images, model with steps, and seed. Below them: the images, a timing message and a ZIP download. | Pick a class and a model, then click Generate. |
| Speed comparison | Two rows of images made from the same noise: the distilled model with 4 steps and the baseline model with 64 steps. | Click Compare. A message gives the speed-up. |
| Benchmark results | The FID figure, the benchmark table and the sample grid from the full experiment. | Read only. These come from the files in results/cpu/. |

**Suggested 5-minute walk-through.**

- 1. Open the Generate tab. Keep Class = Shirt, set Number of images to 8, choose Model = Distilled model, 4 steps (fast), and click Generate. You should see 8 small images (shown enlarged), a message with the time taken, and a ZIP file to download.
- 2. Choose Model = Baseline model, DDIM, 64 steps, keep the same seed and click Generate. The images should look cleaner and the time should be longer.
- 3. Open the Speed comparison tab and click Compare. In the author's test (4 images, one CPU core) the message was: Distilled: 4 passes, 60 ms. Baseline: 64 passes, 705 ms. Speed-up: 11.8x (same random noise, same class). Your numbers will differ.
- 4. Open the Benchmark results tab to see the full results.
- The first Generate click can be slower because the model is loaded.

## 6. Read the results

All numbers below are read from results/cpu/benchmark.csv and results/cpu/downstream_summary.csv. They come from one run of the Phase 3 notebook on a CPU-only machine with a single core. The models are small (16 x 16 images, about 0.8 million parameters), so absolute FID values are high and cannot be compared with published numbers. Each model was trained once and FID uses 300 generated images, so differences of a few points are not reliable. Latency is noisy.

**How to read the metrics.** FID measures how close generated images are to real ones (lower is better). The row for real held-out images is the lowest value that this setup can reach. Steps is the number of network passes per image. Minority-class F1 is the score of a classifier on the rare Shirt class (higher is better).

| Model | Sampler | Steps | FID (lower is better) | ms per image |
|---|---|---|---|---|
| Real held-out images | - | - | 33.90 | - |
| Baseline | DDIM | 4 | 99.34 | 3.73 |
| Baseline | DDIM | 8 | 82.21 | 8.30 |
| Baseline | DDIM | 16 | 67.13 | 15.86 |
| Baseline | DDIM | 64 | 56.08 | 70.95 |
| Baseline | DDPM | 64 | 50.87 | 73.13 |
| Control (baseline trained longer) | DDIM | 4 | 87.20 | 4.46 |
| Control (baseline trained longer) | DDIM | 8 | 67.82 | 8.43 |
| Distilled | DDIM | 4 | 81.84 | 4.09 |
| Distilled | DDIM | 8 | 73.63 | 8.06 |
| Distilled | DDIM | 16 | 64.71 | 17.36 |
| Distilled | DDIM | 32 | 58.95 | 32.41 |

| Extra training images for the Shirt class | Minority-class F1 (mean +/- std over 5 seeds) |
|---|---|
| none (real data only) | 0.075 +/- 0.073 |
| + oversampling (duplicates) | 0.438 +/- 0.154 |
| + synthetic: baseline DDIM (4 steps) | 0.252 +/- 0.110 |
| + synthetic: baseline DDIM (8 steps) | 0.327 +/- 0.065 |
| + synthetic: baseline DDIM (64 steps) | 0.268 +/- 0.082 |
| + synthetic: distilled (4 steps) | 0.227 +/- 0.099 |
| + synthetic: distilled (8 steps) | 0.248 +/- 0.074 |

**Findings.**

- At the same number of steps the distilled model has a lower FID than the baseline: 81.84 against 99.34 at 4 steps, and 73.63 against 82.21 at 8 steps.
- Against the control, the distilled model wins at 4 steps (81.84 against 87.20) but loses at 8 steps (73.63 against 67.82).
- At 4 steps the distilled model (81.84) is still clearly worse than the baseline at 64 steps (56.08).
- In the classifier study, extra synthetic Shirt images help compared with real data only, but simple duplication of real images scores higher, and distilled images are not reliably better than baseline images.

## 7. Re-run the experiments (optional)

| Profile | Purpose | Time on a 1-core test machine | Where output goes |
|---|---|---|---|
| smoke | Quick check that the whole pipeline runs. Results are meaningless. | Under 10 minutes | results/smoke and checkpoints/smoke_*. The committed results are not changed. |
| cpu | The profile used for the committed results. | About 75 minutes (training 44, benchmark 18, classifier study 13) | results/cpu and checkpoints/cpu_* |
| full | Larger model for a GPU. Not used for the committed results. | Not measured | results/full and checkpoints/full_* |

The first run downloads the Fashion-MNIST dataset and the FID Inception weights from GitHub, so it needs an internet connection. To try the quick check, use the line for your system.

Windows:

```
.venv\Scripts\python -m fastdiff.run_all --profile smoke
```

macOS or Linux:

```
.venv/bin/python -m fastdiff.run_all --profile smoke
```

To redo the full experiment, use --profile cpu --force. This retrains everything and overwrites results/cpu and checkpoints/cpu_*. Without --force, finished stages are skipped. Numbers can differ a little between machines.

## 8. Troubleshooting

| Problem | What to do |
|---|---|
| No module named fastdiff | Run the command from the project folder and use python -m, exactly as written above. |
| No module named torch, gradio or similar | The packages are not installed in the Python that was used. Use the .venv lines from steps 3 to 5. |
| Version conflict warnings about other packages (for example huggingface-hub) during install | Install into a virtual environment (step 2) instead of your main Python. |
| The Benchmark results tab is empty | The folder results/cpu is missing. Check that the whole repository was downloaded. |
| Generation feels slow | Use fewer images, or choose a distilled model with fewer steps. |

## 9. Repository layout

| Path | Content |
|---|---|
| MANUAL.md and docs/ | This manual and the Word report (Phases 1 to 4) |
| fastdiff/ | Source code: model, diffusion and distillation, training, FID, benchmark, classifier study, demo app |
| tests/ | Unit tests of the distillation algebra |
| checkpoints/ | Trained models: baseline, control and four distilled students |
| results/cpu/ | CSV and JSON files, figures and summary.md from the experiment |
| requirements.txt | Python packages needed |
