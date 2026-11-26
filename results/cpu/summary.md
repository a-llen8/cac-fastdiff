# Results summary (profile: cpu)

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
