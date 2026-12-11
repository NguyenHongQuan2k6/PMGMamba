# PGMamba on UIEB: reproduction and training improvements (EMA + augmentation + TTA)

This is a fork of the official code of **PGMamba: A Physical Model-Guided Global Mamba for Underwater Image Enhancement** (Tan et al., AAAI 2026): <https://github.com/ZijunTan/PMGMamba>.

- **Every file from the official repository is kept exactly as the authors published it.** The authors' own README is [`README.md`](../README.md) in the repository root.
- Everything added by this project is in the [`uieb/`](../uieb) folder. The changes used in the experiments are applied at runtime by [`uieb/run.py`](../uieb/run.py); no official file is edited.

## Results on the UIEB test set (90 images)

| Setting | PSNR (dB) | SSIM | Params |
|---|---|---|---|
| PGMamba, as reported in the paper (different split, for reference only) | 24.34 | 0.9235 | 4.61M |
| **Baseline** (official code + corrected validation protocol) | 24.45 | 0.9229 | 4.61M |
| **Improved** (Baseline + EMA + augmentation) | **24.98** | **0.9268** | 4.61M |

Improved − Baseline: **+0.54 dB PSNR** (95% paired bootstrap CI: [+0.15, +0.95] dB); PSNR increases on 49 of 90 test images.

Setup: Kaggle 2× Tesla T4, 120 epochs, batch size 4, Adam lr 4e-4, UIEB split 710 / 90 / 90 (train / valid / test, seed 42). This split is not the paper's split, so the comparison with the paper is only indicative. Numbers come from `main.py --mode test` (seed 1234); logs are in [`uieb/results/test_log_*.txt`](../uieb/results).

![Training curves](../uieb/results/figures/curves_compare.png)

Improved passes 25 dB on the validation set from epoch 25 (Baseline: epoch 41). From epoch 20 on, the standard deviation of validation PSNR is 0.17 dB for Improved and 0.53 dB for Baseline.

### Test-time augmentation (8-way flips and rotations)

Measured with [`uieb/tta_eval.py`](../uieb/tta_eval.py); the "no TTA" and "TTA" rows come from the same run. Full table: [`uieb/results/comparison_table.csv`](../uieb/results/comparison_table.csv).

| Setting | PSNR valid | PSNR test | SSIM valid | SSIM test |
|---|---|---|---|---|
| Baseline | 25.50 | 24.49 | 0.9266 | 0.9231 |
| Baseline + TTA | 25.75 | 24.66 | 0.9337 | 0.9295 |
| Improved | 25.55 | 24.97 | 0.9264 | 0.9265 |
| **Improved + TTA** | **25.76** | **25.09** | 0.9333 | **0.9325** |

TTA adds +0.17 dB test PSNR to Baseline and +0.11 dB to Improved, and raises SSIM on 84–89 of 90 images, at about 8× the inference time.

![Mean comparison](../uieb/results/figures/comparison_bars.png)

### Per-image results

![Per-image comparison](../uieb/results/figures/per_image_compare.png)

![Examples](../uieb/results/figures/qualitative_compare.png)

Rows: the most improved image, the median image and the most degraded image. These two figures use `tta_eval.py` numbers (no-TTA column), so the share of improved images is 44/90 instead of 49/90 from `main.py`; see the note on Gumbel-softmax below.

## What was changed, and why

| Change | Where | What | Why |
|---|---|---|---|
| Validation split | `uieb/run.py` (both variants) | Validation reads `valid` instead of `test` | The official code selects `Best.pkl` on the test set |
| Speed and logging | `uieb/run.py` (both variants) | Anomaly detection off, progress bars off, validation SSIM added to the log | Faster runs and cleaner logs on Kaggle; results unchanged |
| Data split | `uieb/prepare_uieb.py` | 710/90/90 split, depth and gradient maps from the official `generate_depth_grad.py`, data checks | The official repo has no split lists |
| EMA | `uieb/run.py` (improved) | EMA copy of the weights, updated after every optimizer step with decay `min(0.999, (1 + t) / (10 + t))`; used for validation and saved as `Best.pkl` | Batch size 4 makes the weights noisy; EMA gives smoother, more stable checkpoint selection |
| Augmentation | `uieb/run.py` (improved) | Vertical flip (p = 0.5) + rotation by k·90°, the **same** transform for image, depth, gradient and label | The official code only flips horizontally; this covers all 8 orientations while keeping priors and labels aligned |
| TTA | `uieb/tta_eval.py` | 8-way test-time augmentation evaluation | Extra analysis |

The decay grows from 2/11 ≈ 0.18 at the first step to 0.999 at step 8,990 (about epoch 51 at 178 steps per epoch).

## How to reproduce

Mamba needs an NVIDIA GPU with CUDA 11.8; the experiments ran on Kaggle (2× T4).
Environment: Python 3.10, PyTorch 2.0.0 (CUDA 11.8), `mamba-ssm==1.2.0.post1`, `causal-conv1d==1.1.1`, plus `pytorch-msssim`, `scikit-image`, `tensorboard`, and `warmup_scheduler` installed from the bundled `pytorch-gradual-warmup-lr` folder.

Run from the repository root:

```bash
python uieb/prepare_uieb.py --raw_dir <raw-890> --ref_dir <reference-890> --out_dir UIEB --n_val 90

python uieb/run.py --variant baseline --mode train --data_dir UIEB --batch_size 4 --num_epoch 120 --learning_rate 4e-4
python uieb/run.py --variant improved --mode train --data_dir UIEB --batch_size 4 --num_epoch 120 --learning_rate 4e-4

python uieb/run.py --variant improved --mode test --data_dir UIEB --test_model Checkpoints/PMGMamba/Best.pkl
python uieb/tta_eval.py --ckpt Checkpoints/PMGMamba/Best.pkl --data_dir UIEB --split test
```

The reported numbers were produced by the Kaggle notebooks in [`uieb/notebooks/`](../uieb/notebooks): they clone the official repository and apply the same changes on the Kaggle machine (training run with full output, 7 h 52 min; evaluation notebook restores the checkpoints and runs the test, per-image comparison and TTA).
`uieb/run.py` applies exactly the same changes without editing any file. In a CPU check (small stand-in model, tiny synthetic dataset), training through `uieb/run.py` gave bit-identical logs, `Best.pkl` and `model.pkl` to the notebook-patched code, for both variants and with 0 or 2 data-loading workers. A full GPU re-run through `uieb/run.py` has not been done yet.

## Notes

- The paper states n = 4 blocks per stage, but the code builds 3 blocks per stage (`EBlock(c, 4)`); the parameter count is still 4.61M. The official code was used as is.
- **Inference is stochastic.** `models/module.py` calls `F.gumbel_softmax(pred_route, hard=True)` also at evaluation time, so every forward pass samples different Gumbel noise. `main.py` sets seed 1234, so test results are repeatable, while `tta_eval.py` sets no seed, so per-image PSNR differs by up to 0.6 dB from `main.py` (mean difference under 0.05 dB). This is why 49/90 images improve according to `main.py` but 44/90 according to `tta_eval.py`; the mean gain is similar (+0.54 vs +0.49 dB). Part of the TTA gain may come from averaging several noise samples.
- EMA and augmentation were added together and each configuration was trained once, so their individual contributions are not separated yet.

## Credits

- PGMamba model and official code: Z. Tan, C. Fu, T. Guo, Z. Nan, P. Zhou, X. Peng, F. Luo, "PGMamba: A Physical Model-Guided Global Mamba for Underwater Image Enhancement," AAAI 2026. Code: <https://github.com/ZijunTan/PMGMamba>.
- UIEB dataset: C. Li et al., "An Underwater Image Enhancement Benchmark Dataset and Beyond," IEEE Transactions on Image Processing, 2019.
