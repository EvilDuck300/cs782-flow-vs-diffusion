# Flow Matching vs Diffusion on CIFAR-10 (CS782 final project)

Aamr Ibrahim (diffusion track) and Christopher Maguschak (flow matching track).

One shared U-Net (4,233,283 parameters) is trained twice on CIFAR-10 for 50,000 steps: once as a
DDPM (noise prediction) and once with flow matching (velocity prediction). Both are compared with
FID and KID at 1 to 100 network evaluations (NFE) per image. DDIM runs on the DDPM checkpoint
with no extra training.

## Contents

| File | What it is |
|---|---|
| `CS782_Flow_vs_Diffusion.ipynb` | The whole project: setup, U-Net, DDPM, flow matching, samplers, all evaluations (with saved outputs) |
| `make_figures.py` | Regenerates Figure 1 and Figure 2 of the report from the numbers in Tables 1 and 2 |
| `figures/` | The three figures used in the report |

## Environment

- Google Colab, GPU runtime (all reported numbers: Tesla T4). Do not mix GPU types inside one table;
  FID moved by up to about 0.8 between an RTX 3060 and the T4.
- Packages: `torch`, `torchvision`, `torchmetrics[image]`, `torch-fidelity`, `pandas`, `matplotlib`,
  `tqdm`, `pillow`, `gdown`. The notebook installs the extra ones itself.
- Seed 42 for every main table. The seed study uses 42, 43, 44.

## Inputs you need

1. `checkpoints.zip` in the root of your Google Drive (`MyDrive/checkpoints.zip`). It holds
   `checkpoints/diffusion/ckpt_0X0000.pt` and `checkpoints/flow/ckpt_0X0000.pt` for steps 10k to 50k.
   The setup cell unzips it to `/content/ckz`.
2. CIFAR-10. The notebook downloads it with `gdown` on first run. If that link is not accessible to
   you, set `DATA` to a folder containing a standard torchvision CIFAR-10 copy.

## How to reproduce the report

Run the cells top to bottom. Results are cached as JSON files in `MyDrive/cs782_project/logs`,
so a dropped session resumes where it stopped.

1. **Setup and shared pieces** (config, data, U-Net). Config: batch 128, AdamW lr 2e-4, T = 1000,
   linear beta 1e-4 to 0.02, U-Net base 64, multipliers (1, 2, 2, 2), time embedding 256.
2. **Load checkpoints.** Training code is kept (commented out) in the DDPM and flow cells.
   To retrain, uncomment it and run it with the same config; each model takes about 2.5 hours on a T4.
3. **Metric setup.** Builds FID and KID with `torchmetrics` against all 10,000 test images and
   computes the real-vs-real floor (FID 7.83). Evaluation uses 5,000 generated images per setting,
   batch 500. If you hit out-of-memory errors, lower `EVAL_BS`; it does not change FID.
4. **Main sweep -> Table 1, Figure 1.** FID, KID and time per image for DDPM, DDIM and flow at
   NFE 1, 2, 4, 7, 10, 25, 50, 100.
5. **Sample grid -> Figure 3** and **color statistics** (mean RGB and contrast).
6. **Final experiments (cells F0 to F7):**
   - F1 sanity check: `ddim_sample(eta=1, clip_x0=False)` should match `ddpm.sample` (it does: both give FID 45.37 at 50 NFE).
   - F2 clamp ablation -> Table 2.
   - F3 three sampling seeds -> error bars in Figure 1 and the seed paragraph.
   - F4 flow solver sweep (Euler, midpoint, RK4) -> Table 3.
   - F5 checkpoint curve -> Figure 2.
   - F6 250 and 1,000 NFE: off by default (`RUN_LONG = False`), not used in the report.
   - F7 error-bar plot.

## Expected headline numbers (seed 42, T4)

| NFE | DDPM | DDIM | Flow |
|---|---|---|---|
| 4 | 201.8 | 137.3 | 249.5 |
| 10 | 79.3 | 62.6 | 49.6 |
| 100 | 41.2 | 44.4 | 42.1 |

FID (lower is better), 5,000 generated images vs the CIFAR-10 test set. Expect small changes
(under about one FID point) on different hardware.

## Definitions used in the code

- **NFE**: number of U-Net calls per image. Euler is 1 call per step, midpoint 2, RK4 4.
  The default flow sampler uses RK4 for blocks of four calls and Euler for any remainder.
- **Strided DDPM/DDIM**: timesteps `linspace(T-1, 0, steps)`; with 1,000 or more steps, every timestep.
- **`clip_x0`**: clamps the predicted clean image to [-1, 1] at every step (DDIM default in our code);
  `ddpm.sample` clamps only the final image.

## Known limitations

One training run per model; FID on 5,000 images (not comparable to published 50,000-image numbers);
raw weights, no moving average; the notebook is written for Colab (paths and `google.colab` calls
need edits to run elsewhere).
