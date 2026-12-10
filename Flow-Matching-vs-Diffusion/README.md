# Flow Matching vs Diffusion on CIFAR-10 (CS782 final project)

Aamr Ibrahim (diffusion track) and Christopher Maguschak (flow matching track), CS782 Generative AI, Old Dominion University.

We train one small U-Net (4,233,283 parameters) twice on CIFAR-10 for 50,000 steps. One copy is a DDPM that predicts noise. The other is a flow matching model that predicts velocity. DDIM runs on the DDPM checkpoint with no extra training. We compare all three with FID and KID at 1 to 100 network evaluations (NFE) per image.

## What is in this repo

Everything lives in the `Flow-Matching-vs-Diffusion/` folder.

| Path | What it is |
|---|---|
| `The_last_notebook_ever_for_CS782(Current_Project_run).ipynb` | The whole project in one notebook: setup, U-Net, DDPM, flow matching, samplers, and every evaluation. Saved with the outputs of our final run. |
| `checkpoints/diffusion/ckpt_010000.pt` to `ckpt_050000.pt` | DDPM weights every 10,000 steps (about 51 MB each) |
| `checkpoints/flow/ckpt_010000.pt` to `ckpt_050000.pt` | Flow matching weights every 10,000 steps |
| `CIFAR-10 Dataset/cifar-10-batches-py/` | The standard CIFAR-10 python batches, so you do not need to download anything when running locally |
| `logs/eval/*.json`, `logs/eval/table1.csv` | Every number in the report (see the table below) |
| `logs/diffusion/`, `logs/flow/` | Training metadata (`run_meta.json`) and loss curves |
| `samples/` | Sample grids. `samples/compare/` is the 50k-step grid. `samples/compare_10000/` to `compare_50000/` are grids for each checkpoint. |
| `make_figures.py` | Redraws the FID and checkpoint figures |
| `figures/` | Report figures |

Each checkpoint file holds a dict with `"model"` (weights), `"opt"` (AdamW state) and `"step"`. There are no EMA weights.

## Setup

You need Python 3.10 or newer and a CUDA GPU. Our final run used Python 3.12.3 on an NVIDIA GeForce RTX 3060 (12 GB).

```
git clone https://github.com/EvilDuck300/cs782-flow-vs-diffusion.git
cd cs782-flow-vs-diffusion/Flow-Matching-vs-Diffusion
pip install torch torchvision "torchmetrics[image]" torch-fidelity pandas matplotlib tqdm pillow jupyter
```

The clone is large (about 700 MB) because it includes the checkpoints and CIFAR-10.

We did not pin package versions in the final run. If you hit an error, install the current releases of the packages above. FID can move by a fraction of a point between GPU types and library versions, so expect small differences.

## Running locally (what we did for the final results)

1. Start Jupyter from inside `Flow-Matching-vs-Diffusion/`. The notebook uses the current folder as its root, so this matters.
2. In the first setup cell, set `local = True`. The committed notebook may still say `local = False`.
3. Run all cells from top to bottom.

With `local = True` the notebook reads CIFAR-10 from `CIFAR-10 Dataset/`, loads the checkpoints from `checkpoints/`, and writes results to `logs/` and grids to `samples/`. It does not train. The training cells load `ckpt_050000.pt` unless you set `train_diff = True` or `train_fm = True`.

**Important about cached results.** The evaluation cells save each finished setting to the JSON files in `logs/eval/` and skip any setting that is already there. This lets a run resume after a crash. It also means that a fresh clone will just reprint our numbers. To recompute everything, move the old files out of the way first:

```
mkdir -p logs/eval_old && mv logs/eval/*.json logs/eval_old/
```

## Running on Google Colab

Set `local = False` (and pick a GPU runtime). In this mode the notebook:

- mounts Google Drive and unzips `MyDrive/checkpoints.zip` to `/content/ckz`. Zip the `checkpoints/` folder from this repo and upload it to your Drive root first.
- downloads CIFAR-10 with `gdown` if the dataset folder is missing. If the Drive link does not work for you, upload `CIFAR-10 Dataset/` from this repo next to the notebook instead.
- writes logs and samples to `MyDrive/cs782_project/`, so a dropped session does not lose results.

Do not mix GPU types inside one table.

## Settings

Both models use the same settings (`Cfg` class in the notebook).

| Setting | Value |
|---|---|
| U-Net | base 64 channels, multipliers (1, 2, 2, 2), time embedding 256, GroupNorm 8 groups, no attention, no dropout |
| Optimizer | AdamW, learning rate 2e-4, weight decay 0.01 (PyTorch default) |
| Batch | 128, shuffled, last partial batch dropped |
| Steps | 50,000, checkpoint every 10,000 |
| DDPM | T = 1000, linear betas 1e-4 to 0.02, noise-prediction MSE loss |
| DDIM | same checkpoint, eta = 0, clean-image estimate clipped to [-1, 1] each step |
| Flow matching | x_t = x_0 + t u with u = x_1 - (1 - 1e-4) x_0, velocity MSE loss, time fed as 1000 t |
| Flow sampler | RK4 in blocks of four calls plus Euler for leftovers (Euler and midpoint tested too) |
| Seed | 42 for weights, data order and every main table. Seeds 43 and 44 for the seed study. |
| Evaluation | `torchmetrics` FID (2,048 Inception features) and KID (subset size 1,000). 5,000 generated images per setting, batch 500, against all 10,000 test images. |

## How each result is produced

| Report item | Notebook cell | Output file |
|---|---|---|
| Real-vs-real floor (FID 7.83) | "FID and KID reference statistics" | `_floor` entry in `logs/eval/results.json` |
| Table 1 and FID vs NFE figure | "FID, KID and timing sweep" and "Table 1 and the FID vs NFE figure" | `results.json`, `table1.csv`, `fid_vs_nfe.png` |
| Sample grid | "Figure: samples by method and number of steps" | `samples/compare/grid_methods_by_steps.png` |
| Color statistics | "Per-channel color statistics" | printed only |
| Sanity check (DDIM eta=1 matches DDPM) | F1 | `sanity.json` |
| Clipping ablation | F2 | `clamp_ablation.json` |
| Seed study and error bars | F3 and F7 | `seeds.json`, `fid_vs_nfe_seeds.png` |
| Flow solver sweep | F4 | `flow_solver_sweep.json` |
| Checkpoint curve and per-checkpoint grids | F5 | `checkpoint_curve.json`, `samples/compare_XXXXX/` |
| 250 and 1,000 NFE | F6 | off by default (`RUN_LONG = False`), not in the report |

After the notebook finishes, run `python make_figures.py` from the same folder to redraw the report figures.

## Expected runtime

- Training (only if you retrain): about 1.5 hours per model. Our logs show 5,438 s for the DDPM and 5,423 s for flow matching.
- Full evaluation on an RTX 3060: roughly 2.5 to 3 hours, judging by the timestamps in the notebook log. One FID setting at 100 NFE takes a bit over 2 minutes of sampling plus the Inception pass. Each checkpoint in F5 takes about 3 minutes.
- If you run out of GPU memory, lower `EVAL_BS`. It does not change FID.

## Main results (seed 42, RTX 3060, 50k checkpoints)

FID, lower is better. 5,000 generated images against the CIFAR-10 test set. The real-vs-real floor is 7.83.

| NFE | DDPM | DDIM | Flow |
|---|---|---|---|
| 1 | 319.32 | 319.32 | 358.41 |
| 2 | 317.74 | 318.46 | 218.03 |
| 4 | 201.51 | 138.59 | 249.98 |
| 7 | 97.80 | 79.39 | 57.92 |
| 10 | 79.04 | 63.47 | 50.27 |
| 25 | 55.00 | 50.58 | 44.25 |
| 50 | 45.95 | 46.30 | 43.69 |
| 100 | 41.74 | 44.26 | 41.98 |

KID at 100 NFE is 0.030 (DDPM), 0.030 (DDIM) and 0.027 (flow). Over three seeds the FID standard deviation stays below 1 point. With the midpoint solver, flow reaches 69.78 at 4 NFE. DDPM and DDIM match at 1 NFE on purpose: one step from pure noise gives the same clean-image estimate in both samplers.

## Known limitations

Each model was trained once. FID uses 5,000 images, so it is not comparable to published 50,000-image numbers. We use raw weights with no EMA, and quality moves around between checkpoints (flow at 40k scores better at 100 NFE than flow at 50k). The diffusion samplers are first order while flow gets higher-order solvers.
