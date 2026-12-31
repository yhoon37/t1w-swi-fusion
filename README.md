# T1w-SWI MRI fusion network

Training code for the fusion network in the master's thesis *Multimodal MRI Fusion for the Analysis of Atypical Parkinsonian Syndromes* (Young Hoon Lim, Pusan National University, 2027).

The network fuses a T1-weighted (T1w) slice and a registered susceptibility-weighted (SWI) slice into one image. It is trained without ground truth, using a loss that keeps dark, iron-related SWI signal and suppresses artifacts at the brain boundary. The project website is in `docs/`.

This repository contains the training code only. Patient images, trained weights, segmentation and classification code are not included.

## Setup

```
pip install -r requirements.txt
```

The code was checked with Python 3.13, PyTorch 2.9.1 and Lightning 2.6.0. MONAI 1.6.2 failed to import with PyTorch 2.16, so keep the pinned PyTorch version.

## Quick check with synthetic images

```
python scripts/make_synthetic_data.py
python train.py --config configs/fusion.yaml data.csv=data/synthetic/slices.csv data.batch_size=4 data.num_workers=0 train.epochs=2
```

The synthetic images are simple ellipses. They only show that training runs.

## Train on your own data

1. Register SWI to T1w, extract axial slices and scale each slice to the range 0 to 1.
2. Save every slice as a 2D NumPy array (`.npy`). T1w and SWI slices of a pair must have the same size. The thesis used 192 x 192.
3. List the pairs in a CSV file. Relative paths are resolved against the folder of the CSV.

```
t1,swi,split
case01_t1_080.npy,case01_swi_080.npy,train
case02_t1_080.npy,case02_swi_080.npy,val
```

4. Start training:

```
python train.py --config configs/fusion.yaml data.csv=/path/to/slices.csv
```

Results go to `runs/fusion`: checkpoints, a CSV log and one preview image per epoch (T1w, SWI and fused, left to right). Validation uses averaged (EMA) weights. Checkpoints store them as `ema_state_dict`; use these for inference.

## Configuration

`configs/fusion.yaml` follows the loss equations of the thesis. Any value can be changed on the command line.

| Ablation setting | Overrides |
|---|---|
| A1 (proposed) | none |
| A2 | `loss.gradient.clip_swi=false` |
| A3 | `loss.intensity.mode=max` |
| A4 | `loss.intensity.mode=max loss.gradient.clip_swi=false loss.ssim_alpha=0.5 loss.weights=[20,100,50]` |
| A5 | `loss.ssim_alpha=0.5 loss.weights=[20,100,50]` |

- `loss.intensity.blur_swi` smooths SWI before the intensity target is computed. `loss.gradient.mask_swi` removes SWI gradients near the foreground boundary. Both are optional and off by default.
- `data.batch_size` is per GPU.
- The learning rate milestones count optimizer steps. In a run shorter than 250,000 steps the learning rate stays constant.

## Files

| Path | Content |
|---|---|
| `train.py` | Training entry point and weight averaging |
| `models/swinfusion.py` | Fusion network |
| `models/losses.py` | Intensity, gradient and SSIM losses |
| `models/fusion_module.py` | Lightning module |
| `data/dataset.py` | Slice dataset and loaders |

## Acknowledgement

The network code is based on [SwinFusion](https://github.com/Linfeng-Tang/SwinFusion) and [SwinIR](https://github.com/JingyunLiang/SwinIR). See `THIRD_PARTY_NOTICES.md`.
