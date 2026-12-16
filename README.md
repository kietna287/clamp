> **Status (Ongoing — Controlled Re-Verification):** The released checkpoints reproduce the exploratory runs comparing `recipe_80ep` (10-step MSD) and `recipe_50ep_maini` (50-step MSD). Auditing the divergent trends between these two recipes identified two implementation confounders: (1) crafting APGD views in `train()` mode in the 50-epoch script (updating BatchNorm running statistics used by MSD), and (2) unmatched per-batch attack compute between `clamp` and `msd_at`. Controlled, compute-matched ablations with fixed `eval()`-mode BatchNorm and full-test 12-component AutoAttack tables are currently in progress.
# CLAMP: a representation term for robustness to the union of ℓ∞, ℓ2 and ℓ1 attacks

Code for CLAMP on CIFAR-10. A model is counted as robust on an image only if it classifies the image correctly with no attack and under every attack in all three threat models: ℓ∞ with ε = 8/255, ℓ2 with ε = 0.5 and ℓ1 with ε = 12.

The baseline, **msd_at**, is adversarial training on MSD examples (Maini et al., 2020), which already attack all three norms at once. **clamp** keeps that loss and adds a term on a small projection head: for every training image it crafts one adversarial view per norm, pulls each view toward the clean image, and pushes it away from the views of other classes. The aim is a feature space where the three kinds of attack land close to their clean image, so robustness in one norm carries over to the others.

## Method

**Training loss.** For a batch of $`B`$ images,

```math
\mathcal{L} = \frac{1}{B}\sum_{i=1}^{B} \mathrm{CE}\big(f(x_i^{\mathrm{msd}}),\, y_i\big) \;+\; w_t\,\big(\alpha\,\mathcal{L}_{\mathrm{push}} + \beta\,\mathcal{L}_{\mathrm{pull}}\big),
```

```math
\mathcal{L}_{\mathrm{pull}} = -\frac{1}{3B}\sum_{p}\sum_{i=1}^{B} \frac{\langle z_i^p,\ \bar z_i\rangle}{\tau},
\qquad
\mathcal{L}_{\mathrm{push}} = \frac{1}{3B}\sum_{p}\sum_{i=1}^{B} \log \sum_{(q,j):\ y_j \ne y_i} \exp\!\Big(\frac{\langle z_i^p,\ z_j^q\rangle}{\tau}\Big),
```

where

- $`f`$ is the PreAct ResNet-18 classifier and $`h(x) \in \mathbb{R}^{512}`$ its penultimate feature;
- $`x_i^{\mathrm{msd}}`$ is the MSD adversarial example of the clean pair $`(x_i, y_i)`$: at every step MSD takes an ℓ∞, an ℓ2 and an ℓ1 step from the same gradient and keeps the one with the highest loss;
- $`x_i^p`$ is the APGD adversarial view of $`x_i`$ in norm $`p \in \{\infty, 2, 1\}`$, 10 steps each;
- $`z = g(h(x)) / \lVert g(h(x)) \rVert`$ is the unit-norm embedding from the head $`g`$ (512 → 512 → 128); $`z_i^p`$ is the embedding of $`x_i^p`$;
- $`\bar z_i`$ is the embedding of the clean image $`x_i`$, with no gradient, so the pull moves the views and not the clean image;
- the push runs over the views of all three norms of every image of another class in the batch;
- $`\tau`$ is the temperature, $`\alpha`$ and $`\beta`$ the weights of the push and pull terms;
- $`w_t = \min(1, t/10)`$ grows linearly over the first 10 epochs.

msd_at is the same loss with $`w_t = 0`$. It still builds the head, so both methods start from the same weights. The head is used only in training; the saved checkpoints hold the classifier alone.

**Checkpoint selection.** After every epoch the model is attacked on train[49000:50000] with APGD (20 steps) in each norm, and the checkpoint with the highest union accuracy is kept as `val_best.pt`. The test set is used only by `evaluate.py`.

**Settings** (`configs.py`, the same in both recipes):

| Symbol | Meaning | `configs.py` | Value |
|---|---|---|---:|
| $`\alpha`$ | weight of the push term | `alpha` | 0.5 |
| $`\beta`$ | weight of the pull term | `beta` | 0.5 |
| $`\tau`$ | temperature | `tau` | 0.1 |
| | warm-up of $`w_t`$, epochs | `warmup_epochs` | 10 |
| | APGD steps per view | `view_steps` | 10 |
| | APGD steps for selection | `val_steps` | 20 |
| | batch size | `batch_size` | 128 |
| | SGD momentum, weight decay | `momentum`, `weight_decay` | 0.9, 5e-4 |

## Recipes

Both methods were trained with two recipes. `recipe_50ep_maini` is the training setting of Maini et al. (locuslab/robust_union, `CIFAR10/train.py`), with one change: their ℓ∞ radius of 0.03 is replaced by 8/255, so that training, selection and evaluation use the same threat triple.

| | `recipe_80ep` | `recipe_50ep_maini` |
|---|---|---|
| Epochs | 80 | 50 |
| Learning rate | 0.05, × 0.1 from epoch 70 | 0 → 0.1 at epoch 20 → 0.005 at epoch 40 → 0 at epoch 50, linear |
| MSD steps | 10 | 50 |
| Epoch counter for learning rate and $`w_t`$ | starts at 0 | starts at 1 |
| APGD views | crafted in eval mode, before the CE forward | crafted in train mode, after the CE forward |
| APGD-ℓ1 starting sparsity | 0.05 | 0.2 |
| Data order | one random stream from the seed | reseeded at every epoch |

The last four rows come from the original scripts and are kept so the released checkpoints can be reproduced; see the notes at the end.

## Code base

Python 3.10+ and PyTorch 2.x.

```
pip install -r requirements.txt
```

| File | Content |
|---|---|
| `configs.py` | the two recipes |
| `dataset.py` | CIFAR-10 training loader and the train/selection split |
| `models.py` | PreAct ResNet-18 and the projection head |
| `attacks.py` | MSD and APGD training attacks |
| `clamp.py` | the CLAMP term |
| `train.py` | training entry point |
| `evaluate.py` | test-set evaluation with AutoAttack |
| `test_subset_1000.json` | indices of the 1,000-image test subset |

## Running experiments

```
python train.py --recipe recipe_80ep --method clamp --seed 0
python train.py --recipe recipe_80ep --method msd_at --seed 0
python train.py --recipe recipe_50ep_maini --method clamp --seed 0
```

Each run writes `val_best.pt`, `last.pt` and `train.json` to `runs/<recipe>/<method>/seed<seed>/`. Running the same command again resumes from `last.pt`.

```
python evaluate.py --ckpt runs/recipe_80ep/clamp/seed0/val_best.pt --subset 1000
```

Evaluation runs twelve AutoAttack attacks one at a time: APGD-CE, APGD-DLR, FAB-T (100 steps) and Square (5,000 queries) in each of the three norms, with one restart and seed 20260709. It reports clean accuracy, accuracy under each attack, per-norm accuracy, the union over the three APGD-CE attacks, and the union over all twelve, which is the main number. `--subset 1000` uses a class-balanced subset of 100 images per class; the default is the full test set.

## Results

Union accuracy of each `val_best.pt` on the selection split (train[49000:50000], APGD with 20 steps in each norm), as recorded in its `train.json`. These are the numbers used to pick the checkpoint, not test results. No test-set numbers are reported here; `evaluate.py` computes them for any checkpoint.

| Recipe | Method | Seeds | Union accuracy (%) | Mean (%) |
|---|---|---|---|---|
| `recipe_80ep` | `clamp` | 0, 2, 3 | 47.3, 46.2, 46.1 | 46.5 |
| `recipe_80ep` | `msd_at` | 0, 2, 3 | 44.0, 44.7, 43.3 | 44.0 |
| `recipe_50ep_maini` | `clamp` | 0, 1 | 47.7, 48.9 | 48.3 |
| `recipe_50ep_maini` | `msd_at` | 0, 1 | 48.1, 49.2 | 48.7 |

## Checkpoints

The `val_best.pt` of every run, its `train.json`, and a `SHA256SUMS` file are in one [Google Drive folder](https://drive.google.com/drive/folders/1wurP_23VE4CnyyLhWAFDFhiZkDDg5iOl):

```
clamp_ckpt/
  recipe_80ep/clamp/seed{0,2,3}/
  recipe_80ep/msd_at/seed{0,2,3}/
  recipe_50ep_maini/clamp/seed{0,1}/
  recipe_50ep_maini/msd_at/seed{0,1}/
```

```
python evaluate.py --ckpt clamp_ckpt/recipe_80ep/clamp/seed0/val_best.pt
```

The 50-epoch runs also have a `val_best_meta.pt` metadata file from the original script; it is missing for `recipe_50ep_maini/clamp/seed0`.

To check a download, run `sha256sum -c SHA256SUMS` (Linux) or `shasum -a 256 -c SHA256SUMS` (macOS) inside `clamp_ckpt`. The expected hashes are:

| Run | sha256 of `val_best.pt` |
|---|---|
| `recipe_80ep/clamp/seed0` | `f02924cb230b6f355ccb831f7f82e89dbc0496ac7b5e678c3fb1dee616f1e6e1` |
| `recipe_80ep/clamp/seed2` | `c6f24dd50b889e437fdae480158ec37a2e30560e8b95626b5f0b4596276cdad3` |
| `recipe_80ep/clamp/seed3` | `5ca4e558b47add9ace555772c4284df9899408a7577335a0e86ae7a8f1ae9e12` |
| `recipe_80ep/msd_at/seed0` | `e1dd1dac79854ca4a951f1eb3a16ef51ce27ba9fa8e226d172a36ed46bae7fa8` |
| `recipe_80ep/msd_at/seed2` | `a224ed1df317526b5b328f96e31f528a1cd03fb4b7b776e6000ca3dcfa3452b3` |
| `recipe_80ep/msd_at/seed3` | `3885c6e1fdfcf4f802a4545eadc84268e8c708b7d94eafe241fcbb560cc4f4bd` |
| `recipe_50ep_maini/clamp/seed0` | `9e8ea901ab4676c1dfa35a9f5563ff40a83b348ae97487763742eac3bebb9fa1` |
| `recipe_50ep_maini/clamp/seed1` | `64b8f812ff0105ce3767a280e17bebaef332315dbfde1b8d5895f06db49d5cc8` |
| `recipe_50ep_maini/msd_at/seed0` | `469975cb1f8d1760ad1dc5a37cfe487112c95576418d0c396f95499b8d08cb2a` |
| `recipe_50ep_maini/msd_at/seed1` | `cde00aea9a7e1d80dec94c9d3187830e2774c7073b15d7a494aae1fd863e886c` |

## Notes on the original runs

The code keeps these choices of the original runs, so it reproduces them:

- The 50-epoch runs came from a separate script. It counted epochs from 1, crafted the APGD views in train mode after the CE forward (so these attacks also update the BatchNorm running statistics, which MSD then uses on the next batch), started APGD-ℓ1 at sparsity 0.2 and reseeded the data order at every epoch with `seed * 10000 + epoch`. The 80-epoch script did none of these.
- MSD always runs with BatchNorm in eval mode.
- The data loader uses 2 workers. Each worker has its own random stream for cropping and flipping, so the number of workers changes the augmentation and the trajectory.
- The `train.json` files of the original runs record the settings and the selection history but no commit; each checkpoint is identified by its sha256 in `SHA256SUMS`.

## References

- P. Maini, E. Wong, J. Z. Kolter. *Adversarial Robustness Against the Union of Multiple Perturbation Models.* ICML 2020. Code: locuslab/robust_union.
- F. Croce, M. Hein. *Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks.* ICML 2020. Code: fra31/auto-attack.
- E. Jiang, G. Singh. *RAMP: Boosting Adversarial Robustness Against Multiple ℓp Perturbations for Universal Robustness.* NeurIPS 2024. Code: uiuc-focal-lab/ramp, whose `apgd_train` (`autopgd_train.py`) is the training APGD used here.

`msd` and `apgd` in `attacks.py` are adapted from `msd_v0` in locuslab/robust_union and `apgd_train` in RAMP; those parts remain under the terms of their original repositories.
