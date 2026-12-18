# CLAMP: a representation term for union robustness (ℓ∞, ℓ2, ℓ1)

**Status: ongoing.** Early results are mixed and are being re-checked under controlled settings. Nothing here is a final claim.

## Idea
This repository is initial work to experiment an idea: whether pulling the ℓ∞, ℓ2 and ℓ1 adversarial views of an image toward its clean embedding helps union robustness on top of MSD adversarial training. The goal at this stage is an observation to investigate, not a final method.

A model counts as robust on an image only if it is correct on the clean image and under every attack in all three threat models (ℓ∞ ε = 8/255, ℓ2 ε = 0.5, ℓ1 ε = 12).

## Method 
```math
\mathcal{L} = \mathrm{CE}\big(f(x^{\mathrm{msd}}), y\big) + w_t\big(\alpha\,\mathcal{L}_{\mathrm{push}} + \beta\,\mathcal{L}_{\mathrm{pull}}\big)
```

```math
\mathcal{L}_{\mathrm{pull}} = -\frac{1}{3B}\sum_{p}\sum_{i=1}^{B}\frac{\langle z_i^{p},\ \mathrm{sg}(\bar z_i)\rangle}{\tau},
\qquad
\mathcal{L}_{\mathrm{push}} = \frac{1}{3B}\sum_{p}\sum_{i=1}^{B}\log\!\sum_{(q,j):\,y_j\neq y_i}\exp\!\Big(\frac{\langle z_i^{p},\ z_j^{q}\rangle}{\tau}\Big)
```

- $x^{\mathrm{msd}}$: MSD adversarial example (baseline loss, unchanged).
- $z_i^{p}$: unit-norm embedding of the APGD view of image $i$ in norm $p \in \{\infty, 2, 1\}$ (10 steps).
- $\bar z_i$: embedding of the clean image; $\mathrm{sg}$ = stop-gradient, so only the views move.
- $\tau$: temperature; $w_t = \min(1, t/10)$ ramps up over the first 10 epochs.
- Setup: PreAct ResNet-18, CIFAR-10, projection head 512 → 512 → 128 used only in training.

The pull term is an alignment loss toward a stop-gradient clean anchor (as in SimSiam), and the push term is a supervised, decoupled contrastive term over other-class views (in the spirit of SupCon and Decoupled Contrastive Learning).

## Early findings
Test-set union accuracy over 12 AutoAttack components (APGD-CE, APGD-DLR, FAB-T, Square × 3 norms) on the full 10,000-image CIFAR-10 test set, averaged over the released seeds (see Checkpoints):
| Recipe | MSD steps | CLAMP vs MSD-AT |
|---|---|---|
| 80 epochs | 10 | +2.65 pp |
| 50 epochs (Maini et al.) | 50 | −0.96 pp |

The gain does not hold under the stronger recipe. Auditing the two scripts found two confounders:
1. In the 50-epoch script, the APGD views were crafted in train mode, so they updated BatchNorm running statistics that MSD then used.
2. CLAMP runs 3 × 10 extra APGD steps per batch, so it sees more attack compute than MSD-AT.

## Next steps
- Re-run both recipes with BatchNorm fixed in eval mode during attack generation.
- Match per-batch attack compute between CLAMP and MSD-AT.
- Evaluate on the full test set with all 12 attacks.
- Find where the gain comes from, and when it reverses, across recipes and attack budgets.

## Code
python train.py --recipe recipe_80ep --method clamp --seed 0
python evaluate.py --ckpt runs/recipe_80ep/clamp/seed0/val_best.pt

configs.py, dataset.py, models.py, attacks.py, clamp.py, train.py, evaluate.py.
Checkpoints are kept with a SHA256SUMS file and are available on request.

## References
- Maini, Wong, Kolter. Adversarial Robustness Against the Union of Multiple Perturbation Models. ICML 2020.
- Croce, Hein. Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. ICML 2020.
- Jiang, Singh. RAMP. NeurIPS 2024 (source of the training APGD).
MSD and APGD in attacks.py are adapted from locuslab/robust_union and uiuc-focal-lab/ramp and stay under their original licenses.
