"""The two training recipes. Both train msd_at (MSD adversarial training) and clamp (msd_at plus
the CLAMP term) on the same splits, model and threat triple."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    name: str
    epochs: int
    lr: float
    lr_schedule: str                  # "step": x0.1 at each milestone; "one_cycle": 0 -> lr -> 0.005 -> 0
    msd_steps: int
    milestones: tuple = ()
    batch_size: int = 128
    momentum: float = 0.9
    weight_decay: float = 5e-4
    alpha: float = 0.5                # weight of the push term
    beta: float = 0.5                 # weight of the pull term
    tau: float = 0.1
    warmup_epochs: int = 10           # alpha and beta grow linearly over these epochs
    view_steps: int = 10              # APGD steps for each CLAMP view
    val_steps: int = 20               # APGD steps for the validation union accuracy
    num_workers: int = 2
    # The 50-epoch runs came from a separate script. These fields keep its conventions,
    # so both recipes reproduce their checkpoints.
    first_epoch: int = 0              # epoch counter used for the lr and the warm-up: 0 or 1
    views_bn_train: bool = False      # craft the CLAMP views in train mode, after the CE forward
    views_is_train: bool = True       # APGD l1 starting sparsity: 0.05 if True, 0.2 if False
    reshuffle_seed_per_epoch: bool = False   # reseed the data order at every epoch


RECIPES = {
    "recipe_80ep": Recipe("recipe_80ep", epochs=80, lr=0.05, lr_schedule="step",
                          milestones=(70,), msd_steps=10),
    # Training setting of Maini et al. (locuslab/robust_union, CIFAR10/train.py),
    # with the l-inf radius changed from 0.03 to 8/255.
    "recipe_50ep_maini": Recipe("recipe_50ep_maini", epochs=50, lr=0.1, lr_schedule="one_cycle",
                                msd_steps=50, first_epoch=1, views_bn_train=True,
                                views_is_train=False, reshuffle_seed_per_epoch=True),
}

METHODS = ("msd_at", "clamp")
