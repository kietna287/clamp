"""Union robustness of a checkpoint on the CIFAR-10 test set.

Twelve AutoAttack attacks run one at a time, each with 100 steps (Square: 5000 queries),
one restart and seed 20260709: APGD-CE, APGD-DLR, FAB-T and Square in l-inf (8/255),
l2 (0.5) and l1 (12). An image counts as robust only if it is classified correctly after
every attack. Images that are wrong without an attack stay wrong after it, so the union
also requires clean accuracy.
"""
import argparse
import json

import torch
from autoattack import AutoAttack

from attacks import EPS, NORMS
from dataset import tensors
from models import PreActResNet18

ATTACKS = ("apgd-ce", "apgd-dlr", "fab-t", "square")
SEED = 20260709


def robust_mask(model, x, y, norm, attack, batch_size):
    adversary = AutoAttack(model, norm=norm, eps=EPS[norm], version="custom", attacks_to_run=[attack],
                           device=x.device, seed=SEED, verbose=False)
    for a in (adversary.apgd, adversary.apgd_targeted, adversary.fab):
        a.n_iter, a.n_restarts = 100, 1
    adversary.square.n_queries, adversary.square.n_restarts = 5000, 1
    x_adv = adversary.run_standard_evaluation(x, y, bs=batch_size)
    with torch.no_grad():
        return torch.cat([model(x_adv[i:i + batch_size]).argmax(1) for i in range(0, len(y), batch_size)]) == y


def evaluate(model, x, y, batch_size=250):
    with torch.no_grad():
        clean = torch.cat([model(x[i:i + batch_size]).argmax(1) for i in range(0, len(y), batch_size)]) == y
    masks = {(n, a): robust_mask(model, x, y, n, a, batch_size) for n in NORMS for a in ATTACKS}
    acc = lambda m: m.float().mean().item()
    union = torch.stack(list(masks.values())).all(0)
    apgd_union = torch.stack([masks[(n, "apgd-ce")] for n in NORMS]).all(0)
    return {
        "clean": acc(clean),
        "per_attack": {f"{a}_{n}": acc(m) for (n, a), m in masks.items()},
        "per_norm": {n: acc(torch.stack([masks[(n, a)] for a in ATTACKS]).all(0)) for n in NORMS},
        "apgd_ce_union": acc(apgd_union),
        "union": acc(union),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", default="./data")
    parser.add_argument("--subset", choices=("1000", "10000"), default="10000",
                        help="1000: the class-balanced subset in test_subset_1000.json; 10000: the full test set")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PreActResNet18().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    model.eval()
    if args.subset == "1000":
        with open("test_subset_1000.json") as f:
            indices = json.load(f)["indices"]
    else:
        indices = range(10000)
    x, y = (t.to(device) for t in tensors(args.data, False, indices))
    print(json.dumps(evaluate(model, x, y), indent=2))


if __name__ == "__main__":
    main()
