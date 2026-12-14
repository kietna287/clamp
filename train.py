"""Train msd_at or clamp on CIFAR-10 with one of the two recipes.

The checkpoint with the best union accuracy on train[49000:50000] is saved as val_best.pt.
Rerunning the same command resumes from last.pt.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from attacks import NORMS, apgd, msd
from clamp import clamp_loss
from configs import METHODS, RECIPES
from dataset import VAL, tensors, train_loader
from models import ClampNet


def learning_rate(r, t):
    if r.lr_schedule == "step":
        return r.lr * 0.1 ** sum(t >= m for m in r.milestones)
    knots = [0, r.epochs * 2 // 5, r.epochs * 4 // 5, r.epochs]
    return float(np.interp([t], knots, [0, r.lr, 0.005, 0])[0])


def union_accuracy(model, x, y, steps, batch_size=250):
    """Fraction of images that stay correct under APGD in every norm."""
    model.eval()
    robust = torch.ones(len(y), dtype=torch.bool, device=y.device)
    for norm in NORMS:
        for i in range(0, len(y), batch_size):
            xb, yb = x[i:i + batch_size], y[i:i + batch_size]
            x_adv = apgd(model, xb, yb, norm, steps, is_train=False)
            with torch.no_grad():
                robust[i:i + batch_size] &= model(x_adv).argmax(1) == yb
    return robust.float().mean().item()


def craft_views(model, x, y, r):
    return [apgd(model, x, y, norm, r.view_steps, r.views_is_train) for norm in NORMS]


def train_epoch(model, loader, optimizer, r, method, epoch):
    t = epoch + r.first_epoch
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(r, t)
    w = min(1.0, t / r.warmup_epochs)
    device = next(model.parameters()).device
    total, n = 0.0, 0
    model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_msd = msd(model, x, y, r.msd_steps)
        # The 80-epoch script crafted the views in eval mode before the CE forward; the
        # 50-epoch script crafted them in train mode after it. The order changes the
        # BatchNorm running statistics, which MSD uses in eval mode on the next batch.
        if method == "clamp" and not r.views_bn_train:
            model.eval()
            views = craft_views(model, x, y, r)
            model.train()
        loss = F.cross_entropy(model(x_msd), y)
        if method == "clamp":
            if r.views_bn_train:
                views = craft_views(model, x, y, r)
            loss = loss + clamp_loss(model, x, views, y, w * r.alpha, w * r.beta, r.tau)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss in epoch {epoch}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item()
        n += 1
    return total / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", choices=RECIPES, default="recipe_80ep")
    parser.add_argument("--method", choices=METHODS, default="clamp")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default="./data")
    parser.add_argument("--out", default=None, help="default: runs/<recipe>/<method>/seed<seed>")
    args = parser.parse_args()

    r = RECIPES[args.recipe]
    out = args.out or os.path.join("runs", r.name, args.method, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    model = ClampNet().to(device)    # msd_at builds the head too, so both methods start from the same weights
    optimizer = torch.optim.SGD(model.parameters(), lr=r.lr, momentum=r.momentum,
                                weight_decay=r.weight_decay)
    loader = train_loader(args.data, r.batch_size, args.seed, r.num_workers)
    x_val, y_val = (t.to(device) for t in tensors(args.data, True, VAL))

    start, best, history = 0, -1.0, []
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        loader.generator.set_state(state["loader_rng"])
        start, best, history = state["epoch"] + 1, state["best"], state["history"]
        print(f"resumed after epoch {state['epoch']}")

    for epoch in range(start, r.epochs):
        if r.reshuffle_seed_per_epoch:
            loader.generator.manual_seed(args.seed * 10_000 + epoch)
        loss = train_epoch(model, loader, optimizer, r, args.method, epoch)
        val = union_accuracy(model, x_val, y_val, r.val_steps)
        history.append({"epoch": epoch, "loss": loss, "val_union": val})
        print(f"epoch {epoch:2d}  loss {loss:.4f}  val union {val:.4f}")
        if val > best:
            best = val
            torch.save({"model": model.backbone.state_dict()}, os.path.join(out, "val_best.pt"))
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "best": best, "history": history, "rng": torch.get_rng_state(),
                    "loader_rng": loader.generator.get_state()}, last)

    with open(os.path.join(out, "val_best.pt"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(out, "train.json"), "w") as f:
        json.dump({"recipe": r.name, "method": args.method, "seed": args.seed,
                   "best_val_union": best, "val_best_sha256": sha, "history": history}, f, indent=2)


if __name__ == "__main__":
    main()
