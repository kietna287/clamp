"""The CLAMP term: pull each adversarial view toward its clean image, push it away from
the adversarial views of other classes."""
import torch


def clamp_loss(model, x, views, y, alpha, beta, tau=0.1):
    """alpha * push + beta * pull, on unit-norm embeddings.

    x: clean batch (B images); views: the three adversarial batches (l-inf, l2, l1).
    pull: mean of -cos(z_view, z_clean) / tau, with the clean embedding detached.
    push: mean over views of logsumexp(cos(z_view, z_neg) / tau) over the views of other classes.
    """
    with torch.no_grad():
        z_clean = model.embed(x)
    z = torch.cat([model.embed(v) for v in views])
    labels = y.repeat(len(views))

    pull = (-(z * z_clean.repeat(len(views), 1)).sum(1) / tau).mean()

    other_class = labels[:, None] != labels[None, :]
    logits = (z @ z.t() / tau).masked_fill(~other_class, float("-inf"))
    push = torch.logsumexp(logits[other_class.any(1)], dim=1).mean()
    return alpha * push + beta * pull
