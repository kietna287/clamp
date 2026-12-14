"""Training attacks: MSD for the classification loss, APGD for the three CLAMP views.

Both work in [0, 1] pixel space. `msd` follows `msd_v0` in locuslab/robust_union
(CIFAR10/cifar_funcs.py) and `apgd` follows `apgd_train` in RAMP (autopgd_train.py).
"""
import math

import torch
import torch.nn.functional as F

NORMS = ("Linf", "L2", "L1")
EPS = {"Linf": 8 / 255, "L2": 0.5, "L1": 12.0}


# ---------------------------------------------------------------- MSD

def _l2_norm(z):
    return z.view(z.shape[0], -1).norm(dim=1)[:, None, None, None]


def _l1_direction(grad, delta, x, gap, k):
    """Sign of the k largest gradient entries, skipping pixels already at the box edge."""
    x_curr = x + delta
    b, c, p = x.shape[0], x.shape[1], x.shape[2]
    blocked = ((grad < 0) * (x_curr <= gap) + (grad > 0) * (x_curr >= 1 - gap)
               + (x_curr <= 0) + (x_curr >= 1))
    g = grad.view(b, 1, -1).clone()
    g[blocked.view(b, 1, -1)] = 0
    kth = g.abs().float().topk(k, dim=2)[0][:, :, -1].unsqueeze(1)
    return ((g.abs() >= kth).float() * g.sign()).view(b, c, p, p)


def _project_simplex(v, s):
    b = v.shape[0]
    u, _ = torch.sort(v.view(b, 1, -1), descending=True)
    n = u.shape[2]
    cssv = u.cumsum(dim=2)
    comp = (u * torch.arange(1, n + 1, device=v.device, dtype=v.dtype) > (cssv - s)).to(v.dtype)
    rho = torch.argmax(comp.cumsum(dim=2) + (comp - 1).cumsum(dim=2), dim=2).view(b)
    c = torch.stack([cssv[i, 0, rho[i]] for i in range(b)]).to(v.device) - s
    theta = (c / (rho.to(v.dtype) + 1)).view(b, 1, 1, 1)
    return (v - theta).clamp(min=0)


def _project_l1_ball(x, eps):
    u = x.abs()
    if (u.view(u.shape[0], -1).sum(dim=1) <= eps).all():
        return x
    return _project_simplex(u, eps).view_as(x) * x.sign()


def msd(model, x, y, steps, alpha_linf=0.003, alpha_l2=0.05, alpha_l1=0.05):
    """Multi steepest descent: one gradient per step, an l2, linf and l1 candidate step,
    and each image keeps the candidate with the highest loss. Runs with BatchNorm in eval mode."""
    was_training = model.training
    model.eval()
    delta = torch.zeros_like(x)
    for _ in range(steps):
        delta.requires_grad_(True)
        grad = torch.autograd.grad(F.cross_entropy(model(x + delta), y), delta)[0]
        with torch.no_grad():
            d = delta.detach()
            d_l2 = d + alpha_l2 * grad / _l2_norm(grad).clamp(min=1e-12)
            d_l2 = d_l2 * (EPS["L2"] / _l2_norm(d_l2).clamp(min=EPS["L2"]))
            d_l2 = torch.min(torch.max(d_l2, -x), 1 - x)
            d_linf = (d + alpha_linf * grad.sign()).clamp(-EPS["Linf"], EPS["Linf"])
            d_linf = torch.min(torch.max(d_linf, -x), 1 - x)
            k = int(torch.randint(5, 21, (1,)).item())
            a1 = alpha_l1 / k * 20.0
            d_l1 = _project_l1_ball(d + a1 * _l1_direction(grad, d, x, a1, k), EPS["L1"])
            d_l1 = torch.min(torch.max(d_l1, -x), 1 - x)
            best = d.clone()
            best_loss = torch.full((x.shape[0],), -1.0, device=x.device)
            for cand in (d_l1, d_l2, d_linf):
                loss = F.cross_entropy(model(x + cand), y, reduction="none")
                keep = loss >= best_loss
                best[keep] = cand[keep]
                best_loss = torch.max(best_loss, loss)
            delta = best
    model.train(was_training)
    return (x + delta).detach()


# ---------------------------------------------------------------- APGD

def _l1_projection(x2, y2, eps1):
    """delta such that ||y2 + delta||_1 = eps1 and 0 <= x2 + y2 + delta <= 1."""
    x = x2.clone().float().view(x2.shape[0], -1)
    y = y2.clone().float().view(y2.shape[0], -1)
    sigma = y.clone().sign()
    u = torch.min(torch.zeros_like(y), torch.min(1 - x - y, x + y))
    l = -torch.clone(y).abs()
    d = u.clone()
    bs, indbs = torch.sort(-torch.cat((u, l), 1), dim=1)
    bs2 = torch.cat((bs[:, 1:], torch.zeros(bs.shape[0], 1).to(bs.device)), 1)
    inu = 2 * (indbs < u.shape[1]).float() - 1
    size1 = inu.cumsum(dim=1)
    s1 = -u.sum(dim=1)
    c = eps1 - y.clone().abs().sum(dim=1)
    c2 = (s1 + c < 0).nonzero().squeeze(1)
    s = s1.unsqueeze(-1) + torch.cumsum((bs2 - bs) * size1, dim=1)
    lb = torch.zeros_like(c2).float()
    ub = torch.ones_like(lb) * (bs.shape[1] - 1)
    for _ in range(int(torch.ceil(torch.log2(torch.tensor(bs.shape[1]).float())))):
        mid = torch.floor((lb + ub) / 2.)
        below = s[c2, mid.type(torch.LongTensor)] + c[c2] < 0
        lb[below] = mid[below]
        ub[~below] = mid[~below]
    lb2 = lb.long()
    alpha = (-s[c2, lb2] - c[c2]) / size1[c2, lb2 + 1] + bs2[c2, lb2]
    d[c2] = -torch.min(torch.max(-u[c2], alpha.unsqueeze(-1)), -l[c2])
    return (sigma * d).view(x2.shape)


def _check_oscillation(x, j, k, k3=0.75):
    t = torch.zeros(x.shape[1]).to(x.device)
    for i in range(k):
        t += (x[j - i] > x[j - i - 1]).float()
    return (t <= k * k3 * torch.ones_like(t)).float()


def apgd(model, x, y, norm, n_iter=10, is_train=True):
    """APGD with cross-entropy; returns the highest-loss iterate. It does not change the
    BatchNorm mode, so the caller decides whether BatchNorm runs in train or eval mode.
    is_train only sets the starting sparsity of the l1 attack (0.05 if True, 0.2 if False)."""
    eps = EPS[norm]
    ndims = len(x.shape) - 1
    x_adv = x.clone().clamp(0., 1.)
    x_best = x_adv.clone()
    loss_steps = torch.zeros([n_iter, x.shape[0]], device=x.device)
    n_fts = math.prod(x.shape[1:])
    if norm in ("Linf", "L2"):
        k = max(int(0.22 * n_iter), 1)
        n_iter_min = max(int(0.06 * n_iter), 1)
        size_decr = max(int(0.03 * n_iter), 1)
        alpha = 2.
    else:
        k = max(int(.04 * n_iter), 1)
        topk = (.05 if is_train else .2) * torch.ones([x.shape[0]], device=x.device)
        sp_old = n_fts * torch.ones_like(topk)
        alpha = 1.
    step_size = alpha * eps * torch.ones([x.shape[0], *[1] * ndims], device=x.device)
    counter = 0

    x_adv.requires_grad_()
    loss_indiv = F.cross_entropy(model(x_adv), y, reduction="none")
    grad = torch.autograd.grad(loss_indiv.sum(), [x_adv])[0].detach()
    grad_best = grad.clone()
    x_adv.detach_()
    loss_best = loss_indiv.detach().clone()
    loss_best_last_check = loss_best.clone()
    reduced_last_check = torch.ones_like(loss_best)
    rows = torch.arange(x.shape[0], device=x.device)
    x_adv_old = x_adv.clone()

    for i in range(n_iter):
        x_adv = x_adv.detach()
        grad2 = x_adv - x_adv_old
        x_adv_old = x_adv.clone()
        a = 0.75 if i > 0 else 1.0
        if norm == "Linf":
            x_adv_1 = x_adv + step_size * torch.sign(grad)
            x_adv_1 = torch.clamp(torch.min(torch.max(x_adv_1, x - eps), x + eps), 0.0, 1.0)
            x_adv_1 = torch.clamp(torch.min(torch.max(
                x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a), x - eps), x + eps), 0.0, 1.0)
        elif norm == "L2":
            def project(z):
                r = (z - x).view(x.shape[0], -1).pow(2).sum(-1).sqrt().view(-1, 1, 1, 1)
                return torch.clamp(x + (z - x) / (r + 1e-12) * torch.min(eps * torch.ones_like(x), r), 0.0, 1.0)
            g_norm = grad.pow(2).view(x.shape[0], -1).sum(-1).sqrt().view(-1, 1, 1, 1)
            x_adv_1 = project(x_adv + step_size * grad / (g_norm + 1e-12))
            x_adv_1 = project(x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a))
        else:
            grad_topk = grad.abs().view(x.shape[0], -1).sort(-1)[0]
            topk_curr = torch.clamp((1. - topk) * n_fts, min=0, max=n_fts - 1).long()
            grad_topk = grad_topk[rows, topk_curr].view(-1, *[1] * ndims)
            sparsegrad = grad * (grad.abs() >= grad_topk).float()
            x_adv_1 = x_adv + step_size * sparsegrad.sign() / (
                sparsegrad.sign().abs().view(x.shape[0], -1).sum(dim=-1).view(-1, 1, 1, 1) + 1e-10)
            delta_u = x_adv_1 - x
            x_adv_1 = x + delta_u + _l1_projection(x, delta_u, eps)
        x_adv = x_adv_1 + 0.

        x_adv.requires_grad_()
        loss_indiv = F.cross_entropy(model(x_adv), y, reduction="none")
        if i < n_iter - 1:
            grad = torch.autograd.grad(loss_indiv.sum(), [x_adv])[0].detach()
        x_adv.detach_()
        loss_indiv = loss_indiv.detach()

        loss_steps[i] = loss_indiv
        improved = (loss_indiv > loss_best).nonzero().squeeze()
        x_best[improved] = x_adv[improved].clone()
        grad_best[improved] = grad[improved].clone()
        loss_best[improved] = loss_indiv[improved]
        counter += 1

        if counter == k:
            if norm in ("Linf", "L2"):
                fl_osc = _check_oscillation(loss_steps, i, k)
                fl_no_impr = (1. - reduced_last_check) * (loss_best_last_check >= loss_best).float()
                fl_osc = torch.max(fl_osc, fl_no_impr)
                reduced_last_check = fl_osc.clone()
                loss_best_last_check = loss_best.clone()
                if fl_osc.sum() > 0:
                    idx = (fl_osc > 0).nonzero().squeeze()
                    step_size[idx] /= 2.0
                    x_adv[idx] = x_best[idx].clone()
                    grad[idx] = grad_best[idx].clone()
                k = max(k - size_decr, n_iter_min)
            else:
                sp_curr = (x_best - x != 0).view(x.shape[0], -1).sum(-1)
                fl_redtopk = (sp_curr / sp_old) < .95
                topk = sp_curr / n_fts / 1.5
                step_size[fl_redtopk] = alpha * eps
                step_size[~fl_redtopk] /= 1.5
                step_size.clamp_(alpha * eps / 10., alpha * eps)
                sp_old = sp_curr.clone()
                x_adv[fl_redtopk] = x_best[fl_redtopk].clone()
                grad[fl_redtopk] = grad_best[fl_redtopk].clone()
            counter = 0
    return x_best
