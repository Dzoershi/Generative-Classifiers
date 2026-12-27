"""Untargeted pixel-space attacks shared by both model families."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Attack:
    method: str = "PGD"
    loss: str = "ce"
    steps: int = 40
    alpha: float | None = 0.01
    random_start: bool = True
    clip_start: bool = False
    k: int = 10
    eot: int = 1


def scores(model, x, k=10):
    if hasattr(model, "scores"):
        return model.scores(x, k)
    if hasattr(model, "classify"):
        return model.classify(x, k)
    return model(x)


def objective(s, y, loss):
    """Sum per-example losses so input gradients are independent of batch size."""
    if loss == "ce":
        return F.cross_entropy(s, y, reduction="sum")
    if loss == "margin":
        other = s.masked_fill(F.one_hot(y, s.shape[1]).bool(), -torch.inf)
        return (other.max(1).values - s.gather(1, y[:, None]).squeeze(1)).sum()
    raise ValueError(loss)


def perturb(model, x, y, eps: float, attack: Attack):
    """Average independent gradients before taking the sign, freeing each graph."""
    if eps < 0 or min(attack.steps, attack.eot, attack.k) < 1:
        raise ValueError("Invalid budget or sampling count")
    if attack.method not in ("FGSM", "PGD"):
        raise ValueError(attack.method)
    model.eval()
    x = x.detach()
    if eps == 0:
        return x
    single = attack.method == "FGSM"
    step = eps if single else attack.alpha
    if step is None:
        step = 2.5 * eps / attack.steps
    z = x.clone()
    if not single and attack.random_start:
        z = z + torch.empty_like(x).uniform_(-eps, eps)
        if attack.clip_start:
            z = z.clamp(0, 1)
    for _ in range(1 if single else attack.steps):
        z = z.detach().requires_grad_(True)
        grad = torch.zeros_like(z)
        for _ in range(attack.eot):
            value = objective(scores(model, z, attack.k), y, attack.loss) / len(y)
            grad.add_(torch.autograd.grad(value, z)[0])
        with torch.no_grad():
            delta = (z + step * (grad / attack.eot).sign() - x).clamp(-eps, eps)
            z = (x + delta).clamp(0, 1)
    return z.detach()
