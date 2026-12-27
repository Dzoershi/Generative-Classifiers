"""Controlled changes in inference budget, observation scale and PGD objective."""
from itertools import combinations
from time import perf_counter

import numpy as np
import torch

from .attacks import Attack, objective, scores
from .evaluation import accuracy, predict, sweep
from .protocol import SEED, table
from .training import set_seed


def sampling(models, test):
    x, y = test
    rows = []
    for name in ("GBY", "GBZ"):
        model = models[name]
        for k in (1, 2, 5, 10, 20, 50, 100):
            preds, times, acc = [], [], []
            predict(model, x[:50], k)
            for seed in range(5):
                set_seed(seed)
                if x.is_cuda:
                    torch.cuda.synchronize()
                start = perf_counter()
                s = predict(model, x, k)
                times.append(perf_counter() - start)
                preds.append(s.argmax(1))
                acc.append(accuracy(s, y))
            disagreement = [(a != b).double().mean().item() for a, b in combinations(preds, 2)]
            rows.append(dict(model=name, k=k, accuracy=np.mean(acc), sd=np.std(acc, ddof=1),
                             disagreement=100*np.mean(disagreement), seconds=np.mean(times),
                             ms_per_image=1000*np.mean(times)/len(x)))
    return table("sampling", rows)


def gradients(model, data, batch=50):
    """Compute both gradients from the same scores with per-image L2 norms."""
    set_seed(SEED)
    model.eval()
    norms = {"ce": [], "margin": []}
    saturated = []
    for x, y in zip(*(v.split(batch) for v in data)):
        x = x.detach().requires_grad_(True)
        s = scores(model, x)
        saturated.append((s.detach().softmax(1).max(1).values == 1).cpu())
        for loss in norms:
            g, = torch.autograd.grad(objective(s, y, loss), x, retain_graph=loss == "ce")
            if not torch.isfinite(g).all():
                raise FloatingPointError(loss)
            norms[loss].append(g.flatten(1).double().norm(dim=1).cpu())
    row = dict(saturation=100*torch.cat(saturated).double().mean().item())
    for loss, chunks in norms.items():
        v = torch.cat(chunks)
        row[f"zero_{loss}"] = 100*(v == 0).double().mean().item()
        row[f"median_{loss}"] = v.quantile(.5).item()
    return row


def scaling(models, histories, test):
    x, y = test
    subset = x[:2000], y[:2000]
    clean, diagnostic, audit = [], [], []
    for sigma, model in models.items():
        set_seed(SEED)
        s = predict(model, x)
        p = s.softmax(1)
        conf, pred = p.max(1)
        top = s.topk(2).values
        last = histories[sigma].iloc[-1]
        weight = 1/(2*sigma**2)
        clean.append(dict(sigma=sigma, weight=weight, sse=last.recon/weight, kl=last.kl,
                          cls=last.cls, accuracy=accuracy(s, y), confidence=100*conf.mean().item(),
                          wrong_confidence=100*conf[pred != y.cpu()].mean().item(),
                          entropy=-(p*s.log_softmax(1)).sum(1).mean().item(),
                          margin=(top[:, 0]-top[:, 1]).mean().item(),
                          saturation=100*(conf == 1).double().mean().item()))
        diagnostic.append(dict(sigma=sigma, **gradients(model, subset)))
        results = {loss: sweep(f"sigma_{sigma:.4f}", model, subset, (.1, .2, .3),
                               Attack(loss=loss)) for loss in ("ce", "margin")}
        for eps in results["ce"]:
            pair = {loss: accuracy(records[eps]["scores"], subset[1])
                    for loss, records in results.items()}
            audit.append(dict(sigma=sigma, epsilon=eps, **pair, gap=pair["ce"]-pair["margin"]))
    return table("scaling", clean), table("gradients", diagnostic), table("objectives", audit)
