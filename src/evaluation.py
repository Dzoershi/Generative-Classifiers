"""Batched prediction and resumable attacks. Cache only scores, never images."""
import hashlib
from dataclasses import asdict
import torch
from tqdm import tqdm

from .attacks import Attack, perturb, scores
from .protocol import CACHE, K, SEED
from .training import set_seed


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    for attr in ("sigma", "obs_std", "K"):
        h.update(str(getattr(model, attr, None)).encode())
    return h.hexdigest()


@torch.no_grad()
def predict(model, x, k=K, batch=50):
    model.eval()
    s = torch.cat([scores(model, xb, k) for xb in x.split(batch)])
    if not torch.isfinite(s).all():
        raise FloatingPointError("Non-finite class score")
    return s.cpu()


def sweep(name, model, data, budgets, attack=Attack(), batch=50, target=None, paired=False):
    """Each point uses seed zero and fresh final K=10 predictions on the same images."""
    x, y = data
    model.eval()
    if target is not None:
        target.eval()
    config = dict(version=1, model=fingerprint(model), batch=batch, attack=asdict(attack),
                  target=None if target is None else fingerprint(target), n=len(y),
                  labels=hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest(), seed=SEED, k_eval=K)
    if paired:
        config["paired_seeds"] = 1
    key = hashlib.sha256(repr(config).encode()).hexdigest()[:16]
    result = {}
    for eps in budgets:
        path = CACHE / f"{name}_{key}_{eps}.pt"
        if path.exists():
            record = torch.load(path, map_location="cpu", weights_only=True)
            if record["config"] != config or record["epsilon"] != eps:
                raise ValueError(f"Incompatible record {path}")
        else:
            set_seed(SEED)
            source, transfer = [], []
            for start in tqdm(range(0, len(x), batch), desc=f"{name} {eps}", leave=False):
                xb, yb = x[start:start+batch], y[start:start+batch]
                if paired:
                    set_seed(SEED + start)
                xa = perturb(model, xb, yb, eps, attack)
                if not ((xa >= 0) & (xa <= 1) & ((xa - xb).abs() <= eps + 1e-6)).all():
                    raise ValueError("Invalid perturbation")
                if paired:
                    set_seed(SEED + 100000 + start)
                source.append(predict(model, xa, batch=batch))
                if target is not None:
                    transfer.append(predict(target, xa, batch=batch))
            record = dict(config=config, epsilon=eps, scores=torch.cat(source))
            if transfer:
                record["transfer"] = torch.cat(transfer)
            tmp = path.with_suffix(".tmp")
            torch.save(record, tmp)
            tmp.replace(path)
        result[eps] = record
    return result


def accuracy(s, y):
    return 100 * (s.argmax(1) == y.cpu()).double().mean().item()


def minimum(records, y, clean):
    """Smallest successful tested budget, with a sentinel for right censoring."""
    y = y.cpu()
    fill = max(records) + .1
    values = torch.full((len(y),), fill, dtype=torch.float64)
    for eps in sorted(records):
        wrong = records[eps]["scores"].argmax(1) != y
        values[(values == fill) & wrong] = eps
    for cohort, mask in (("all", torch.ones_like(y, dtype=torch.bool)),
                         ("clean_correct", clean.argmax(1) == y)):
        v = values[mask]
        if len(v):
            yield dict(cohort=cohort, n=len(v), mean=v.mean().item(),
                       median=v.quantile(.5).item(), unsuccessful=100*(v == fill).double().mean().item())
