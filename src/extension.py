"""Alternative architectures, stochastic attack evaluation and robust fine-tuning."""
import copy
import math
import torch
import torch.nn.functional as F

from .attacks import Attack, perturb
from .detection import calibrate, reject
from .evaluation import accuracy, fingerprint, minimum, predict, sweep
from .protocol import DEVICE, EPS, OUT, ROOT, SEED, table
from .sensitivity import gradients
from .training import set_seed
from .variants import build_model

KINDS = ("gbz", "dbx", "dfx", "cnn")
FASHION = (.02, .05, .1, .2, .3)
AUDIT = (.05, .1, .2, .3)
MODES = {"GBZ-AT(i)": ("gbz", "gen_i"), "GBZ-AT(ii)": ("gbz", "gen_ii"),
         "CNN-AT": ("cnn", "madry"), "DBX-AT": ("dbx", "madry")}


def fit_variant(dataset, kind, train, mode="clean", base=None):
    """Fixed clean or warm-start schedule. Resume at epoch boundaries."""
    set_seed(SEED)
    weight = 1000 if dataset == "fashion" and kind == "gbz" else 1
    epochs = 20 if mode == "clean" else 10
    cfg = dict(dataset=dataset, kind=kind, mode=mode, seed=SEED, sigma=.1, y_weight=weight,
               batch=128, lr=.001, epochs=epochs, version=1,
               parent=None if base is None else fingerprint(base))
    model = (build_model(kind, 1, 28, 10, dz=64, sigma=.1, y_weight=weight)
             if base is None else copy.deepcopy(base)).to(DEVICE)
    path = ROOT / "checkpoints" / "variants" / f"{dataset}_{kind}_{mode}.pt"
    path.parent.mkdir(exist_ok=True, parents=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    rows = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError(f"Stale checkpoint {path}")
        model.load_state_dict(state["model"])
        rows = state["rows"]
        if len(rows) < epochs:
            opt.load_state_dict(state["optimizer"])
    x, y = train
    batch = cfg["batch"]
    batches = math.ceil(len(y)/batch)
    inner = Attack(loss="margin", steps=5, alpha=None, k=2, clip_start=True)
    for epoch in range(len(rows), epochs):
        set_seed(SEED + epoch + 1)
        total = 0.
        for i, ids in enumerate(torch.randperm(len(x), device=x.device).split(batch)):
            xb, yb = x[ids], y[ids]
            opt.zero_grad(set_to_none=True)
            if mode == "clean":
                model.train()
                if kind == "gbz":
                    model.kl_beta = min(1., (epoch*batches + i)/(5*batches))
                loss = model.loss(xb, yb, 1)
            else:
                xa = perturb(model, xb, yb, .1, inner)
                model.train()
                if mode == "gen_ii":
                    loss = model.loss(xb, yb, 1) + F.cross_entropy(model.scores(xa, 1), yb)
                elif mode in ("gen_i", "madry"):
                    loss = model.loss(xa, yb, 1)
                else:
                    raise ValueError(mode)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{path.stem} epoch {epoch+1}")
            loss.backward()
            opt.step()
            total += loss.item()*len(ids)
        rows.append(dict(epoch=epoch+1, loss=total/len(y)))
        state = dict(model=model.state_dict(), rows=rows, config=cfg)
        if epoch+1 < epochs:
            state["optimizer"] = opt.state_dict()
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)
        print(f"{path.stem} {epoch+1}/{epochs}  {total/len(y):.4f}")
    table(path.stem, rows)
    return model.eval()


def clean_models(name, train, test):
    models, rows = {}, []
    for kind in KINDS:
        model = fit_variant(name, kind, train)
        models[kind] = model
        set_seed(SEED)
        rows.append(dict(model=kind.upper(), accuracy=accuracy(predict(model, test[0]), test[1]),
                         parameters=sum(p.numel() for p in model.parameters())))
    return models, table(f"{name}_variants", rows)


def compare(models, test, dataset):
    data = tuple(v[:2000] for v in test)
    attacks = {"FGSM": Attack("FGSM"), "PGD": Attack(random_start=False),
               "PGD-margin": Attack(random_start=False, loss="margin")}
    if dataset == "fashion":
        attacks = {"PGD-margin": Attack(loss="margin", alpha=None, clip_start=True)}
    rows, dist = [], []
    for kind, model in models.items():
        set_seed(SEED)
        clean = predict(model, data[0])
        for method, spec in attacks.items():
            runs = sweep(f"{dataset}_{kind}", model, data, EPS if dataset == "mnist" else FASHION,
                         spec, batch=20)
            for e, record in runs.items():
                rows.append(dict(model=kind.upper(), attack=method, epsilon=e,
                                 accuracy=accuracy(record["scores"], data[1])))
            if dataset == "mnist":
                for r in minimum(runs, data[1], clean):
                    dist.append(dict(model=kind.upper(), attack=method, **r))
    if dist:
        table("variant_minimum", dist)
    return table(f"{dataset}_comparison", rows)


def adaptive(model, kind, data, budgets, k=10, eot=1, loss="margin"):
    spec = Attack(loss=loss, steps=20, alpha=None, k=k, eot=eot, clip_start=True)
    return sweep("fashion_" + kind, model, data, budgets, spec, batch=20)


def audit(models, test):
    data = tuple(v[:2000] for v in test)
    diagnostic, runs = [], []
    for kind, model in models.items():
        row = gradients(model, tuple(v[:100] for v in data))
        for loss in ("ce", "margin"):
            rec = adaptive(model, kind, data, [.1], loss=loss)[.1]
            row[f"pgd_{loss}"] = accuracy(rec["scores"], data[1])
        diagnostic.append(dict(model=kind.upper(), **row))
        settings = [(2, 1), (2, 10), (10, 1), (10, 10)] if kind == "gbz" else [(10, 1)]
        for k, eot in settings:
            budgets = list(AUDIT) if kind in ("gbz", "cnn") else []
            if k == 10 and (kind != "gbz" or eot == 10):
                budgets.extend([.3, .5, .8, 1.])
            for eps, rec in adaptive(model, kind, data, sorted(set(budgets)), k, eot).items():
                runs.append(dict(model=kind.upper(), k=k, eot=eot, epsilon=eps,
                                 accuracy=accuracy(rec["scores"], data[1])))
    return table("fashion_gradients", diagnostic), table("fashion_audit", runs)


def robust_training(models, train, test):
    """Compare clean and fine-tuned checkpoints under identical per-family attacks."""
    data = tuple(v[:2000] for v in test)
    selected = {k.upper(): m for k, m in models.items() if k != "dfx"}
    for label, (kind, mode) in MODES.items():
        selected[label] = fit_variant("fashion", kind, train, mode, models[kind])
    rows = []
    for label, model in selected.items():
        gen = model.is_generative
        eot = 1 if model.name == "cnn" else 10
        set_seed(SEED)
        clean = predict(model, test[0])
        t = calibrate(predict(model, train[0][:5000]), train[1][:5000])
        method = "Marginal" if gen else "KL"
        fpr = reject(clean[:1000], t, gen)[method].float().mean().item()
        density = (-clean[:1000].logsumexp(1).mean().item()/(784*math.log(2))
                   if gen else float("nan"))
        runs = adaptive(model, model.name, data, (.1, .2, .3), eot=eot)
        for eps, rec in runs.items():
            s = rec["scores"]
            wrong = s.argmax(1) != data[1].cpu()
            detected = reject(s, t, gen)[method][wrong]
            rows.append(dict(model=label, epsilon=eps, eot=eot, clean=accuracy(clean, test[1]),
                             accuracy=accuracy(s, data[1]), detector=method, n_wrong=len(detected),
                             detection=100*detected.float().mean().item(), fpr=100*fpr,
                             continuous_nll_bits_per_pixel=density))
    return table("fashion_training", rows)
