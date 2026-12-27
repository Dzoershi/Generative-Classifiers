"""Dataset, checkpoint and result conventions. Run from the repository root."""
from pathlib import Path
import math
import platform
import json
import torch
import pandas as pd
from torchvision.datasets import MNIST, FashionMNIST

from .models import CNN, GBY, GBZ, ScaledGBZ
from .training import fit, get_device, set_seed

DEVICE = get_device()
SEED = 0
K = 10
EPS = (.1, .2, .3, .4, .5)
SIGMAS = (.1, .2, .5, 1 / math.sqrt(2))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CKPT = ROOT / "checkpoints" / "deepbayes_v1"
CACHE = ROOT / ".cache"
FIG = OUT / "figures"


def setup():
    set_seed(SEED)
    for path in (OUT, CKPT, CACHE, FIG):
        path.mkdir(exist_ok=True, parents=True)
    env = dict(python=platform.python_version(), torch=str(torch.__version__),
               device=torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu",
               cuda=torch.version.cuda, seed=SEED)
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))
    print(env)


def dataset(name="mnist"):
    cls = {"mnist": MNIST, "fashion": FashionMNIST}[name]

    def split(train):
        ds = cls(ROOT / "data", train=train, download=True)
        return ds.data[:, None].to(DEVICE, torch.float32).div_(255), ds.targets.to(DEVICE)

    return split(True), split(False)


def table(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / f"{name}.csv", index=False)
    return frame


def reference(train, test, scaled=False):
    """Recover matching original checkpoints or train with fixed schedules."""
    models, histories = {}, {}
    specs = {"GBZ": GBZ} if scaled else {"CNN": CNN, "GBY": GBY, "GBZ": GBZ}
    for name, cls in specs.items():
        set_seed(SEED)
        model = cls().to(DEVICE)
        cnn = name == "CNN"
        histories[name] = fit(model, train, test, CKPT, OUT, epochs=15 if cnn else 100,
                              batch=256 if cnn else 50, lr=.001 if cnn else .0001,
                              k=0 if cnn else K, seed=SEED)
        models[name] = model
    if not scaled:
        return models, histories
    models[SIGMAS[-1]] = models.pop("GBZ")
    histories[SIGMAS[-1]] = histories.pop("GBZ")
    for sigma in SIGMAS[:-1]:
        set_seed(SEED)
        model = ScaledGBZ(obs_std=sigma).to(DEVICE)
        sub = f"likelihood_scaling/sigma_{sigma:.4f}"
        for base in (CKPT, OUT):
            (base / sub).mkdir(parents=True, exist_ok=True)
        histories[sigma] = fit(model, train, test, CKPT/sub, OUT/sub, epochs=100,
                               batch=50, lr=.0001, k=K, seed=SEED)
        models[sigma] = model
    return ({s: models[s] for s in SIGMAS}, histories)
