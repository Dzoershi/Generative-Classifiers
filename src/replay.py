"""Reproduce the pooled MNIST training path separately from the epoch-seeded run."""
import torch

from .attacks import Attack
from .evaluation import accuracy, predict, sweep
from .protocol import DEVICE, EPS, ROOT, SEED, dataset, table
from .sensitivity import gradients
from .training import set_seed
from .variants import build_model


def _model(kind="gbz"):
    return build_model(kind, 1, 28, 10, dz=64, sigma=.1, y_weight=1.)


def _train(train, test):
    """Preserve the original notebook's pre-training draws and continuous RNG stream."""
    set_seed(SEED)
    x, y = train
    xt, yt = test
    probe = _model().to(DEVICE)
    with torch.no_grad():
        probe.scores(xt[:8], 3)
        probe.elbo(xt[:8], yt[:8], 2)
    del probe
    for kind in ("gbz", "dbx", "dfx", "cnn"):
        _model(kind)
    model = _model().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    batches = (len(y) + 127) // 128
    history = []
    for epoch in range(20):
        model.train()
        total = 0.
        for i, ids in enumerate(torch.randperm(len(y), device=x.device).split(128)):
            model.kl_beta = min(1., (epoch*batches + i)/(5*batches))
            loss = model.loss(x[ids], y[ids], 1)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite replay loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(ids)
        # The original loop consumes these posterior draws after each epoch.
        s = predict(model, xt[:2000], k=10, batch=100)
        history.append(dict(epoch=epoch+1, loss=total/len(y),
                            test_first_2000_pct=accuracy(s, yt[:2000])))
        print(f"Replay {epoch+1}/20  loss {total/len(y):.3f}")
    table("mnist_replay_history", history)
    model.kl_beta = 1.
    return model.eval()


def load_replay(train, test):
    directory = ROOT / "checkpoints" / "replay"
    directory.mkdir(parents=True, exist_ok=True)
    name = "gbz_mnist_s0.1.pt"
    fixed = directory / name
    previous = sorted(directory.glob("gbz_*/" + name))
    if fixed.exists() or previous:
        if not fixed.exists() and len(previous) > 1:
            raise ValueError(f"Multiple replay checkpoints. Copy the intended weights to {fixed}.")
        path = fixed if fixed.exists() else previous[0]
        model = _model()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model = model.to(DEVICE).eval()
        print("Loaded", path.relative_to(ROOT))
    else:
        print("No replay checkpoint found. Training pooled MNIST GBZ for 20 epochs.")
        model = _train(train, test)
    if not fixed.exists():
        tmp = fixed.with_suffix(".tmp")
        torch.save(model.state_dict(), tmp)
        tmp.replace(fixed)
    return model


def replay_diagnostics():
    train, test = dataset("mnist")
    model = load_replay(train, test)
    set_seed(SEED)
    clean = accuracy(predict(model, test[0], k=10, batch=100), test[1])
    data = tuple(v[:2000] for v in test)
    diagnostic = table("mnist_replay_gradients", [
        dict(clean_accuracy_pct=clean, **gradients(model, data, batch=20))
    ])
    return model, data, diagnostic


def replay_attacks(model, data):
    specs = {"FGSM": Attack("FGSM"), "PGD": Attack(random_start=False),
             "PGD-margin": Attack(random_start=False, loss="margin")}
    rows = []
    for label, spec in specs.items():
        records = sweep("mnist_gbz_recovered", model, data, EPS, spec, batch=20)
        for eps, record in records.items():
            rows.append(dict(attack=label, epsilon=eps, accuracy=accuracy(record["scores"], data[1])))
    return table("mnist_replay_attacks", rows)
