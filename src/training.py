"""Training and checkpoint recovery for the MNIST reference models."""
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def _accuracy_fraction(model, data, batch, k):
    model.eval()
    x, y = data
    correct = x.new_zeros((), dtype=torch.long)
    for a, b in zip(x.split(batch), y.split(batch)):
        scores = model.classify(a, k) if k else model(a)
        correct += (scores.argmax(1) == b).sum()
    return correct.item() / len(x)


def fit(model, train, test, folder, results, *, epochs, batch, lr, k, seed):
    """Resume a matching run from its last completed epoch or load final weights."""
    name = type(model).__name__.lower()
    cfg = dict(name=name, epochs=epochs, batch=batch, lr=lr, k=k, seed=seed,
               size=len(train[0]), version='deepbayes-v1')
    if hasattr(model, "obs_std") and Path(folder).name != f"sigma_{model.obs_std:.4f}":
        raise ValueError("Observation scale and checkpoint directory disagree")
    path = Path(folder) / f'{name}.pt'
    csv = Path(results) / f'{name}_history.csv'
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rows = []
    x, y = train
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['config'] != cfg:
            raise ValueError(f'Configuration mismatch in {path}. Use a separate run folder.')
        model.load_state_dict(saved['model'])
        rows = saved['rows']
        print(f'{name.upper()} loaded at epoch {len(rows)}/{epochs}')
        if len(rows) < epochs:
            opt.load_state_dict(saved['optimizer'])
        del saved
    for epoch in range(len(rows)+1, epochs+1):
        # Epoch-specific seeds allow a repeatable restart at any epoch boundary.
        set_seed(seed + epoch)
        model.train()
        begin = time.perf_counter()
        order = torch.randperm(len(x), device=x.device)
        sums = {}
        for ids in order.split(batch):
            a, b = x[ids], y[ids]
            opt.zero_grad(set_to_none=True)
            if k:
                metrics = model.loss(a, b)
            else:
                logits = model(a)
                metrics = dict(loss=F.cross_entropy(logits, b),
                               acc=(logits.argmax(1) == b).float().mean())
            metrics['loss'].backward()
            opt.step()
            for key, v in metrics.items():
                sums[key] = sums.get(key, 0.) + v.detach() * len(ids)
        row = {key: v.item()/len(x) for key, v in sums.items()}
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError(f'Non-finite training metric at epoch {epoch}')
        row.update(epoch=epoch, seconds=time.perf_counter()-begin)
        msg = f"{name.upper()} {epoch:03d}/{epochs} | loss {row['loss']:.4f}"
        if epoch == epochs or (k and epoch % 20 == 0):
            row['test_acc'] = _accuracy_fraction(model, test, batch, k)
            msg += f" | test {row['test_acc']:.2%}"
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(msg, flush=True)
        rows.append(row)
        state = dict(config=cfg, model=model.state_dict(), rows=rows)
        if epoch < epochs:
            state['optimizer'] = opt.state_dict()
        tmp = path.with_suffix('.tmp')
        torch.save(state, tmp)
        tmp.replace(path)
    model.eval()
    history = pd.DataFrame(rows)
    history.to_csv(csv, index=False)
    return history


def train_student(
    student,
    train_data,
    teacher_probs,
    checkpoint_path,
    epochs=15,
    batch_size=256,
    lr=1e-3,
    seed=0
):
    """Distill a teacher's predictive distribution into a CNN."""

    checkpoint_path = Path(checkpoint_path)

    if checkpoint_path.exists():

        state = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        student.load_state_dict(state["model"])
        student.eval()

        print("Student loaded from checkpoint.")

        return pd.DataFrame(state["history"])

    x_train, _ = train_data

    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=lr
    )

    history = []

    for epoch in range(1, epochs + 1):

        set_seed(seed + epoch)
        student.train()

        order = torch.randperm(
            len(x_train),
            device=x_train.device
        )

        total_loss = 0.0
        total_agreement = 0

        for idx in order.split(batch_size):

            x = x_train[idx]
            targets = teacher_probs[idx]

            optimizer.zero_grad(set_to_none=True)

            logits = student(x)

            # Cross-entropy with soft targets
            loss = F.cross_entropy(logits, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(idx)

            total_agreement += (
                logits.argmax(dim=1) == targets.argmax(dim=1)
            ).sum().item()

        epoch_loss = total_loss / len(x_train)
        agreement = total_agreement / len(x_train)

        history.append({
            "epoch": epoch,
            "loss": epoch_loss,
            "agreement": agreement
        })

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Agreement: {agreement:.2%}"
        )

    student.eval()

    tmp = checkpoint_path.with_suffix(".tmp")
    torch.save({"model": student.state_dict(), "history": history}, tmp)
    tmp.replace(checkpoint_path)

    return pd.DataFrame(history)
