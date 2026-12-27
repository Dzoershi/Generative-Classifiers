"""Reference experiments on all MNIST test images."""
import hashlib
from .attacks import Attack
from .detection import calibrate, rates
from .evaluation import sweep, predict, minimum, accuracy
from .models import CNN
from .protocol import CKPT, DEVICE, EPS, OUT, SEED, table
from .training import set_seed, train_student


def benchmark(models, train, test):
    rows, detection, distances, fidelity, transfer = [], [], [], [], []
    x, y = test
    for name, model in models.items():
        gen = name != "CNN"
        set_seed(SEED)
        clean = predict(model, x, batch=100)
        set_seed(SEED)
        teacher = predict(model, train[0], batch=100)
        thresholds = calibrate(teacher, train[1])
        for r in rates(clean, thresholds, gen):
            detection.append(dict(model=name, attack="Clean", epsilon=0., **r))
        for method in ("FGSM", "PGD"):
            results = sweep(name, model, test, EPS, Attack(method), batch=100)
            rows.append(dict(model=name, attack=method, epsilon=0., accuracy=accuracy(clean, y)))
            for eps, record in results.items():
                s = record["scores"]
                rows.append(dict(model=name, attack=method, epsilon=eps, accuracy=accuracy(s, y)))
                wrong = s.argmax(1) != y.cpu()
                for r in rates(s, thresholds, gen, wrong):
                    detection.append(dict(model=name, attack=method, epsilon=eps, **r))
            for r in minimum(results, y, clean):
                distances.append(dict(model=name, attack=method, **r))
            if method == "PGD":
                white = results
        if not gen:
            continue
        set_seed(SEED)
        student = CNN().to(DEVICE)
        key = hashlib.sha256(teacher.numpy().tobytes()).hexdigest()[:16]
        history = train_student(student, train, teacher.softmax(1).to(DEVICE),
                                CKPT / f"student_{name}_{key}.pt")
        history.to_csv(OUT / f"student_{name}.csv", index=False)
        pred = predict(student, x)
        fidelity.append(dict(model=name, teacher=accuracy(clean, y), student=accuracy(pred, y),
                             agreement=accuracy(pred, clean.argmax(1))))
        grey = sweep(f"student_{name}", student, test, EPS, batch=100, target=model)
        for eps, r in grey.items():
            direct = accuracy(white[eps]["scores"], y)
            indirect = accuracy(r["transfer"], y)
            transfer.append(dict(model=name, epsilon=eps, student=accuracy(r["scores"], y),
                                 white=direct, grey=indirect, gap=indirect-direct))
    return {name: table(name, data) for name, data in
            zip(("attacks", "detection", "minimum", "fidelity", "transfer"),
                (rows, detection, distances, fidelity, transfer))}


def reference_audit(models, test):
    """Paired PGD-40 on the same ordered 2,000 MNIST test images."""
    data = tuple(v[:2000] for v in test)
    rows = []
    for name in ("CNN", "GBY", "GBZ"):
        for draws in ((1,) if name == "CNN" else (1, 10)):
            for loss in ("ce", "margin"):
                spec = Attack(loss=loss, eot=draws, steps=40, alpha=.01, k=10)
                label = f"{loss.upper() if loss == 'ce' else 'Margin'} / EOT-{draws}"
                print(name, label, flush=True)
                runs = sweep(f"reference_audit_{name}", models[name], data,
                             (.1, .2, .3), spec, batch=50, paired=True)
                for eps, record in runs.items():
                    rows.append(dict(model=name, epsilon=eps, loss=loss, eot=draws,
                                     setting=label, n=len(data[1]), k=10 if name != "CNN" else 1,
                                     accuracy=accuracy(record["scores"], data[1])))
                table("reference_audit_partial", rows)
    result = table("reference_audit", rows)
    (OUT / "reference_audit_partial.csv").unlink(missing_ok=True)
    return result
