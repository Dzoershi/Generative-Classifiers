"""Section 3 detectors calibrated on training labels and applied by predicted class."""
import torch


def divergence(s, ref):
    return (ref * (ref.log() - s.log_softmax(1))).sum(1)


def calibrate(s, labels, fpr=.05):
    """Empirical tail quantiles with strict rejection in the presence of ties."""
    p = s.softmax(1)
    reference, logit, kl = [], [], []
    for c in range(s.shape[1]):
        mask = labels.cpu() == c
        if not mask.any():
            raise ValueError(f"No calibration examples for class {c}")
        ref = p[mask].mean(0).clamp_min(1e-12)
        ref = ref / ref.sum()
        reference.append(ref)
        logit.append(s[mask, c].quantile(fpr))
        kl.append(divergence(s[mask], ref).quantile(1-fpr))
    return dict(reference=torch.stack(reference), logit=torch.stack(logit),
                kl=torch.stack(kl), marginal=s.logsumexp(1).quantile(fpr))


def reject(s, thresholds, generative=True):
    c = s.argmax(1)
    d = divergence(s, thresholds["reference"][c])
    flags = {"KL": d > thresholds["kl"][c]}
    if generative:
        flags["Marginal"] = s.logsumexp(1) < thresholds["marginal"]
        flags["Logit"] = s.max(1).values < thresholds["logit"][c]
    return flags


def rates(s, t, generative, mask=None):
    """Subset once before indexing. Macro rates omit unrepresented predicted classes."""
    subset = s if mask is None else s[mask]
    pred = subset.argmax(1)
    for detector, flag in reject(subset, t, generative).items():
        micro = flag.double().mean().item()
        parts = [flag[pred == c].double().mean() for c in pred.unique()]
        macro = torch.stack(parts).mean().item() if parts else float("nan")
        yield dict(detector=detector, n=len(subset), micro=100*micro, macro=100*macro,
                   rate=100*(micro if detector == "Marginal" else macro))
