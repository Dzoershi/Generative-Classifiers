"""Vector figures with shared scales and model colours."""
import matplotlib.pyplot as plt
import torch

from .attacks import Attack, perturb
from .models import reparameterize
from .protocol import FIG, SEED
from .training import set_seed

COLORS = {"CNN": "#465366", "GBY": "#235EC5", "GBZ": "#CF5428",
          "DBX": "#087F68", "DFX": "#864BA3", "ce": "#235EC5", "margin": "#CF5428"}


COLORS.update({"CE / EOT-1": "#235EC5", "CE / EOT-10": "#235EC5",
               "Margin / EOT-1": "#BD4819", "Margin / EOT-10": "#BD4819",
               "GBZ-AT(i)": "#965A9D", "GBZ-AT(ii)": "#A23214",
               "CNN-AT": "#172D49", "DBX-AT": "#008875"})


def finish(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.show()
    plt.close(fig)


def panels(df, name, x, metrics, group="model", facet=None, percent=False):
    """One panel per metric or experimental condition."""
    slices = list(df.groupby(facet, sort=False)) if facet else [("", df)]
    fig, axes = plt.subplots(len(metrics), len(slices), squeeze=False, layout="constrained",
                             figsize=(4.6*len(slices)+1, 3.2*len(metrics)))
    for i, (metric, ylabel) in enumerate(metrics.items()):
        for j, (key, part) in enumerate(slices):
            ax = axes[i, j]
            for label, series in part.groupby(group, sort=False):
                series = series.sort_values(x)
                style = "s--" if str(label).endswith("EOT-10") or "-AT" in str(label) else "o-"
                ax.plot(series[x], series[metric], style, ms=4, label=str(label),
                        color=COLORS.get(label))
            if x == "k":
                ax.set_xscale("log")
            ticks = sorted(part[x].unique())
            if len(ticks) <= 8:
                ax.set_xticks(ticks, [f"{v:.3g}" for v in ticks])
            ax.set_xlabel({"k": "Monte Carlo samples K", "epsilon": "Budget ε",
                           "sigma": "Observation scale σ"}.get(x, x.title()))
            ax.set_ylabel(ylabel)
            if facet:
                ax.set_title(f"ε = {key}" if facet == "epsilon" else str(key))
            if percent:
                ax.set_ylim(-2, 102)
            ax.grid(alpha=.2)
            if len(part[group].unique()) > 1:
                ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    finish(fig, name)


def examples(models, data):
    x, y = data
    ids = torch.stack([(y == c).nonzero()[0, 0] for c in range(10)])
    x, y = x[ids], y[ids]
    set_seed(SEED)
    g = models["GBY"]
    with torch.no_grad():
        rows = {"Input": x, "GBY mean": g.decoder(g.encoder(x, y)[0]),
                "GBY draw": g.decoder(reparameterize(*g.prior(y)))}
    for eps in (.1, .3, .5):
        rows[f"FGSM {eps}"] = perturb(models["CNN"], x, y, eps, Attack("FGSM"))
    fig, axes = plt.subplots(len(rows), 10, figsize=(11, 6.6), layout="constrained")
    for i, (label, images) in enumerate(rows.items()):
        for j, img in enumerate(images.cpu()):
            axes[i, j].imshow(img.squeeze(), cmap="gray", vmin=0, vmax=1)
            axes[i, j].set(xticks=[], yticks=[])
            if i == 0:
                axes[i, j].set_title(str(j))
        axes[i, 0].set_ylabel(label, rotation=0, ha="right")
    finish(fig, "mnist_examples")


def minimum_plot(frame):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True, layout="constrained")
    for ax, (attack, part) in zip(axes, frame[frame.cohort == "all"].groupby("attack")):
        ax.bar(part.model, part["mean"], color=[COLORS[m] for m in part.model], label="Mean")
        ax.scatter(part.model, part["median"], c="white", edgecolor="black", label="Median")
        ax.set(title=attack, ylim=(0, .65))
        ax.legend(frameon=False)
    axes[0].set_ylabel("First successful budget (0.6 if censored)")
    finish(fig, "minimum")


def gradient_plot(frame):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for loss in ("ce", "margin"):
        axes[0].plot(frame.sigma, frame["median_"+loss], "o-", label=loss, color=COLORS[loss])
        axes[1].plot(frame.sigma, frame["zero_"+loss], "o--", label=f"Zero gradient ({loss})",
                     color=COLORS[loss])
    axes[0].set(yscale="log", ylabel="Median input gradient norm")
    axes[1].plot(frame.sigma, frame.saturation, "s-", color="#087F68", label="Saturation")
    axes[1].set_ylabel("Fraction of inputs (%)")
    for ax in axes:
        ax.set_xlabel("Observation scale σ")
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    finish(fig, "gradients")
