# Robustness of Generative Classifiers to Adversarial Attacks

[Poster PDF](DL_Poster_ADIB_BOUMOUSSOU.pdf) · A0 portrait · Younes Boumoussou and Aymane Chaoui Adib · CentraleSupélec, MVA, 2026–2027

The [report](../report/README.md) covers the same project in more detail.

## Build

Run pdfLaTeX twice from this directory (the header uses a TikZ overlay):

```sh
pdflatex main.tex
pdflatex main.tex
```

This writes `main.pdf`. On Overleaf, upload `main.tex` and `figures/` to the project root and select pdfLaTeX. The preamble needs, among others, `libertine`, `newtxmath`, `algpseudocode` and `tcolorbox`.

## Files

- `main.tex`: the whole poster, including its style. Colours and figure heights are set near the top.
- `figures/logo_centralesupelec.png`, `figures/logo_mva.png`: header logos.
- `figures/*.pdf`: the four plots and image grids, copied from [results/figures/](../results/figures/). A missing figure is drawn as a placeholder box.

The figures and the numbers in `main.tex` are static. After a new experiment, copy the updated figures and edit the tables and text by hand.

## Sources

Notebooks are in [notebooks/](../notebooks/) and CSV files in [results/](../results/).

| Poster content | Notebook | Source | Selection |
|---|---|---|---|
| Figure 1, MNIST examples | 01 | `mnist_examples.pdf` | One test image per digit, GBY reconstructions and samples, FGSM on the CNN. |
| Figure 2, clean accuracy, Table 1 | 01, 02 | `clean_test.csv`, `attacks.csv` | Full MNIST test split. Published values are from Table 1 of Li et al. |
| Table 2, detection | 02 | `detection.csv` | Marginal detector, micro rate among wrong PGD predictions at ε = 0.3. Rejection rate on all clean test images. |
| Table 3, prediction samples | 03 | `sampling.csv` | Mean over five inference seeds. |
| Table 4 and Figure 3, gradient averaging | 02 | `reference_audit.csv` | First 2,000 test images, K = 10 for GBY and GBZ, M = 1 and 10. |
| Table 5, attack loss | 04 | `mnist_replay_attacks.csv` | Max-pooled GBZ (replay run), σ = 0.1. |
| Table 6, saturation and zero gradients | 04, 03 | `mnist_replay_gradients.csv`, `gradients.csv` | Max-pooled GBZ, and the reference GBZ at σ = 0.1. |
| Figure 4 and Table 7, adversarial training | 04 | `fashion_training.csv` | Margin PGD-20 on 2,000 Fashion-MNIST images, EOT-10 for stochastic models. |

The max-pooled GBZ has a replay run and an epoch-seeded run that give different results. The poster uses the replay. See [METHODS.md](../METHODS.md) for this and all other deviations and limitations.
