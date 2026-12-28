# Robustness of generative classifiers to adversarial attacks

[Report PDF](main.pdf) · A4, 5 pages · Younes Boumoussou and Aymane Chaoui Adib · CentraleSupélec, MVA, 2026–2027

## Build

Run pdfLaTeX twice from this directory to resolve the references:

```sh
pdflatex main.tex
pdflatex main.tex
```

This writes `main.pdf`. On Overleaf, upload `main.tex` and `figures/` to the project root and select pdfLaTeX. The preamble needs, among others, `libertine`, `newtxmath`, `titlesec` and `microtype`.

## Files

- `main.tex`: the whole report, including its style and the two references.
- `figures/*.pdf`: the image grid and the two plots, copied from [results/figures/](../results/figures/).

The figures and the numbers in `main.tex` are static. After a new experiment, copy the updated figures and edit the tables and text by hand. Keep the report within 5 pages.

## Sources

Notebooks are in [notebooks/](../notebooks/) and CSV files in [results/](../results/).

| Report content | Notebook | Source | Selection |
|---|---|---|---|
| Figure 1, MNIST examples | 01 | `mnist_examples.pdf` | One test image per digit, GBY reconstructions and samples, FGSM on the CNN. |
| Table 1, training setups | none | [METHODS.md](../METHODS.md) | Reference MNIST against the pooled extension. |
| Table 2, comparison with Li et al. | 01, 02 | `clean_test.csv`, `attacks.csv`, `minimum.csv` | Full MNIST test split, PGD, minimum perturbation over all images. Published values are from Table 1 of Li et al. |
| Figure 2, clean and attacked accuracy | 02 | `white_box.pdf` | FGSM and PGD-40, K = 10 for GBY and GBZ. |
| Transfer check, Section 4.1 | 02 | `transfer.csv`, `fidelity.csv` | Attacks crafted on distilled students. |
| Figure 3 and Section 4.2, detection | 02 | `detectors_PGD.pdf`, `detection.csv` | Micro rates among wrong PGD predictions. Rejection rates on all clean test images. |
| KL indexing, Section 4.2 | none | [`kl_indexing_comparison.csv`](../archive/results/deepbayes_v1/detection/kl_indexing_comparison.csv) | Archived scores from an earlier run, macro rates. |
| Table 3, prediction samples | 03 | `sampling.csv` | Mean over five inference seeds. |
| Table 4, gradient averaging | 02 | `reference_audit.csv` | First 2,000 test images, K = 10, M = 1 and 10, cross-entropy. |
| Table 5, likelihood scale | 03 | `scaling.csv`, `objectives.csv`, `gradients.csv` | Clean accuracy and saturation on the full test split, attacks on 2,000 images. |
| Table 6, two pooled GBZ runs | 04 | `mnist_replay_attacks.csv`, `mnist_replay_gradients.csv`, `mnist_comparison.csv`, `mnist_variants.csv` | Replay and epoch-seeded runs, PGD from a clean start on 2,000 images. |
| Table 7, adversarial training | 04 | `fashion_training.csv` | Margin PGD-20 on 2,000 Fashion-MNIST images, EOT-10 for stochastic models. |
| Attack controls, Section 6 | 04 | `fashion_gradients.csv`, `fashion_audit.csv` | Clean-trained pooled models. |

The max-pooled GBZ has a replay run and an epoch-seeded run that give different results. The report shows both, whereas the poster uses only the replay. See [METHODS.md](../METHODS.md) for this and all other deviations and limitations.
