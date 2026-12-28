# How robust are generative classifiers?

[Print PDF](Poster_A0.pdf) · A0 portrait · Younes Boumoussou and Aymane Chaoui Adib

Use pdfLaTeX twice inside this directory, or upload the Overleaf archive with main.tex at the project root. The five PDFs in figures/ are poster-specific visualizations of the submitted CSVs. They are static and do not change automatically after new experiments.

| Section | Notebook | Source under results/ | Selection |
|---|---|---|---|
| 01 | 01 and 02 | clean_test.csv, attacks.csv | Full MNIST test split. Clean checkpoint accuracy and fresh attack-sweep predictions may differ for stochastic models. Published PGD figures come from Table 1 of Li et al. |
| 02 | 02 | detection.csv | Micro rates among wrong PGD predictions at 0.3. False positives use all clean test inputs. |
| 03 | 03 | sampling.csv | Mean over five inference seeds. Time ratio uses GBZ at K=100 versus K=10. |
| 04 | 02 | reference_audit.csv | CE, matched 2,000-image subset, K=10 for GBY and GBZ, M=1 and 10. |
| 05 | 04 and 03 | mnist_replay_gradients.csv, mnist_replay_attacks.csv, mnist_variants.csv, gradients.csv | Pooled replay and epoch-seeded models are distinct. The reference scale diagnostic uses sigma=0.1. |
| 06 | 04 | fashion_training.csv | Margin PGD-20 at 0.1 on 2,000 Fashion-MNIST inputs. |

Reference models use 64 latent dimensions. In the diagrams x is the image, y the label and z the latent variable. The encoder approximates the posterior conditioned on the image and candidate label. See [methods](../METHODS.md) for all deviations and limitations.
