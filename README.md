# Generative classifiers under adversarial perturbations

Younes Boumoussou and Aymane Chaoui Adib · CentraleSupélec · 2026–2027

A partial PyTorch reproduction of Yingzhen Li, John Bradshaw and Yash Sharma, *Are Generative Classifiers More Robust to Adversarial Attacks?* (ICML 2019), followed by controlled studies of sampling, likelihood scaling and adversarial training.

## Findings

At an MNIST perturbation budget of 0.3, averaging ten input gradients per PGD step reduced GBZ accuracy from 34.70% to 11.55% on the same 2,000 images. The comparison holds the prediction budget at ten importance samples per class. These are final-iterate attack results, not robustness guarantees.

[Experimental methods](METHODS.md) · [Original paper](https://proceedings.mlr.press/v97/li19a.html) · [DeepBayes](https://github.com/deepgenerativeclassifier/DeepBayes)

The PyTorch reference implementation adapts DeepBayes F and G. The [upstream MIT notice](third_party/DeepBayes-LICENSE.txt) applies to the upstream material.

## Report and poster

| Document | PDF | Build steps and data sources |
|---|---|---|
| Report, A4, 5 pages | [main.pdf](report/main.pdf) | [report/README.md](report/README.md) |
| Poster, A0 portrait | [DL_Poster_ADIB_BOUMOUSSOU.pdf](poster/DL_Poster_ADIB_BOUMOUSSOU.pdf) | [poster/README.md](poster/README.md) |

Both hold static copies of the figures and numbers, so update them by hand after a new experiment.

## Start here

The executed notebooks and CSVs can be inspected without training. Start from the repository root in Python 3.12. Weights, data and caches are excluded. Running notebooks replaces local result files, so retain a copy of the submitted results for comparison.

For a new Windows environment, use PowerShell in this directory. The explicit interpreter paths avoid activation scripts. Skip environment creation if reusing your existing kernel.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

With the previous environment, run the last command using that environment's Python path. The tests use synthetic CPU inputs and the included result tables. They require no downloads or training. In VS Code select the same interpreter as the notebook kernel. Confirm that the setup cell reports the intended GPU.

### Reuse existing work

Before the first run, optionally copy the original **checkpoints/deepbayes_v1/** directory into the same relative location here. Preserve cnn.pt, gby.pt, gbz.pt and the likelihood_scaling/sigma_*/scaledgbz.pt subdirectories. Keep scales in their original folders because the legacy files omit sigma. Copy data/ to reuse torchvision downloads. Missing models train automatically. The original student weights have no teacher identifier, so students are fitted again and keyed to the teacher targets. The pooled models use a separate checkpoint format and train from scratch once. Do not copy old attack caches.

## Execution

Run each notebook from top to bottom. Start a fresh kernel between notebooks to free GPU memory. Each notebook restores its own dependencies. No cell depends on variables from another notebook.

| Order | Notebook | Main exports under results/ |
|---|---|---|
| 1 | [MNIST](notebooks/01_mnist.ipynb) | clean_test.csv, histories, training and sample figures |
| 2 | [Robustness](notebooks/02_robustness.ipynb) | attacks.csv, minimum.csv, detection.csv, fidelity.csv, transfer.csv, reference_audit.csv |
| 3 | [Sensitivity](notebooks/03_sensitivity.ipynb) | sampling.csv, scaling.csv, gradients.csv, objectives.csv |
| 4 | [Adversarial training](notebooks/04_adversarial_training.ipynb) | mnist_comparison.csv, fashion_comparison.csv, fashion_gradients.csv, fashion_audit.csv, fashion_training.csv |

The last section of notebook 2 exports a matched PGD-40 audit. A partial CSV indicates unfinished work. Notebook 4 automatically imports a unique replay checkpoint from checkpoints/replay/gbz_*/gbz_mnist_s0.1.pt into checkpoints/replay/gbz_mnist_s0.1.pt. It uses that fixed file on future runs and trains the replay if neither exists. If several candidate runs exist, explicitly copy the intended weights to the fixed location. Replay outputs are mnist_replay_gradients.csv and mnist_replay_attacks.csv.

Notebook 4 is independent and computationally intensive. The EOT sweep averages up to ten gradients at every step. Training saves completed epochs for the main and pooled models. Students save after the last epoch. Attacks cache completed budgets under .cache/ by model weights, protocol, ordered labels and run name. Rerun an interrupted cell to recover completed budgets. Clear .cache/ after changing attack code, preprocessing or image order. Use a fresh checkpoint directory after changing training code.

Figures are vector PDFs under results/figures/. Tables use percentages for accuracy and rates, percentage points for gaps and fractions for training-history accuracies. Historical CSVs and selected historical logs remain isolated under archive/. Neither the notebooks nor the training code read them.

See [Methods and audit](METHODS.md) for precise differences between experiments.
