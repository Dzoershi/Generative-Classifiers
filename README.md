# Are Generative Classifiers More Robust to Adversarial Attacks?

Deep Learning Project — CentraleSupélec, 2026–2027

## Authors

- Younes Boumoussou
- Aymane Chaoui Adib

## Overview

This project reproduces and extends selected experiments from
Li et al. (2019), investigating the adversarial robustness of
deep generative classifiers.

We compare discriminative and generative classification models
with particular attention to adversarial robustness, detection
capabilities and the influence of stochastic inference.

## Repository Structure

- `experiments.ipynb` — Experimental workflow and analysis.
- `src/models.py` — Model architectures.
- `src/attacks.py` — Adversarial attacks.
- `src/utils.py` — Training, evaluation and visualization utilities.
- `results/` — Experimental results and figures.

## Installation

Python 3.12 is recommended.

Create and activate a virtual environment, then install
a CUDA-compatible PyTorch build followed by:

    pip install -r requirements.txt

## Reference

Li, Y., Bradshaw, J., & Sharma, Y. (2019).
Are Generative Classifiers More Robust to Adversarial Attacks?
ICML 2019.

https://proceedings.mlr.press/v97/li19a.html