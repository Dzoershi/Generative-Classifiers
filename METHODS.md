# Methods and audit

## Scope and evidence

The reference is the supplied ICML 2019 paper, sections 2–4, and the accompanying DeepBayes release. The reproduction covers selected MNIST comparisons. The paper also evaluates architectures, attacks and datasets beyond this implementation. The custom CNN, PyTorch kernels, random draws and student schedule limit direct numerical comparison. No checkpoint is selected by test accuracy.

| Setting | Reference MNIST | Pooled extension |
|---|---|---|
| Encoder | Strided 5×5 convolutions, SAME alignment | Convolution and max pooling |
| Decoder | 4 → 7 → 14 → 28, sigmoid | 4 → 8 → 16 → 32, centre crop, linear output |
| GBZ label head | Two hidden layers | One hidden layer |
| Adam | 100 epochs, 50 images, 0.0001 | 20 epochs, 128 images, 0.001 |
| Reconstruction | Unit summed squared error | Gaussian σ = 0.1, coefficient 50 |
| KL weight | 1 | Linear warm-up over five epochs |
| Label weight | 1 | MNIST 1, Fashion-MNIST 1,000 in GBZ training only |
| MNIST PGD-40 | Random start | Clean start for historical comparison |
| Attacked population | All 10,000 test images | First 2,000 in dataset order |

The shared latent dimension is 64. The reference schedule follows DeepBayes/vae_mnist.py. GBY uses a class-dependent Gaussian prior, GBZ a standard Gaussian prior and a learned label distribution. Training uses one posterior sample. Prediction uses log-mean-exp importance weights with ten independent samples per class unless varied explicitly. Reference scores omit the common Gaussian constant. Their absolute magnitude cannot be compared across scales. The pooled models include this constant. DBX and DFX are project approximations with a 0.001 Gaussian bottleneck penalty. The reference CNN and students use Adam for 15 epochs at 0.001 with batches of 256.

## Attacks and detection

Inputs are float32 in [0,1]. FGSM and PGD maximise true-label cross-entropy or the largest incorrect score minus the true score. MNIST budgets are 0.1 through 0.5 in steps of 0.1. The reference follows test_attacks/attack_config.py and the bundled CleverHans MadryEtAl implementation. A uniform perturbation precedes the first gradient. Pixel clipping and projection follow each update of 0.01. Fashion-MNIST clips random starts immediately and uses step size 2.5ε divided by the step count. The main metric is accuracy on the final iterate using fresh samples. A single restart and stochasticity limit claims about worst-case robustness.

Minimum budgets follow footnote 4 with the sentinel 0.6. Report the cohort explicitly. The all-image version preserves the earlier positive-budget sweep. The clean-correct version excludes initial errors. Neither is a continuous minimum distance. Student attacks use teacher soft targets for distillation and true labels during attack generation. A transfer gap alone cannot exclude masked gradients.

Calibration uses direct empirical quantiles at a 5% target, replacing a bounded binary search. Class references average posterior probabilities grouped by true training label. Testing uses the predicted class. KL direction is reference to prediction. Detection conditions on wrong adversarial predictions, including errors already present on clean data. Micro rates weight images evenly. Macro rates weight represented predicted classes evenly. Every main detection plot and the rate column use micro averaging. The macro column is retained separately. Use micro for clean false positives. Ties can shift attained rates.

The released test_attacks/detect_attacks_logp.py applies indices from a filtered success subset to the full KL score matrix. The earlier notebook repeated this in cell 58. The merged implementation subsets scores once, then computes predictions and detector decisions together. Historical detection_results.csv contains the mismatched KL rates. Exclude those KL values from performance claims. The archived kl_indexing_comparison.csv isolates the indexing effect on stored scores. This source-level observation cannot establish which code produced the published tables.

## Extensions

1. Sampling varies K over 1, 2, 5, 10, 20, 50 and 100. Five inference seeds share one checkpoint. Standard deviations measure inference variation only. Timings use batches of 50 after warm-up.
2. Scaling changes the GBZ squared-error weight in training and prediction. The reference σ = 1/√2 is an equivalent parameterisation of unit SSE. Gradient diagnostics use common scores and double-precision norms of float32 gradients. Full-test saturation and first-2,000 saturation have different denominators. Each objective starts from the same seed. A positive CE minus margin gap favours the margin attack. Neither saturation nor the gap establishes a causal mechanism.
3. Fashion-MNIST uses a weighted training objective. Gradient diagnostics use the first 100 images. PGD-20 compares K = 2 or 10 and one or ten independent gradients for GBZ, with K = 10 for prediction. The deterministic CNN ignores K. The other stochastic controls use one gradient draw. EOT is a sensitivity check.
4. Fine-tune for ten epochs with five margin steps at ε = 0.1 and K = 2 inside the attack. Variant (i) uses the weighted objective on adversarial inputs. Variant (ii) adds unit-weight adversarial posterior CE to the clean weighted objective, both at K = 1. CNN and DBX use their own training losses on attacked inputs. These controls receive fewer training epochs when left clean. Final PGD-20 evaluation averages ten gradients for GBZ and DBX, including clean controls. The CNN is deterministic. The separate exploratory audit still uses one draw for DBX.
5. The final table calibrates on 5,000 training images, estimates clean FPR on 1,000 test images and uses a common score draw for misclassification and detection. Marginal detection applies to GBZ and KL to controls. Continuous Gaussian NLL in bits per pixel may be negative and is scale dependent. It is not a discrete coding length.

## Paired reference evaluation and replay

Notebook 02 uses the same first 2,000 test images and batch size 50 for every reference audit row. Each batch resets the attack seed to its starting index and uses a separate seed offset of 100,000 for the final prediction. This pairs starts and final draws across settings. Sampling uses K = 10 for stochastic models. Predictions use a fresh forward pass. EOT averages gradients before taking the sign. Do not mix the 2,000-image estimates with the full-test reproduction.

Notebook 04 preserves the epoch-seeded run and a distinct replay of the original warm-up and random stream. The replay consumes the preliminary model draws and the first-2,000 test evaluations performed during training. These scores never select checkpoints. The two runs cannot isolate any one cause of differences. Report both.

## Interpretation and limitations

Table 1 of Li et al. reports 8.89% for GBY and 30.78% for GBZ under white-box MNIST PGD at the 0.3 budget. Our full-test values are 10.74% and 40.07%. The ranking agrees. The differences of 1.85 and 9.29 percentage points remain unexplained. Our GBZ clean accuracy of 96.95% also falls below the paper’s reported 98% threshold. Use the paired audit for comparisons across gradient counts.

We use one training trajectory per configuration and a single start per attack. The five inference seeds do not estimate training variability. The CNN is smaller than the generative models. The pooled GBZ comparison changes multiple training details. Its replay requires the original weights for exact checkpoint identity. Neither a fresh run nor a new GPU is guaranteed to reproduce the submitted numbers.

The detector evaluation uses classifier-only attacks. It cannot establish robustness against an adversary optimizing for both misclassification and detector evasion. Diagnostics use summed losses. PGD divides by batch size before differentiation, which can affect tiny floating-point gradients.

See the [report sources](report/README.md) and [poster sources](poster/README.md) for the numerical comparisons. Run the tests from the repository root to verify synthetic behavior and table consistency.
