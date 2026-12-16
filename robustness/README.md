# Oxford-IIIT Pet: Robustness and Predictive Calibration

This directory contains the experimental results and visualizations supporting the robustness and predictive calibration study in the final report.

The robustness study investigates how transfer learning strategies, paired supervision, and Jensen–Shannon (JS) consistency regularization affect classification accuracy and predictive calibration under image corruptions.

## Experiment Notebook

The training and evaluation notebook is available in the repository root:

- [Pets_Robustness.ipynb](../Pets_Robustness.ipynb)

The notebook covers frozen-backbone experiments, full fine-tuning, multi-seed evaluation, statistical uncertainty analysis, and predictive calibration.

## Experimental Setup

- Dataset: Oxford-IIIT Pet
- Number of classes: 37
- Training images: 2,944
- Validation images: 736
- Test images: 3,669
- Model configurations: 9
- Evaluation conditions: 23
- Random seeds: 42, 123, 2026, 3407, 777
- Bootstrap repetitions: 5,000
- Calibration bins: 15

## Model Configurations

| Model | Backbone | Training Strategy |
|-------|----------|-------------------|
| A | ResNet-18 | Frozen, clean supervision |
| B | ResNet-18 | Frozen, paired supervision |
| C | ResNet-18 | Frozen, paired supervision with MLP |
| D | ResNet-18 | Frozen, paired supervision with JS |
| E | ViT-B/16 | Frozen, clean supervision |
| F | ViT-B/16 | Frozen, paired supervision |
| G | ViT-B/16 | Frozen, paired supervision with JS |
| H | ResNet-18 | Full fine-tuning, paired supervision |
| I | ResNet-18 | Full fine-tuning, paired supervision with JS |

## Evaluation Conditions

Each model was evaluated under 23 image conditions:

- One clean condition
- Six corruption types at three severity levels
- Four adaptive preprocessing conditions

The corruption types include brightness reduction, color tint, Gaussian blur, noise, JPEG compression, and contrast changes.

## Results and Visualizations

| Experiment | Visualization | Results |
|------------|---------------|---------|
| Nine-model comparison | [Figure 3](figures/Nine_Model_Comparison.pdf) | [Model comparison](results/All_Models_Comparison.csv) |
| Training dynamics | [Figure 4](figures/HI_Training_Dynamics.pdf) | [Training summary](results/HI_Training_Summary.csv) |
| Multi-seed evaluation | [Figure 5](figures/HI_Multiseed_Analysis.pdf) | [Five-seed statistics](results/HI_Multiseed_Statistics.csv) |
| Paired bootstrap analysis | 5,000 resamples | [Table 3](results/HI_paired_bootstrap.csv) |
| Predictive calibration | [Figure 6](figures/HI_Calibration_Analysis.pdf) | [ECE comparison](results/HI_ECE_Comparison.csv) |

## Key Findings

- Frozen ViT-B/16 with paired supervision and JS consistency regularization (Model G) achieved the highest mean corruption accuracy of 89.90% among the nine configurations in the seed-42 comparison.
- Model G also achieved the smallest robustness drop of 3.32 percentage points.
- Across five matched training seeds, adding JS regularization to fully fine-tuned ResNet-18 reduced mean corruption accuracy by 0.43 percentage points.
- Mean Expected Calibration Error (ECE) across corruptions decreased by 0.27 percentage points.
- Under severe corruptions, mean ECE decreased from 4.981 to 4.205 percentage points.
- On clean images, mean ECE increased from 1.290 to 2.106 percentage points.

These findings highlight a trade-off between classification accuracy and predictive calibration under distribution shifts.

## Reproducibility

The experiment notebook is designed for Google Colab with GPU acceleration.

1. Open the notebook in Google Colab.
2. Select a GPU runtime.
3. Set QUICK = False for the full experiment.
4. Execute the notebook cells in order.

The exported CSV files and PDF figures are included in this directory. Model weights, feature caches, and individual prediction tensors are excluded due to storage requirements.

The paired bootstrap intervals quantify test-image sampling uncertainty for fixed checkpoints. Multi-seed experiments separately examine training variability under a fixed data split.

## Contributor

Chenyan Zhao — robustness evaluation, full fine-tuning experiments, multi-seed analysis, paired bootstrap analysis, predictive calibration, and experimental visualization.
