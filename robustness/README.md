# Oxford-IIIT Pet robustness results

Supporting data for Section 8. This folder contains exported metrics and figures only. Training code, model weights and individual predictions are excluded.

| Report item | Figure | Data |
| --- | --- | --- |
| Nine configurations, seed 42 | [Figure 5](figures/Nine_Model_Comparison.pdf) | [Accuracy by condition](results/All_Models_Comparison.csv) |
| Full fine-tuning, seed 42 | [Figure 6](figures/HI_Training_Dynamics.pdf) | [Training summary](results/HI_Training_Summary.csv) |
| Five matched seeds | [Figure 7](figures/HI_Multiseed_Analysis.pdf) | [Table 6](results/HI_Multiseed_Statistics.csv) |
| Paired bootstrap, seed 42 | 5,000 test-image resamples | [Table 7](results/HI_paired_bootstrap.csv) |
| Calibration, 15 equal-width bins | [Figure 8](figures/HI_Calibration_Analysis.pdf) | [Table 8](results/HI_ECE_Comparison.csv) |

H and I both use full ResNet-18 fine-tuning with paired clean and corrupted images. I adds a Jensen–Shannon consistency penalty with weight 5. Differences are I minus H in percentage points. Across seeds 42, 123, 2026, 3407 and 777, mean corruption accuracy changed by −0.43 points and mean expected calibration error changed by −0.27 points. Lower calibration error is better.

Each evaluation covers 23 views of 3,669 test images. All Corruptions averages 18 views (six corruption types at three levels), excluding clean and four adaptive views. The bootstrap intervals describe test-image sampling for fixed checkpoints. The frozen multi-seed summary reports validation results.
