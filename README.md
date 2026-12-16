# Fine-grained pet breed classification with transfer learning

How much does updating the backbone help on 37 Oxford-IIIT Pet breeds? This project compares ResNet-18 and ViT-B/16 under head-only training and full fine-tuning. A fifth condition adds mild color jitter to the fine-tuned ViT. All five models use the same image manifest and start from torchvision ImageNet-1K V1 weights.

[Run the live demo in Colab](https://colab.research.google.com/github/WendyZhang81/DL4CV-Pet-Breeds/blob/main/DL4CV_Live_Demo.ipynb) · [See example predictions](#single-image-demo) · [Train in Colab](https://colab.research.google.com/github/WendyZhang81/DL4CV-Pet-Breeds/blob/main/Pets_Colab.ipynb) · [Test results](summary.csv) · [Learning rates](lr_comparison.csv) · [Paired changes](effects.csv) · [Breed recall](recall.csv)

## Robustness and Predictive Calibration

We extended the transfer learning study to investigate
classification robustness and predictive calibration
under image corruptions.

The extended experiments cover:

- Nine model configurations using ResNet-18 and ViT-B/16
- 23 image conditions across six corruption types
- Paired supervision and Jensen-Shannon consistency regularization
- Full fine-tuning and frozen-backbone comparisons
- Multi-seed evaluation with five random seeds
- Paired bootstrap analysis with 5,000 repetitions
- Expected Calibration Error (ECE) with 15 confidence bins

Frozen ViT-B/16 with paired supervision and JS regularization
achieved the highest mean corruption accuracy (89.90%)
in the seed-42 comparison. For fully fine-tuned ResNet-18,
JS regularization reduced mean calibration error under
corruptions while slightly decreasing classification accuracy.

### Resources

- [Robustness Experiment Notebook](Pets_Robustness.ipynb)
- [Experiment Documentation](robustness/README.md)
- [Experimental Results](robustness/results/)
- [Experimental Figures](robustness/figures/)


## Primary Transfer Learning Results

Nine trials ran for 57 epochs in total on a Tesla T4. Each model was selected by validation accuracy before evaluation on the same 3,669 test images.

| Condition | Selected epoch | Validation | Correct | Test | Macro recall | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 head | 8 | 91.85% | 3,274 | 89.23% | 89.09% | 0.3485 |
| ResNet-18 full | 2 | 91.03% | 3,298 | 89.89% | 89.86% | 0.3757 |
| ViT-B/16 head | 4 | 95.24% | 3,404 | 92.78% | 92.74% | 0.2323 |
| ViT-B/16 full | 5 | 95.38% | 3,427 | 93.40% | 93.39% | **0.2151** |
| ViT-B/16 full with jitter | 7 | 95.65% | 3,432 | **93.54%** | **93.53%** | 0.2280 |

Jitter corrected 41 mistakes and introduced 36. The paired 95% interval for the net change is −0.327 to +0.627 percentage points. The two models both missed 201 images. On those images mean cross-entropy rose from 2.991 to 3.424. This explains why the top-1 leader had higher overall loss. The intervals condition on one training seed. The two-epoch pilot used the same test set.

## Inspect the reported run without a GPU

Start in a fresh clone. The [reference archive](reference_results.zip) contains histories, selected settings, test logits, image names, per-image predictions and count matrices. Extract it in a separate directory from any new training run. It contains no model weights or raw photos.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p review/report
cd review
python -m zipfile -e ../reference_results.zip .
python ../report_stats.py
python ../figures.py
python ../paired_details.py
cd ..
```

The scripts print confidence counts and loss contributions, then write the learning curves and confusion panels under review/report. Root-level CSV files are snapshots of the reported run. Generated files go under results or report in the working directory.

## Reproduce training

For the primary experiments, open [Pets_Colab.ipynb](Pets_Colab.ipynb) in Colab. Select a GPU runtime and run all cells. The default mounts Google Drive for resumable checkpoints under MyDrive/DL4CV_GPU_v2/results. Set SAVE_TO_DRIVE to False for temporary storage. Download results and any desired checkpoints before disconnecting. Use a fresh output directory if you already have an earlier run.

For a local run, use Python 3.11 or 3.12 and install a matching CUDA-enabled pair of PyTorch and torchvision before the remaining requirements. The recorded Colab environment used torch 2.14.1+cu130 and torchvision 0.29.1+cu130. GPU, precision and package differences may change the numbers. Allow several GB for data and checkpoints. From the project root run

```bash
python check.py
python study.py train
python study.py test
python analyze.py
mkdir -p report
python paired_details.py
python report_stats.py
python figures.py
```

The first check downloads the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/). The training entry point is study.py. The shared model, preprocessing and batch code live in train.py. Repeating the training command resumes the last complete epoch. Keep the configuration and output directory unchanged when resuming. To start over, use a fresh working directory. For an existing dataset, put images and annotations in data/oxford-iiit-pet/.

## Single-image demo

The fine-tuned ViT-B/16 with color jitter was more confident about the dog it misclassified than the cat it identified correctly. These figures come from the recorded Colab demonstration. Each shows the 224 × 224 crop and the top three softmax scores across 37 breeds.

![Abyssinian correctly classified with 85.74% confidence](demo/abyssinian.png)

![Basset Hound misclassified as Beagle with 99.96% confidence](demo/basset_hound.png)

The cat scored 85.74% in this demo and 85.96% in the archived test run. The report uses the archived score. Both runs ranked the same three breeds in the same order.

### Run in Colab

1. Open [DL4CV_Live_Demo.ipynb](https://colab.research.google.com/github/WendyZhang81/DL4CV-Pet-Breeds/blob/main/DL4CV_Live_Demo.ipynb). The two saved outputs are also visible in the [notebook preview](DL4CV_Live_Demo.ipynb) without a GPU or checkpoint.
2. For live inference, use the **vit_jitter** checkpoint produced by [training](#reproduce-training). The default path is `MyDrive/DL4CV_GPU_v2/results/vit_jitter/best.pt`. If you saved it elsewhere, edit `CHECKPOINT` or enable `MANUAL_UPLOAD` and select that file. Weights are excluded from this repository. The archive's `test.pt` contains saved predictions and cannot load the model.
3. Run the three setup cells in order. CPU and GPU both work. The notebook reuses local Oxford images when available or downloads the image archive (about 800 MB).
4. Run **Case 1** and **Case 2** separately. To try your own JPG or PNG, enable `TRY_UPLOAD` in the optional cell. The reference label is only used to check the result after inference.

### Run from the command line

After training, or after restoring a matching results/split.json and results/vit_jitter/best.pt from your own run, execute

```bash
python demo.py data/oxford-iiit-pet/images/Abyssinian_201.jpg --run vit_jitter
python demo.py data/oxford-iiit-pet/images/basset_hound_200.jpg --run vit_jitter
```

Replace the image path with another photograph to print three predicted breeds and their softmax scores. Run IDs are resnet_head, resnet_full, vit_head, vit_full and vit_jitter. Scores are relative to 37 known classes. The demo always returns a prediction, even for an unfamiliar animal.

## Protocol

* Seed 42. Stratify the official trainval list by breed into 2,944 training and 736 validation images. Preserve the 3,669 official test examples.
* Train on 224-pixel random resized crops with horizontal flips. Use a deterministic center crop at evaluation and ImageNet normalization throughout. Jitter changes brightness, saturation and contrast by up to 10% and hue by up to 0.02.
* Compare frozen head rates of 0.001 and 0.003 for ResNet, and 0.0003 and 0.001 for ViT. Fix each winning head rate and compare backbone rates of 0.00003 and 0.0001 for ResNet, and 0.000003 and 0.00001 for ViT. Reuse both selected ViT rates in the jitter trial.
* AdamW, weight decay 0.01, batch size 16. Train at least five and at most eight epochs with patience two. Select the earliest epoch with maximum validation accuracy. The first trial wins a tied comparison. The five choices are stored in results/selection.json.
* Analyze paired correctness using 10,000 image bootstrap samples. See results/predictions.csv for the per-image decisions and results/trials for all nine histories.

Dataset and model credits include Parkhi et al., Cats and Dogs (CVPR 2012), He et al., Deep Residual Learning for Image Recognition (CVPR 2016), and Dosovitskiy et al., An Image Is Worth 16x16 Words (ICLR 2021).

## Authors and contributions

**Dingwen Zhang** proposed the research questions, drafted the proposal and designed the primary transfer learning study. She ran the GPU experiments, compared learning rates and fine-tuning strategies, analyzed classification errors and paired uncertainty, prepared the initial report and single-image demo, and maintained the repository.

**Chenyan Zhao** Chenyan Zhao revised the proposal and led the robustness and predictive calibration study. She designed nine model configurations across 23 evaluation conditions and conducted 45 training runs. She performed multi-seed statistical analysis, 5,000 paired bootstrap resamples, and calibration analysis across 230 evaluation records. She developed the robustness evaluation notebook, generated experimental tables and figures, authored the corresponding research sections of the final report, prepared the entire team's presentation slides, and produced the robustness demonstration.
