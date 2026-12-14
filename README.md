# Fine-grained pet breed classification

How much does updating the backbone help under a two-epoch budget? This repository compares ResNet-18 and ViT-B/16 on all 37 Oxford-IIIT Pet breeds. A fifth run adds mild color jitter to the ViT fine-tuning recipe. All models start with torchvision ImageNet-1K V1 weights and a new linear classifier.

## Reproduce

Use Python 3.12 and compatible PyTorch and torchvision builds. The reference run used CPU builds of the pinned packages. For CUDA, install the matching PyTorch build for your machine first. Allow several GB for data, checkpoints and temporary optimizer states. Run from this directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --phase train
python train.py --phase test
python analyze.py
python demo.py data/oxford-iiit-pet/images/Abyssinian_201.jpg --run resnet_head
```

The first training run downloads the [dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) and model weights. For an offline dataset, place images and annotations under data/oxford-iiit-pet/. Training automatically selects CUDA when available and otherwise runs on CPU. BF16 autocast is used where supported by the reference checks. Small numerical differences across devices and software versions are expected.

For one model use `python train.py --runs resnet_head`. The other IDs are resnet_full, vit_head, vit_full and vit_jitter. Analysis needs all five. Repeating the same command resumes from the last complete training epoch or skips completed runs. Keep the same configuration when resuming. For a different epoch budget or new study choose a fresh --out directory and adjust the results path in analyze.py. Keep test evaluation separate until all choices are fixed.

## Protocol and files

* Seed 42, breed-stratified trainval split (2,944 train and 736 validation), 3,669 official test images. The train and val indices refer to trainval.txt. Test indices refer to test.txt. The split manifest also stores the exact filenames and label order.
* Random resized crop (area 0.7 to 1.0) and horizontal flip in training. Resize shorter side to 256 and take a 224 center crop for evaluation. ImageNet normalization throughout. Jitter strengths are 0.1 for brightness, contrast and saturation, 0.02 for hue.
* AdamW, batch size 16, decay 0.01, two epochs, no scheduler. ResNet head learning rate 0.003 and backbone 0.0001. ViT head 0.001 and backbone 0.00001. Frozen encoders stay in evaluation mode. The highest validation accuracy wins, with ties going to the earlier checkpoint.
* Each results subdirectory contains history.json, best.pt, metrics.json and test.pt (logits and labels). The analysis exports summary.csv, effects.csv, recall.csv, pairs.csv, predictions.csv, confusion matrices, curves and example crops. The paired bootstrap resamples test images 10,000 times. Its intervals do not measure training-seed variability.
* Demo scores are softmax probabilities over the fixed label set. A photo outside the dataset still receives a prediction. Only load trusted checkpoints.

The original data and pretrained weights remain subject to their providers' terms. See Parkhi et al., Cats and Dogs (CVPR 2012), He et al., Deep Residual Learning for Image Recognition (CVPR 2016), and Dosovitskiy et al., An Image Is Worth 16x16 Words (ICLR 2021).
