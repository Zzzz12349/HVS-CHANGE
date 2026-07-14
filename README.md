# Hierarchical Feature Integration Network for Bi-Temporal Remote Sensing Change Detection Under Complex Environmental Conditions


## Environment

```
Python >= 3.8
PyTorch >= 1.10
torchvision >= 0.11
einops
timm
tqdm
numpy
matplotlib
opencv-python
scipy
scikit-learn
```

## Quick Start

### 1. Prepare dataset

Organize your dataset as:

```
data/
└── LEVIR-CD-V1/
    ├── A/              # pre-change images
    ├── B/              # post-change images
    ├── label/          # binary change labels
    └── list/
        ├── train.txt
        ├── val.txt
        └── test.txt
```

Update the dataset path in `data_config.py`.

### 2. Training

```bash
python main_cd.py \
    --project_name <name> \
    --data_name <LEVIR|DSIFN|CDD|SYS> \
    --net_G <model> \
    --batch_size <int> \
    --lr <float> \
    --max_epochs <int> \
    --loss <ce|fl|miou|mmiou>
```

### 3. Evaluation

```bash
python eval_cd.py \
    --project_name <name> \
    --net_G <model>
```

## Project Structure

```
.
├── main_cd.py                        # Training + evaluation entry
├── eval_cd.py                        # Standalone evaluation entry
├── utils.py                          # Data loading utilities
├── data_config.py                    # Dataset path configuration
├── datasets/
│   ├── CD_dataset.py                 # Change detection dataset
│   └── data_utils.py                 # Data augmentation
├── models/
│   ├── ChangeFormer.py               # ChangeFormer V1–V6
│   ├── ChangeFormerBaseNetworks.py   # Base network modules
│   ├── networks.py                   # Network factory 
│   ├── help_funcs.py                 # Transformer / attention building blocks
│   ├── trainer.py                    # Training loop
│   ├── evaluator.py                  # Evaluation loop
│   ├── losses.py                     # Loss functions
│   ├── SiamUnet_diff.py              # Baseline
│   ├── SiamUnet_conc.py              # Baseline
│   ├── Unet.py                       # Baseline
│   ├── DTCDSCN.py                    # Baseline
│   ├── resnet.py                     # ResNet backbone
│   └── pixel_shuffel_up.py           # PixelShuffle upsampling
└── misc/
    ├── imutils.py                    # Image utilities
    ├── logger_tool.py                # Logging
    ├── metric_tool.py                # Metrics (F1, IoU)
    ├── pyutils.py                    # Generic utilities
    └── torchutils.py                 # PyTorch utilities
```
