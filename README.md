# DINOSAR
### Author: Jacob Cormier

**Application of DINO in Synthetic Aperture Radar**

**Presentation:** [View DINOSAR Presentation](DINOSAR_Presentation.pdf)

DINOSAR adapts [DINO](https://github.com/facebookresearch/dino) self-supervised learning (SSL) to single-channel SAR object detection on [SARDet-100K](https://arxiv.org/abs/2403.06534), benchmarking **DeiT-Small** and **Swin-Tiny** backbones across scratch, subtle LoRA, and heavy LoRA configurations with a Faster R-CNN detection head.

---

## Installation

### Conda (Recommended)

```bash
git clone [https://github.com/Jacob5585/DINOSAR.git](https://github.com/Jacob5585/DINOSAR.git)
cd DINOSAR
conda env create -f conda.yaml
conda activate dinosar
```

### pip

```bash
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
pip install omegaconf pandas scikit-learn submitit termcolor torchmetrics kagglehub peft timm pycocotools ftfy iopath regex requests
```

---

## Setup & Downloads

### 1. Dataset (SARDet-100K)

```bash
python download_dataset.py
```

Downloads SARDet-100K and merges `train` and `val` into `train_val` (104,985 images) for Stage 1 and Stage 2 training. The `test` split (11,613 images) is held out for evaluation.

### 2. Pretrained Weights & Checkpoints

```bash
python download_weights.py
```

Downloads ImageNet-1000 pretrained weights (`DeiT-S`, `Swin-T`), trained DINO backbones, and Faster R-CNN detection heads into `weights/`.

---

## Training

Training is performed in two stages: (1) self-supervised DINO pretraining on single-channel SAR imagery (color jitter removed), followed by (2) Faster R-CNN detection head training with the backbone frozen.

### Stage 1: DINO Backbone Training
Content of the traing scripts will neeed to be adjusted for each specfic traning model configuration, see the agurment list

Single-GPU:

```bash
bash train_swin.sh
bash train_reg_vit.sh
```

Multi-GPU / Distributed (adjust `nproc_per_node` and `--batch_size_per_gpu` in the script):

```bash
bash train_swin_distributed.sh
bash train_reg_vit_distributed.sh
```

**Key Arguments:**

| Argument | Description |
| :--- | :--- |
| `--arch` | `vit_tiny`, `vit_small`, `vit_base`, `swin_tiny`, or any torchvision arch |
| `--in_chans` | Set to `1` for grayscale SAR input (3-channel pretrained weights are averaged) |
| `--use_lora` | Enable LoRA fine-tuning (`--lora_level subtle\|heavy`) |
| `--use_dense_prediction` | Enable hierarchical multi-scale dense DINO loss (Swin only) |
| `--pretrained_path` | Path to pretrained weights in `weights/` |
| `--data_path` | Path to training images (`train_val/`) |
| `--output_dir` | Output directory for checkpoints and `log.txt` |

**LoRA Configurations:**

| Parameter | Subtle LoRA | Heavy LoRA |
| :--- | :--- | :--- |
| Rank (`r`) | 16 | 64 |
| Alpha (`α`) | 32 | 128 |
| Dropout | 0.05 | 0.10 |
| Target Modules | `qkv`, `proj` | `qkv`, `proj`, `fc1`, `fc2`, `reduction` (Swin only) |

### Stage 2: Detection Head Training
Content of the traing commands will neeed to be adjusted for each specfic detection head/backbone model configuration, see the agurment list

Trains a Faster R-CNN head on the frozen Stage 1 backbone for 10 epochs across the 6 SARDet-100K classes (7 including background):

```bash
torchrun --nproc_per_node=3 detection_head_train.py \
    --model_type swin \
    --backbone_checkpoint weights/checkpoint_swin_lora.pth \
    --lora_level subtle \
    --batch_size 8 \
    --epochs 10 \
    --lora_level heavy
```
```bash
torchrun --nproc_per_node=3 detection_head_train.py \
    --model_type vit \
    --backbone_checkpoint ./output_dir_reg_vit_lora_heavy/checkpoint.pth \
    --batch_size 4 \
    --lora_level heavy
```
torchrun --nproc_per_node=3 detection_head_train.py --model_type vit --backbone_checkpoint ./output_dir_reg_vit_lora_heavy/checkpoint.pth --batch_size 8 --lora_level heavy

**Key Arguments:**

| Argument | Description |
| :--- | :--- |
| `--model_type` | `vit` or `swin` |
| `--backbone_checkpoint` | Stage 1 DINO checkpoint (loads the `student` key by default) |
| `--lora_level` | `subtle` or `heavy` (omit for scratch backbone) |
| `--batch_size` | Batch size per GPU |
| `--epochs`, `--lr` | Training schedule hyperparameters |

Checkpoints are saved to `output_dir_detection_head/<arch>_fasterrcnn_head_sardet100k.pth`.

---

## Evaluation

### Full Sweep

Evaluate all configured backbone/head pairs on the SARDet-100K test split (11,613 images):

```bash
python run_test.py --score_threshold 0.50
```

### Single Model

```bash
python test_object_detection.py \
    --model_type swin \
    --backbone_checkpoint weights/checkpoint_swin_lora.pth \
    --detection_head_checkpoint weights/swin_tiny_lora_fasterrcnn_head_sardet100k.pth \
    --lora_level subtle \
    --batch_size 50 \
    --score_threshold 0.50
```

Metrics (COCO-style mAP, AP50, per-category AP, and scale-specific AP), `predictions.json`, and sample visualizations (~10% of test images) are saved to `results/<model>_<threshold>/`.

---

## Results

All models were trained for 100 epochs (Stage 1) and 10 epochs (Stage 2) and evaluated on the SARDet-100K test split (11,613 images).

### mAP (IoU = 0.50:0.95, Confidence Threshold = 0.50)

| Category | ViT (None) | Swin (None) | Δ (ViT − Swin) | ViT (Subtle) | Swin (Subtle) | Δ (ViT − Swin) | ViT (Heavy) | Swin (Heavy) | Δ (ViT − Swin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | 24.97% | **25.76%** | -0.80% | 20.27% | **29.03%** | -8.76% | 24.52% | **30.02%** | -5.50% |
| Agnostic | 33.23% | **34.78%** | -1.55% | 27.68% | **37.90%** | -10.23% | 32.50% | **38.52%** | -6.02% |
| Ship | 42.31% | **44.38%** | -2.07% | 37.84% | **47.54%** | -9.70% | 41.91% | **47.86%** | -5.95% |
| Aircraft | 36.13% | **38.03%** | -1.90% | 25.56% | **40.41%** | -14.85% | 35.02% | **41.29%** | -6.27% |
| Car | 39.95% | **40.54%** | -0.59% | 36.98% | **46.13%** | -9.15% | 39.59% | **48.18%** | -8.59% |
| Tank | 14.88% | **15.65%** | -0.78% | 13.10% | **17.03%** | -3.93% | 13.82% | **17.05%** | -3.23% |
| Bridge | 5.92% | **6.41%** | -0.49% | 4.38% | **9.46%** | -5.08% | 5.32% | **10.69%** | -5.38% |
| Harbor | **10.60%** | 9.56% | +1.04% | 3.78% | **13.60%** | -9.82% | 11.46% | **15.05%** | -3.59% |

### mAP (IoU = 0.50:0.95, Confidence Threshold = 0.25)

| Category | ViT (None) | Swin (None) | Δ (ViT − Swin) | ViT (Subtle) | Swin (Subtle) | Δ (ViT − Swin) | ViT (Heavy) | Swin (Heavy) | Δ (ViT − Swin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | 25.80% | **26.58%** | -0.78% | 21.53% | **29.95%** | -8.42% | 25.17% | **30.76%** | -5.59% |
| Agnostic | 34.05% | **35.64%** | -1.59% | 28.94% | **38.78%** | -9.85% | 33.11% | **39.25%** | -6.14% |
| Ship | 43.03% | **45.15%** | -2.12% | 38.78% | **48.22%** | -9.44% | 42.44% | **48.53%** | -6.10% |
| Aircraft | 36.94% | **38.72%** | -1.78% | 27.71% | **41.23%** | -13.53% | 35.51% | **42.00%** | -6.48% |
| Car | 41.27% | **42.07%** | -0.80% | 37.70% | **47.23%** | -9.53% | 40.72% | **49.00%** | -8.28% |
| Tank | 15.62% | **16.31%** | -0.69% | 13.76% | **17.87%** | -4.10% | 14.53% | **18.03%** | -3.51% |
| Bridge | 6.63% | **7.16%** | -0.53% | 4.95% | **10.51%** | -5.55% | 5.82% | **11.36%** | -5.54% |
| Harbor | **11.29%** | 10.05% | +1.24% | 6.27% | **14.62%** | -8.35% | 11.99% | **15.66%** | -3.67% |

### AP50 (IoU = 0.50, Confidence Threshold = 0.50)

| Category | ViT (None) | Swin (None) | Δ (ViT − Swin) | ViT (Subtle) | Swin (Subtle) | Δ (ViT − Swin) | ViT (Heavy) | Swin (Heavy) | Δ (ViT − Swin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | 50.55% | **51.23%** | -0.68% | 41.20% | **56.89%** | -15.69% | 50.77% | **58.41%** | -7.64% |
| Agnostic | 65.50% | **66.84%** | -1.34% | 56.06% | **70.77%** | -14.71% | 65.28% | **72.09%** | -6.81% |
| Ship | 79.32% | **80.67%** | -1.35% | 74.16% | **84.65%** | -10.50% | 79.88% | **84.78%** | -4.90% |
| Aircraft | 74.61% | **76.88%** | -2.27% | 56.78% | **79.50%** | -22.71% | 74.25% | **79.39%** | -5.14% |
| Car | **77.38%** | **77.38%** | +0.00% | 71.64% | **84.84%** | -13.20% | 77.29% | **86.90%** | -9.61% |
| Tank | 24.64% | **25.93%** | -1.28% | 22.10% | **29.85%** | -7.75% | 24.75% | **29.20%** | -4.45% |
| Bridge | 17.48% | **20.36%** | -2.88% | 13.56% | **27.90%** | -14.34% | 17.38% | **31.32%** | -13.94% |
| Harbor | **29.86%** | 26.17% | +3.69% | 8.94% | **34.60%** | -25.66% | 31.08% | **38.91%** | -7.83% |

### AP50 (IoU = 0.50, Confidence Threshold = 0.25)

| Category | ViT (None) | Swin (None) | Δ (ViT − Swin) | ViT (Subtle) | Swin (Subtle) | Δ (ViT − Swin) | ViT (Heavy) | Swin (Heavy) | Δ (ViT − Swin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | 52.84% | **53.56%** | -0.71% | 44.56% | **59.17%** | -14.61% | 52.55% | **60.38%** | -7.83% |
| Agnostic | 67.63% | **69.46%** | -1.84% | 59.51% | **73.34%** | -13.83% | 66.98% | **73.92%** | -6.94% |
| Ship | 81.23% | **82.72%** | -1.49% | 76.36% | **85.80%** | -9.44% | 81.13% | **86.46%** | -5.33% |
| Aircraft | 76.79% | **78.60%** | -1.81% | 62.47% | **81.38%** | -18.91% | 75.69% | **80.81%** | -5.12% |
| Car | 80.51% | **81.31%** | -0.80% | 73.44% | **87.09%** | -13.66% | 80.09% | **88.53%** | -8.44% |
| Tank | 26.61% | **27.79%** | -1.18% | 23.96% | **32.10%** | -8.14% | 26.64% | **32.01%** | -5.37% |
| Bridge | 20.01% | **23.26%** | -3.25% | 15.73% | **31.38%** | -15.65% | 19.23% | **33.64%** | -14.41% |
| Harbor | **31.90%** | 27.66% | +4.23% | 15.40% | **37.27%** | -21.87% | 32.55% | **40.85%** | -8.30% |

---

## Repository Structure

```text
DINOSAR/
├── main_dino.py               # Stage 1: DINO self-supervised training
├── detection_head_train.py    # Stage 2: Faster R-CNN head training (DDP/torchrun)
├── test_object_detection.py   # Single-model evaluation on SARDet-100K
├── run_test.py                # Batch evaluation across all checkpoints
├── eval_*.py                  # Linear, k-NN, and retrieval evaluation scripts
├── dataset.py                 # SARDet-100K datasets & collate functions
├── model_adapter.py           # FPN adapters for DeiT/Swin -> Faster R-CNN
├── vision_transformer.py      # DeiT/ViT backbone
├── swin_transformer.py        # Swin backbone with dense multi-scale support
├── download_dataset.py        # SARDet-100K downloader & train/val merge
├── download_weights.py        # Pretrained weights & checkpoint downloader
├── train_*.sh                 # Training launch scripts
├── conda.yaml                 # Conda environment definition
└── hubconf.py                 # torch.hub entry points (upstream DINO)
```

---

## Citation

```bibtex
@mastersthesis{cormier2026dinosar,
  author  = {Cormier, Jacob},
  title   = {DINOSAR: Application of DINO in Synthetic Aperture Radar},
  school  = {SUNY Polytechnic Institute},
  year    = {2026},
  type    = {M.S. Project}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE). Upstream DINO code (c) Facebook, Inc. and its affiliates.