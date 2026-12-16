#!/bin/bash
torchrun --nproc_per_node=1 main_dino.py \
    --arch swin_tiny \
    --patch_size 4 \
    --window_size 7 \
    --data_path datasets/SARDet_100K/JPEGImages/train_val \
    --batch_size_per_gpu 16 \
    --epochs 100 \
    --in_chans 1 \
    --use_dense_prediction True \
    --use_lora True \
    --lora_level heavy \
    --output_dir output_dir_swin_lora_heavy \
    --pretrained_path swin_tiny_patch4_window7_224.pth