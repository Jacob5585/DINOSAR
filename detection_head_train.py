import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection.faster_rcnn import FasterRCNN, FastRCNNPredictor
from torchvision.transforms import functional as F
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import argparse
import os

from model_adapter import load_adapted_model
from dataset import SARDet100KDataset, collate_fn

class ToTensor(object):
    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target

def train_one_epoch(model, frozen_backbone, optimizer, data_loader, device, epoch):
    model.train()
    frozen_backbone.eval()
    total_loss = 0.0


    for i, (images, targets) in enumerate(data_loader):
        images = [image.to(device) for image in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()

        if (i +1) % 10 == 0 and local_rank == 0 and local_rank == 0:
            print(f"Epoch [{epoch+1}], Step [{i+1}/{len(data_loader)}], Loss: {losses.item():.4f}")

    if local_rank == 0:
        print(f"Epoch [{epoch+1}] Complete | Avg Loss: {total_loss / len(data_loader):.4f}")

def setup_distributed():
    # torchrun automatically injects environment variables
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup_distributed():
    dist.destroy_process_group()

local_rank = setup_distributed()

def main():
    parser = argparse.ArgumentParser(
        description="Train a Faster R-CNN detection head directly on a frozen DINO ViT/Swin backbone."
    )
    parser.add_argument("--model_type", required=True, choices=["vit", "swin"])
    parser.add_argument("--backbone_checkpoint", required=True, help="Path to the DINO-pretrained (optionally LoRA) backbone checkpoint.")
    parser.add_argument("--backbone_checkpoint_key", default="student", help="Which entry of the DINO checkpoint dict to read ('student' or 'teacher').")
    parser.add_argument("--arch", default=None, help="Defaults to vit_small for vit, swin_tiny for swin.")
    parser.add_argument("--patch_size", type=int, default=None, help="Defaults to 16 for vit, 4 for swin.")
    parser.add_argument("--window_size", type=int, default=7, help="Swin only.")
    parser.add_argument("--in_chans", type=int, default=1)
    parser.add_argument('--lora_level', default=None, type=str, choices=['subtle', 'heavy'],  help='Lora config to use, subtle or heavy lora modification')
    # parser.add_argument("--image_dir", default="datasets/SARDet_100K/JPEGImages/train_val")
    # parser.add_argument("--annotation_file", default="datasets/SARDet_100K/Annotations/train_val.json")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    # parser.add_argument("--output_dir", default="output_dir_detection_head")
    args = parser.parse_args()
 
    arch = args.arch or ("vit_small" if args.model_type == "vit" else "swin_tiny")
    patch_size = args.patch_size or (16 if args.model_type == "vit" else 4)

    #device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    #local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    IMAGE_DIR = "datasets/SARDet_100K/JPEGImages/train_val"
    ANNOTATION_FILE = "datasets/SARDet_100K/Annotations/train_val.json"
    OUTPUT_DIR = "output_dir_detection_head"
    NUM_CLASSES = 7 # background + 6 catagories

    dataset = SARDet100KDataset(image_dir=IMAGE_DIR, annotation_file=ANNOTATION_FILE, transforms=ToTensor())
    sampler = DistributedSampler(dataset, shuffle=True)

    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        #shuffle=True,
        num_workers=8,
        collate_fn=collate_fn
    )

    adapted_backbone = load_adapted_model(
        args.model_type,
        checkpoint_path=args.backbone_checkpoint,
        in_chans=args.in_chans,
        arch=arch,
        patch_size=patch_size,
        window_size=args.window_size,
        lora_level=args.lora_level
    )

    frozen_adapted_backbone = adapted_backbone.model
    for p in frozen_adapted_backbone.parameters():
        p.requires_grad = False
    
    model = FasterRCNN(adapted_backbone, num_classes=NUM_CLASSES)
    model.transform.image_mean = [0.449]
    model.transform.image_std = [0.226]
    model.to(device)

    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    
    # 4. Filter parameters to pass ONLY trainable parameters to SGD
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable_params, lr=0.005, momentum=0.9, weight_decay=0.0005)

    epochs = args.epochs
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        train_one_epoch(model, frozen_adapted_backbone, optimizer, data_loader, device, epoch)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model_arch = arch + '_lora_' + args.lora_level  if 'lora' in args.backbone_checkpoint else arch + '_scratch'
    torch.save(model.state_dict(), f"{OUTPUT_DIR}/{model_arch}_fasterrcnn_head_sardet100k.pth")
    print(f"Training finished. Checkpoint saved to {OUTPUT_DIR}/{model_arch}_fasterrcnn_head_sardet100k.pth")

if __name__ == "__main__":
    main()
