import torch
import torch.nn as nn
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.models.detection import FasterRCNN
from peft import get_peft_model, LoraConfig
from collections import OrderedDict

import vision_transformer as vits
import swin_transformer as swins

def lora_config(lora_level):
    if lora_level == 'subtle':
        return LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["qkv", "proj"],
            bias="none"
        )
    elif lora_level == 'heavy':
        return LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.1,
            target_modules=["qkv", "proj", "fc1", "fc2", "reduction"],
            bias="none",
        )

    raise ValueError(
        f"Unsupported LORA level: {lora_level!r}. "
        "Expected 'subtle' or 'heavy'."
    )

FPN_OUT_CHANNELS = 256

def load_detection_head(model, detection_head_checkpoint_path):
    detection_head_checkpoint = torch.load(detection_head_checkpoint_path, map_location='cpu', weights_only=False)
    head_state_dict = detection_head_checkpoint.get("model", detection_head_checkpoint)
    # non_backbone_state_dict = {k: v for k, v in head_state_dict.items() if not k.startswith("backbone.")}
    non_backbone_state_dict = {k: v for k, v in head_state_dict.items() if not k.startswith("backbone.model.")}

    model.load_state_dict(non_backbone_state_dict, strict=False)

    return model

def extract_backbone(checkpoint, key):
    state_dict = checkpoint.get(key, checkpoint)

    for prefix in ("module.backbone.", "backbone."):
        matched = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}

        if matched:
            lora_state = any(k.startswith("base_model.model.") for k in matched)
            return matched, lora_state

    raise ValueError(
        "No 'backbone' weights found under 'module.backbone.' or 'backbone.' in this "
        f"checkpoint (key={key!r}). Saw top-level keys: {list(state_dict.keys())[:5]}"
    )

def load_model(model, backbone, lora_state, lora_level):
    if lora_state:
        peft_model = get_peft_model(model, lora_config(lora_level))
        peft_model.load_state_dict(backbone, strict=False)
        model = peft_model.merge_and_unload()
    else:
        model.load_state_dict(backbone, strict=False)

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    return model

def load_vit_backbone(checkpoint_path, arch, patch_size, in_chans, key='student', lora_level="heavy"):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    backbone, lora_state = extract_backbone(checkpoint, key)

    model = vits.__dict__[arch](
        patch_size=patch_size,
        in_chans=in_chans
    )

    model = load_model(model, backbone, lora_state, lora_level)

    return model

def load_swin_backbone(checkpoint_path, arch, patch_size, window_size, in_chans, key='student', lora_level="heavy"):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    backbone, lora_state = extract_backbone(checkpoint, key)

    model = swins.__dict__[arch](
        patch_size=patch_size,
        in_chans=in_chans,
        window_size=window_size,
        use_dense_prediction=True
    )

    model = load_model(model, backbone, lora_state, lora_level)

    return model

def vit_spatial_map(model, x):
    """
    VisionTransformer.forward() only returns the pooled CLS token, throwing away spatial
    layout -- no use for Faster R-CNN, which needs a (B,C,H,W) feature map. This runs the
    same blocks manually, keeps every patch token (dropping only the CLS token), and
    reshapes them back into their original H/patch_size x W/patch_size grid.
    """
    B, _, H_image, W_image = x.shape
    patch_size = model.patch_embed.patch_size
    Hp, Wp = H_image // patch_size, W_image // patch_size

    tokens = model.prepare_tokens(x)

    for blk in model.blocks:
        tokens = blk(tokens)

    tokens = model.norm(tokens)

    patch_tokens = tokens[:, 1:, :]
    C = patch_tokens.shape[-1]
    feature_map = patch_tokens.transpose(1, 2).reshape(B, C, Hp, Wp)

    return feature_map

def swin_spatial_map(model, x):
    """
    SwinTransformer.forward() only returns a pooled vector. Swin is
    naturally hierarchical though (4 stages at strides 4/8/16/32, just like a ResNet's
    C2-C5), so this runs each stage manually and keeps its pre-downsample spatial output
    (using stage_norms, allocated because use_dense_prediction=True during training) as
    (B, C_i, H_i, W_i), ready to feed straight into an FPN.
    """
    tokens, H, W = model.patch_embed(x)
    tokens = model.pos_drop(tokens)

    stage_maps = []
    for i, layer in enumerate(model.layers):
        x_out, H_out, W_out, tokens, H, W = layer(tokens, H, W)

        if hasattr(model, "stage_norms"):
            x_out = model.stage_norms[i](x_out)

        C = x_out.shape[-1]
        feature_map = x_out.transpose(1, 2).reshape(x_out.shape[0], C, H_out, W_out)
        stage_maps.append(feature_map)

    return stage_maps

class ViTFeaturePyramidbackboneAdapter(nn.Module):
    """
    ViT has no hierarchy -- just one stride-16 grid of patch tokens. This resamples that
    single feature map to strides {4,8,16,32} with a small conv/deconv stack per level
    (ViTDet's "simple feature pyramid"), then fuses those 4 same-channel maps with a
    standard FPN (+ an extra max-pooled 'pool' level), producing the same 5-level,
    256-channel-per-level output torchvision's fasterrcnn_resnet50_fpn backbone produces
    -- which is what lets the pretrained RPN/box head weights drop in unmodified.
    """
    def __init__(self, model, out_channels=FPN_OUT_CHANNELS):
        super().__init__()
        self.model = model
        dim = model.embed_dim
        self.out_channels = out_channels

        self.stride4 = nn.Sequential(
            nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2),
        )
        self.stride8 = nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2)
        self.stride16 = nn.Identity()
        self.stride32 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[dim, dim, dim, dim],
            out_channels=out_channels,
            extra_blocks=LastLevelMaxPool(),
        )

    def forward(self, x):
        base = vit_spatial_map(self.model, x)
        levels = OrderedDict()
        levels["0"] = self.stride4(base)
        levels["1"] = self.stride8(base)
        levels["2"] = self.stride16(base)
        levels["3"] = self.stride32(base)

        return self.fpn(levels)

class SwinFeaturePyramidbackboneAdapter(nn.Module):
    """
    Swin's 4 stages sit naturally at strides 4/8/16/32 -- same as a ResNet's C2-C5 -- so
    they're fed directly into a standard FPN (+ extra 'pool' level), again matching
    fasterrcnn_resnet50_fpn's backbone output exactly.
    """
    def __init__(self, model, out_channels=FPN_OUT_CHANNELS):
        super().__init__()
        self.model = model
        self.out_channels = out_channels

        self.fpn = FeaturePyramidNetwork(
            in_channels_list=list(model.embed_dims),
            out_channels=out_channels,
            extra_blocks=LastLevelMaxPool(),
        )

    def forward(self, x):
        stage_maps = swin_spatial_map(self.model, x)
        levels = OrderedDict((str(i), fm) for i, fm in enumerate(stage_maps))

        return self.fpn(levels)

def load_adapted_model(arch_type, checkpoint_path, in_chans=1, checkpoint_key='student', lora_level='heavy', **arch_kwargs):
    if arch_type == "vit":
        vit = load_vit_backbone(
            checkpoint_path=checkpoint_path,
            arch=arch_kwargs.get("arch", "vit_small"),
            patch_size=arch_kwargs.get("patch_size", 16),
            in_chans=in_chans,
            key=checkpoint_key,
            lora_level=lora_level
        )
        return ViTFeaturePyramidbackboneAdapter(vit)

    elif arch_type == "swin":
        swin = load_swin_backbone(
            checkpoint_path=checkpoint_path,
            arch=arch_kwargs.get("arch", "swin_tiny"),
            patch_size=arch_kwargs.get("patch_size", 4),
            in_chans=in_chans,
            window_size=arch_kwargs.get("window_size", 7),
            key=checkpoint_key,
            lora_level=lora_level
        )
        return SwinFeaturePyramidbackboneAdapter(swin)

    else:
        raise ValueError(f"arch_type must be 'vit' or 'swin', got {arch_type!r}")

def combine_backbone_detection_head(arch_type, backbone_checkpoint_path, detection_head_checkpoint_path,
                                    num_classes, backbone_checkpoint_key='student', in_chans=1, lora_level='heavy',
                                    **backbone_arch_kwargs):
    backbone = load_adapted_model(
        arch_type,
        backbone_checkpoint_path,
        in_chans=in_chans,
        checkpoint_key=backbone_checkpoint_key,
        lora_level=lora_level,
        **backbone_arch_kwargs
    )

    model = FasterRCNN(backbone, num_classes=num_classes)
    model.transform.image_mean = [0.449]
    model.transform.image_std = [0.226]

    load_detection_head(model, detection_head_checkpoint_path)

    model.eval()

    return model