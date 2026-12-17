import open_clip
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from config import IMAGENET_MEAN, IMAGENET_STD, CLIP_MEAN, CLIP_STD


def load_backbone(name: str) -> tuple:
    """Pretrained backbone in eval mode that maps images to pooled features; returns (model, dim, mean, std)."""
    if name == "dinov2":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
        dim, mean, std = 384, IMAGENET_MEAN, IMAGENET_STD
    elif name == "dinov2_b":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True)
        dim, mean, std = 768, IMAGENET_MEAN, IMAGENET_STD
    elif name == "resnet50_sup":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        # Dropping the ImageNet classifier leaves the 2048-dim pooled features.
        model.fc = nn.Identity()
        dim, mean, std = 2048, IMAGENET_MEAN, IMAGENET_STD
    elif name == "resnet50_dino":
        model = torch.hub.load("facebookresearch/dino:main", "dino_resnet50", trust_repo=True)
        dim, mean, std = 2048, IMAGENET_MEAN, IMAGENET_STD
    elif name == "clip":
        # The OpenAI weights were trained with QuickGELU; plain "ViT-B-32" would only warn about the mismatch.
        clip = open_clip.create_model("ViT-B-32-quickgelu", pretrained="openai")
        # The image tower alone: encode_image(x) is visual(x), without normalization.
        model = clip.visual
        dim, mean, std = 512, CLIP_MEAN, CLIP_STD
    model.eval()
    return model, dim, mean, std


def pick_device() -> str:
    """The fastest available device: an NVIDIA GPU, then the Apple GPU, then the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
