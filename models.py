"""Shared model architectures, preprocessing transforms, and inference helpers
for SmartRoad Bangladesh (used by both Google Colab training and local app/eval).
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Canonical alphabetical order matching torchvision.datasets.ImageFolder
CLASS_NAMES: List[str] = [
    "Major Damage",
    "Manhole",
    "Minor Damage",
    "Normal Road",
    "Speed Breaker",
]

PRIORITY_MAP: Dict[str, str] = {
    "Major Damage": "High",
    "Manhole": "High",
    "Minor Damage": "Medium",
    "Speed Breaker": "Medium",
    "Normal Road": "Low",
}

# Hex colors used for charts and Folium map pins (true yellow renders cleanly)
MARKER_HEX_COLOR_MAP: Dict[str, str] = {
    "Major Damage": "#E53935",   # Red
    "Manhole": "#FB8C00",        # Orange
    "Speed Breaker": "#FB8C00",  # Orange
    "Minor Damage": "#FDD835",   # Yellow
    "Normal Road": "#43A047",    # Green
}

MARKER_COLOR_NAME_MAP: Dict[str, str] = {
    "Major Damage": "Red",
    "Manhole": "Orange",
    "Speed Breaker": "Orange",
    "Minor Damage": "Yellow",
    "Normal Road": "Green",
}

ANN_IMAGE_SIZE: int = 64
CNN_IMAGE_SIZE: int = 224

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


class RoadANN(nn.Module):
    """MLP baseline trained on flattened 64x64x3 RGB road images."""

    def __init__(
        self,
        num_classes: int = len(CLASS_NAMES),
        image_size: int = ANN_IMAGE_SIZE,
    ) -> None:
        super().__init__()
        in_features = 3 * image_size * image_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (SE) channel attention module."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduced = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y


class RoadAttentionCNN(nn.Module):
    """Lightweight Attention CNN: ResNet18 enhanced with SE channel attention
    after stages 2, 3, and 4 (inspired by A+MCNN).
    """

    def __init__(
        self,
        num_classes: int = len(CLASS_NAMES),
        pretrained: bool = False,
        dropout: float = 0.3,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.se2 = SEBlock(128, reduction=se_reduction)

        self.layer3 = backbone.layer3
        self.se3 = SEBlock(256, reduction=se_reduction)

        self.layer4 = backbone.layer4
        self.se4 = SEBlock(512, reduction=se_reduction)

        self.avgpool = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.se2(self.layer2(x))
        x = self.se3(self.layer3(x))
        x = self.se4(self.layer4(x))
        x = self.avgpool(x)
        return self.classifier(x)


def get_transforms(model_type: str, is_train: bool = False) -> transforms.Compose:
    """Return preprocessing transforms for 'ann' or 'cnn'."""
    key = model_type.lower().strip()
    if key == "ann":
        ops: List[object] = [transforms.Resize((ANN_IMAGE_SIZE, ANN_IMAGE_SIZE))]
        if is_train:
            ops.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            ])
        ops.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])
        return transforms.Compose(ops)

    if key == "cnn":
        if is_train:
            return transforms.Compose([
                transforms.RandomResizedCrop(CNN_IMAGE_SIZE, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=12),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        return transforms.Compose([
            transforms.Resize((CNN_IMAGE_SIZE, CNN_IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'ann' or 'cnn'.")


def build_model(
    model_type: str,
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = False,
) -> nn.Module:
    """Instantiate RoadANN or RoadAttentionCNN."""
    key = model_type.lower().strip()
    if key == "ann":
        return RoadANN(num_classes=num_classes)
    if key == "cnn":
        return RoadAttentionCNN(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'ann' or 'cnn'.")


def load_checkpoint(
    model_type: str,
    checkpoint_path: str,
    device: Union[str, torch.device] = "cpu",
    num_classes: int = len(CLASS_NAMES),
) -> Tuple[nn.Module, List[str]]:
    """Load a saved .pth checkpoint (supports both raw state_dict and metadata dict)."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device_obj = torch.device(device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device_obj, weights_only=False)
    except TypeError:
        # Compatibility with older PyTorch versions without weights_only argument
        checkpoint = torch.load(checkpoint_path, map_location=device_obj)

    class_names = list(CLASS_NAMES)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        if checkpoint.get("class_names"):
            class_names = list(checkpoint["class_names"])
            num_classes = len(class_names)
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model = build_model(model_type, num_classes=num_classes, pretrained=False)
    model.load_state_dict(state_dict, strict=True)
    model.to(device_obj)
    model.eval()
    return model, class_names


def get_model_size_mb(checkpoint_path: str) -> float:
    """Return file size of a saved model checkpoint in megabytes."""
    if not os.path.isfile(checkpoint_path):
        return 0.0
    return os.path.getsize(checkpoint_path) / (1024 * 1024)


def get_priority(class_name: str) -> str:
    """Map predicted road class to maintenance priority level."""
    return PRIORITY_MAP.get(class_name, "Medium")


def predict_image(
    model: nn.Module,
    pil_image: Image.Image,
    model_type: str,
    device: Union[str, torch.device] = "cpu",
    class_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Run single-image inference and return class, confidence, probabilities,
    maintenance priority, and inference time in milliseconds.
    """
    labels = class_names if class_names is not None else CLASS_NAMES
    transform = get_transforms(model_type, is_train=False)
    device_obj = torch.device(device)

    rgb_image = pil_image.convert("RGB")
    input_tensor = transform(rgb_image).unsqueeze(0).to(device_obj)

    model.eval()
    with torch.no_grad():
        if device_obj.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        if device_obj.type == "cuda":
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - start) * 1000.0

    probs_list = probs.detach().cpu().tolist()
    pred_idx = int(torch.argmax(probs).item())
    predicted_class = labels[pred_idx]
    confidence = probs_list[pred_idx] * 100.0

    return {
        "predicted_class": predicted_class,
        "predicted_index": pred_idx,
        "confidence": confidence,
        "probabilities": {labels[i]: probs_list[i] * 100.0 for i in range(len(labels))},
        "priority": get_priority(predicted_class),
        "inference_ms": inference_ms,
    }
