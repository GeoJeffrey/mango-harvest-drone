"""ResNet34 ripeness classifier: model definition, transforms and inference."""

from __future__ import annotations

import numpy as np

# ImageFolder sorts class folders alphabetically: not_ripe -> 0, ripe -> 1.
CLASS_NAMES = ("not_ripe", "ripe")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224


def build_model(num_classes: int = 2, pretrained: bool = False):
    from torch import nn
    from torchvision import models

    weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet34(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def eval_transform():
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def train_transform():
    """Augmentation used for training: flips, small rotations and colour jitter.

    Hue jitter is kept small on purpose, because colour is the main ripeness cue.
    """
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class RipenessClassifier:
    """Classify BGR crops as ripe / not_ripe."""

    def __init__(self, weights_path: str, device: str = "cpu", min_crop_px: int = 10) -> None:
        import torch

        self._torch = torch
        self.device = torch.device(device)
        self.model = build_model()
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.transform = eval_transform()
        self.min_crop_px = min_crop_px

    def predict(self, crop_bgr: np.ndarray) -> tuple[bool | None, float]:
        """Return (is_ripe, confidence). is_ripe is None when the crop is too small to judge."""
        import cv2
        from PIL import Image

        if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < self.min_crop_px:
            return None, 0.0
        image = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            probs = self._torch.softmax(self.model(tensor), dim=1)[0]
        idx = int(probs.argmax())
        return CLASS_NAMES[idx] == "ripe", float(probs[idx])
