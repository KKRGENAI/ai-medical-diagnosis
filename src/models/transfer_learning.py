"""
=======================================================================
AI-Powered Medical Diagnosis System
Transfer Learning Models (ResNet50, EfficientNet-B0)

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

PURPOSE:
    Uses pretrained ImageNet models fine-tuned for medical imaging.
    These achieve ~95%+ accuracy and are the recommended choice.

WHAT IS TRANSFER LEARNING?
    Instead of training a model from scratch (which needs millions of
    images and weeks of compute), we start with a model already trained
    on 1.2 million images (ImageNet) and adapt it to our medical task.

    Think of it like a doctor who learned anatomy first, then
    specialised in radiology — much faster than starting from zero!

MODELS:
    ResNet50     - Deep 50-layer network, very reliable
    EfficientNet - Modern, more efficient, slightly better accuracy
=======================================================================
"""

import torch
import torch.nn as nn
from torchvision import models


class TransferLearningModel(nn.Module):
    """
    Wrapper around pretrained torchvision models for medical classification.

    Args:
        architecture  : 'resnet50' | 'resnet18' | 'efficientnet_b0'
        num_classes   : Number of output classes (2 for binary)
        pretrained    : Load ImageNet weights (strongly recommended)
        dropout_rate  : Dropout in the final head
        freeze_backbone: If True, only the head is trained (faster but less accurate)

    Example:
        >>> model = TransferLearningModel('resnet50', num_classes=2, pretrained=True)
        >>> x = torch.randn(4, 3, 224, 224)
        >>> out = model(x)
        >>> print(out.shape)   # torch.Size([4, 2])
    """

    def __init__(
        self,
        architecture: str = "resnet50",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout_rate: float = 0.5,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.architecture = architecture
        self.num_classes = num_classes

        # --- Load backbone ---
        self.backbone, in_features = self._load_backbone(architecture, pretrained)

        # --- Optionally freeze backbone layers ---
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("[Model] Backbone frozen — only the head will be trained.")

        # --- Replace the classification head ---
        self.head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(256, num_classes),
        )

        print(f"[Model] {architecture} loaded | Pretrained={pretrained} | Classes={num_classes}")

    # ---- Backbone loader ----

    def _load_backbone(self, architecture: str, pretrained: bool):
        """
        Loads the chosen pretrained model and removes its original head.
        Returns (backbone, feature_dim).
        """
        weights = "IMAGENET1K_V1" if pretrained else None

        if architecture == "resnet18":
            model = models.resnet18(weights=weights)
            in_features = model.fc.in_features
            model.fc = nn.Identity()   # Remove original head

        elif architecture == "resnet50":
            model = models.resnet50(weights=weights)
            in_features = model.fc.in_features
            model.fc = nn.Identity()

        elif architecture == "efficientnet_b0":
            model = models.efficientnet_b0(weights=weights)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Identity()

        else:
            raise ValueError(
                f"Unknown architecture '{architecture}'. "
                "Choose from: resnet18, resnet50, efficientnet_b0"
            )

        return model, in_features

    # ---- Forward pass ----

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)    # Extract features
        return self.head(features)     # Classify

    # ---- Utilities ----

    def count_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    def get_target_layer(self):
        """Returns the last conv layer — used by Grad-CAM."""
        if "resnet" in self.architecture:
            return self.backbone.layer4[-1]          # ResNet's last residual block
        elif "efficientnet" in self.architecture:
            return self.backbone.features[-1]        # EfficientNet's last conv block
        else:
            raise NotImplementedError("Target layer not configured for this architecture.")


# -----------------------------------------------------------------------
# Convenience factory function
# -----------------------------------------------------------------------

def build_model(
    architecture: str = "resnet50",
    num_classes: int = 2,
    pretrained: bool = True,
    device: str = None,
) -> TransferLearningModel:
    """
    Build and move model to the appropriate device.

    Args:
        architecture : Model backbone name
        num_classes  : Output classes
        pretrained   : Use ImageNet weights
        device       : 'cuda' / 'cpu' / None (auto-detect)

    Returns:
        TransferLearningModel on the correct device

    Example:
        >>> model = build_model('resnet50', num_classes=2)
        >>> print(next(model.parameters()).device)  # device(type='cuda') or 'cpu'
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = TransferLearningModel(
        architecture=architecture,
        num_classes=num_classes,
        pretrained=pretrained,
    )
    model = model.to(device)

    params = model.count_parameters()
    print(f"[Model] Device       : {device}")
    print(f"[Model] Total params : {params['total']:,}")
    print(f"[Model] Trainable    : {params['trainable']:,}")

    return model


# -----------------------------------------------------------------------
# Quick test
# -----------------------------------------------------------------------
if __name__ == "__main__":
    model = build_model("resnet50", num_classes=2)
    dummy  = torch.randn(4, 3, 224, 224)
    output = model(dummy)
    print(f"\nInput shape  : {dummy.shape}")
    print(f"Output shape : {output.shape}")   # (4, 2)
