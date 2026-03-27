"""
=======================================================================
AI-Powered Medical Diagnosis System
Custom CNN Model

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

PURPOSE:
    A lightweight CNN built from scratch — great for learning how
    Convolutional Neural Networks work before switching to pretrained
    models.

ARCHITECTURE:
    Input (3×224×224)
      └─ Conv Block 1: Conv → BN → ReLU → MaxPool
      └─ Conv Block 2: Conv → BN → ReLU → MaxPool
      └─ Conv Block 3: Conv → BN → ReLU → MaxPool
      └─ Adaptive Average Pooling
      └─ Fully Connected → Dropout → Output

STUDENT NOTE:
    This model is educational and achieves ~80-84% accuracy.
    For production use, switch to the ResNet50 / EfficientNet model.
=======================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    A reusable building block: Conv2D → BatchNorm → ReLU → MaxPool.

    STUDENT NOTE:
        - Conv2D: Learns spatial patterns (edges, textures, shapes)
        - BatchNorm: Stabilises training by normalising activations
        - ReLU: Introduces non-linearity (lets model learn complex patterns)
        - MaxPool: Downsamples spatial dimensions (reduces computation)
    """

    def __init__(self, in_channels: int, out_channels: int, pool: bool = True):
        super().__init__()
        self.conv  = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn    = nn.BatchNorm2d(out_channels)
        self.relu  = nn.ReLU(inplace=True)
        self.pool  = nn.MaxPool2d(2, 2) if pool else nn.Identity()

    def forward(self, x):
        return self.pool(self.relu(self.bn(self.conv(x))))


class CustomCNN(nn.Module):
    """
    Custom CNN for binary medical image classification.

    Args:
        num_classes  (int) : Number of output classes (default 2)
        dropout_rate (float): Dropout probability (default 0.5)

    Example:
        >>> model = CustomCNN(num_classes=2)
        >>> x = torch.randn(4, 3, 224, 224)   # Batch of 4 X-rays
        >>> output = model(x)
        >>> print(output.shape)               # torch.Size([4, 2])
    """

    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.5):
        super().__init__()

        # ---- Feature Extractor ----
        self.features = nn.Sequential(
            ConvBlock(3,   32, pool=True),    # 224 → 112
            ConvBlock(32,  64, pool=True),    # 112 →  56
            ConvBlock(64,  128, pool=True),   #  56 →  28
            ConvBlock(128, 256, pool=True),   #  28 →  14
        )

        # ---- Global Average Pooling ----
        self.gap = nn.AdaptiveAvgPool2d((1, 1))   # Any size → (1, 1)

        # ---- Classifier Head ----
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)    # Extract feature maps
        x = self.gap(x)         # Global average pool
        x = self.classifier(x) # Classify
        return x

    def count_parameters(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# -----------------------------------------------------------------------
# Quick test
# -----------------------------------------------------------------------
if __name__ == "__main__":
    model = CustomCNN(num_classes=2)
    print(model)
    print(f"\nTotal parameters: {model.count_parameters():,}")

    # Simulate a forward pass
    dummy_input = torch.randn(4, 3, 224, 224)
    output = model(dummy_input)
    print(f"Input  shape : {dummy_input.shape}")
    print(f"Output shape : {output.shape}")   # Expected: (4, 2)
