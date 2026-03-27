"""
=======================================================================
AI-Powered Medical Diagnosis System
Dataset Loader Module

KKR GenAI Innovations
Website  : https://kkrgenaiinnovations.com/
LinkedIn : https://www.linkedin.com/company/kkr-genai-innovations/about/
=======================================================================

PURPOSE:
    This module handles loading and preparing medical imaging datasets
    (Chest X-rays, Brain MRI) for model training and inference.

DATASETS SUPPORTED:
    1. NIH / Kaggle Chest X-Ray (Pneumonia Detection)
       https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

    2. Kaggle Brain MRI (Tumor Detection)
       https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection

STUDENT NOTE:
    Run `python data/download_datasets.py` first to get the data before
    using this module.
=======================================================================
"""

import os
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# -----------------------------------------------------------------------
# Custom Dataset Class
# -----------------------------------------------------------------------

class MedicalImageDataset(Dataset):
    """
    Custom PyTorch Dataset for medical images.

    Folder structure expected:
        data/
          chest_xray/
            train/
              NORMAL/       <- healthy X-rays
                IM-0001.jpeg
                IM-0002.jpeg
              PNEUMONIA/    <- infected X-rays
                person1_bacteria_1.jpeg
            val/
              NORMAL/
              PNEUMONIA/
            test/
              NORMAL/
              PNEUMONIA/

    Args:
        root_dir  (str)   : Path to the split folder (train / val / test)
        transform         : torchvision transforms pipeline
        class_names (list): ['NORMAL', 'PNEUMONIA'] or ['no_tumor', 'tumor']
    """

    def __init__(
        self,
        root_dir: str,
        transform=None,
        class_names: Optional[list] = None,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform

        # Auto-discover classes from folder names if not provided
        if class_names is None:
            self.class_names = sorted(
                [d.name for d in self.root_dir.iterdir() if d.is_dir()]
            )
        else:
            self.class_names = class_names

        # Map class name -> integer label
        self.class_to_idx = {cls: i for i, cls in enumerate(self.class_names)}

        # Build (image_path, label) pairs
        self.samples = self._load_samples()

        print(f"[Dataset] Loaded {len(self.samples)} images from '{root_dir}'")
        print(f"[Dataset] Classes: {self.class_to_idx}")

    # ---- Internal helpers ----

    def _load_samples(self):
        """Walk each class folder and collect (path, label) tuples."""
        samples = []
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                print(f"[WARNING] Folder not found: {class_dir}")
                continue

            label = self.class_to_idx[class_name]
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in valid_extensions:
                    samples.append((str(img_path), label))

        return samples

    # ---- PyTorch Dataset interface ----

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        # Load image and convert to RGB (handles grayscale X-rays too)
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label

    # ---- Utility ----

    def get_class_counts(self) -> dict:
        """Return per-class sample counts (useful for class imbalance check)."""
        from collections import Counter
        counts = Counter(label for _, label in self.samples)
        return {self.class_names[k]: v for k, v in counts.items()}


# -----------------------------------------------------------------------
# DataLoader Factory
# -----------------------------------------------------------------------

def get_dataloaders(
    data_dir: str,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    class_names: Optional[list] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates train, validation, and test DataLoaders.

    Args:
        data_dir    : Root of dataset (contains train/ val/ test/ folders)
        image_size  : Resize all images to (image_size x image_size)
        batch_size  : Samples per mini-batch
        num_workers : CPU workers for data loading
        class_names : Ordered list of class names

    Returns:
        (train_loader, val_loader, test_loader)

    Example:
        >>> train_loader, val_loader, test_loader = get_dataloaders(
        ...     data_dir="data/chest_xray",
        ...     image_size=224,
        ...     batch_size=32,
        ... )
        >>> images, labels = next(iter(train_loader))
        >>> print(images.shape)  # torch.Size([32, 3, 224, 224])
    """

    # ImageNet normalization (works well for pretrained models)
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    # --- Training transforms (with augmentation) ---
    train_transform = transforms.Compose([
        transforms.Resize((image_size + 20, image_size + 20)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    # --- Validation / Test transforms (no augmentation) ---
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    # --- Create datasets ---
    train_dataset = MedicalImageDataset(
        root_dir=os.path.join(data_dir, "train"),
        transform=train_transform,
        class_names=class_names,
    )
    val_dataset = MedicalImageDataset(
        root_dir=os.path.join(data_dir, "val"),
        transform=val_transform,
        class_names=class_names,
    )
    test_dataset = MedicalImageDataset(
        root_dir=os.path.join(data_dir, "test"),
        transform=val_transform,
        class_names=class_names,
    )

    # --- Create loaders ---
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    # --- Print summary ---
    print("\n" + "="*50)
    print("   DATASET SUMMARY")
    print("="*50)
    print(f"  Train samples : {len(train_dataset)}")
    print(f"  Val samples   : {len(val_dataset)}")
    print(f"  Test samples  : {len(test_dataset)}")
    print(f"  Batch size    : {batch_size}")
    print(f"  Image size    : {image_size}x{image_size}")
    print(f"  Classes       : {train_dataset.class_names}")
    print("="*50 + "\n")

    return train_loader, val_loader, test_loader
