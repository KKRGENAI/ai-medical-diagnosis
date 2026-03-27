"""
=======================================================================
AI-Powered Medical Diagnosis System
Image Preprocessing Module

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

PURPOSE:
    Utility functions for preprocessing a single medical image before
    passing it to the model (used in the web app and notebooks).
=======================================================================
"""

import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms


# -----------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
DEFAULT_SIZE  = 224


# -----------------------------------------------------------------------
# Transform Pipelines
# -----------------------------------------------------------------------

def augment_transforms(image_size: int = DEFAULT_SIZE):
    """
    Returns training-time augmentation transforms.

    STUDENT NOTE:
        Augmentation artificially increases your dataset size by applying
        random flips, rotations, and color changes.  This helps the model
        generalize better to real-world variations in X-ray imaging devices.
    """
    return transforms.Compose([
        transforms.Resize((image_size + 20, image_size + 20)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def val_transforms(image_size: int = DEFAULT_SIZE):
    """
    Returns validation/test/inference transforms (no augmentation).
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# -----------------------------------------------------------------------
# Single-Image Preprocessor (for inference)
# -----------------------------------------------------------------------

def preprocess_image(
    image_input,
    image_size: int = DEFAULT_SIZE,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Preprocesses a single image for model inference.

    Args:
        image_input : File path (str), PIL Image, or NumPy array
        image_size  : Target size (default 224)
        device      : 'cpu' or 'cuda'

    Returns:
        Tensor of shape (1, 3, image_size, image_size)

    Example:
        >>> tensor = preprocess_image("sample_xray.jpg")
        >>> print(tensor.shape)
        torch.Size([1, 3, 224, 224])
    """
    # --- Load image ---
    if isinstance(image_input, str):
        image = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        # OpenCV loads BGR; convert to RGB
        if image_input.ndim == 2:                  # Grayscale
            image_input = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        elif image_input.shape[2] == 4:            # RGBA
            image_input = cv2.cvtColor(image_input, cv2.COLOR_BGRA2RGB)
        else:
            image_input = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image_input)
    else:
        image = image_input.convert("RGB")         # Already PIL

    # --- Apply transforms ---
    transform = val_transforms(image_size)
    tensor = transform(image)                       # (3, H, W)
    tensor = tensor.unsqueeze(0)                    # (1, 3, H, W)

    return tensor.to(device)


# -----------------------------------------------------------------------
# CLAHE Enhancement (improves contrast in X-rays)
# -----------------------------------------------------------------------

def apply_clahe(image_path: str) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE).

    STUDENT NOTE:
        X-rays often have poor contrast.  CLAHE enhances local contrast
        which makes subtle features (e.g., slight lung opacities) more
        visible to both doctors and the model.

    Args:
        image_path : Path to input image

    Returns:
        NumPy array of the enhanced image (RGB)

    Example:
        >>> enhanced = apply_clahe("chest_xray.jpg")
        >>> cv2.imwrite("enhanced.jpg", cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Convert to LAB color space
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Apply CLAHE to the L (lightness) channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)

    # Merge back and convert to RGB
    enhanced_lab = cv2.merge([l_enhanced, a_channel, b_channel])
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    return enhanced_rgb


# -----------------------------------------------------------------------
# Denormalize (for visualization)
# -----------------------------------------------------------------------

def denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverses ImageNet normalization for visualization.

    Args:
        tensor : Normalized tensor of shape (3, H, W)

    Returns:
        NumPy array of shape (H, W, 3), pixel values in [0, 255]
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img  = tensor.cpu() * std + mean           # Undo normalization
    img  = img.clamp(0, 1).permute(1, 2, 0)   # (H, W, 3)
    return (img.numpy() * 255).astype(np.uint8)
