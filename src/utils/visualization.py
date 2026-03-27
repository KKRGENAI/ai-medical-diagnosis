"""
=======================================================================
AI-Powered Medical Diagnosis System
Visualization Utilities

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import List, Dict, Optional
import torch


def plot_training_history(history: Dict, save_path: Optional[str] = None):
    """
    Plots training and validation loss + accuracy curves side by side.

    Args:
        history  : Dict from Trainer.train() with keys
                   train_loss, val_loss, train_acc, val_acc
        save_path: Optional path to save the plot

    Example Output:
        Two-panel plot:
          Left:  Training Loss vs Val Loss (curves should converge)
          Right: Training Acc vs Val Acc   (both should increase)
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Training History | KKR GenAI Innovations Medical AI",
        fontsize=14, fontweight="bold",
    )

    # ---- Loss ----
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    ax1.plot(epochs, history["val_loss"],   "r-o", label="Val Loss",   markersize=4)
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    # ---- Accuracy ----
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=4)
    ax2.plot(epochs, history["val_acc"],   "r-o", label="Val Acc",   markersize=4)
    ax2.set_title("Accuracy Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 105)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Training history saved: {save_path}")

    plt.show()
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    normalize: bool = True,
):
    """
    Plots a colour-coded confusion matrix.

    Args:
        cm          : Confusion matrix array from sklearn
        class_names : ['NORMAL', 'PNEUMONIA'] etc.
        save_path   : Optional save path
        normalize   : Show percentages instead of raw counts

    Example Output:
        ┌─────────────┬──────────┬───────────┐
        │             │ NORMAL   │ PNEUMONIA │
        ├─────────────┼──────────┼───────────┤
        │  NORMAL     │ 97.2%    │   2.8%    │   ← Row = actual
        │  PNEUMONIA  │  3.1%    │  96.9%    │
        └─────────────┴──────────┴───────────┘
    """
    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        fmt_str    = ".1f"
        title_sfx  = "(Normalised %)"
    else:
        cm_display = cm
        fmt_str    = "d"
        title_sfx  = "(Counts)"

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm_display,
        annot=True, fmt=fmt_str,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        cbar_kws={"label": "% of actual class" if normalize else "Count"},
    )
    plt.title(
        f"Confusion Matrix {title_sfx}\nKKR GenAI Innovations",
        fontsize=13, fontweight="bold",
    )
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label",      fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Confusion matrix saved: {save_path}")

    plt.show()
    plt.close()


def show_sample_predictions(
    model: torch.nn.Module,
    data_loader,
    class_names: List[str],
    device: str = "cpu",
    num_images: int = 12,
    save_path: Optional[str] = None,
):
    """
    Displays a grid of sample predictions with ground truth labels.

    Args:
        model       : Trained model (eval mode)
        data_loader : DataLoader (usually test set)
        class_names : ['NORMAL', 'PNEUMONIA'] etc.
        device      : Inference device
        num_images  : Number of sample images to show (multiple of 4)
        save_path   : Optional save path

    Example Output:
        Grid of X-ray thumbnails, each labelled:
          ✅ Pred: PNEUMONIA | True: PNEUMONIA
          ❌ Pred: NORMAL    | True: PNEUMONIA   ← highlighted in red
    """
    model.eval()
    images_shown = 0
    collected_images  = []
    collected_preds   = []
    collected_labels  = []

    IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images.to(device))
            preds   = outputs.argmax(dim=1).cpu()

            for i in range(images.size(0)):
                if images_shown >= num_images:
                    break
                collected_images.append(images[i].cpu())
                collected_preds.append(preds[i].item())
                collected_labels.append(labels[i].item())
                images_shown += 1

            if images_shown >= num_images:
                break

    # --- Plot grid ---
    cols = 4
    rows = (len(collected_images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    fig.suptitle(
        "Sample Predictions | KKR GenAI Innovations Medical AI\n"
        "✅ Correct | ❌ Incorrect",
        fontsize=14, fontweight="bold",
    )

    for idx, ax in enumerate(axes.flat):
        if idx < len(collected_images):
            # Denormalize
            img_tensor = collected_images[idx] * IMAGENET_STD + IMAGENET_MEAN
            img_np     = img_tensor.clamp(0, 1).permute(1, 2, 0).numpy()

            pred_name  = class_names[collected_preds[idx]]
            true_name  = class_names[collected_labels[idx]]
            correct    = collected_preds[idx] == collected_labels[idx]

            ax.imshow(img_np)
            ax.axis("off")
            color = "green" if correct else "red"
            icon  = "✅" if correct else "❌"
            ax.set_title(
                f"{icon} Pred: {pred_name}\nTrue: {true_name}",
                fontsize=9, color=color, fontweight="bold",
            )
        else:
            ax.axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Sample predictions saved: {save_path}")

    plt.show()
    plt.close()
