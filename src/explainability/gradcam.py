"""
=======================================================================
AI-Powered Medical Diagnosis System
Grad-CAM (Gradient-weighted Class Activation Mapping)

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

WHAT IS GRAD-CAM?
    Grad-CAM is an Explainable AI (XAI) technique that produces a
    heatmap showing WHICH REGIONS of the image the model focused on
    when making its prediction.

    For a Chest X-ray:
        ✅ Good sign: Heatmap highlights the lungs
        ❌ Bad sign:  Heatmap highlights borders/labels (model is cheating)

HOW IT WORKS (simplified):
    1. Do a forward pass to get the prediction
    2. Backpropagate gradients to the target convolutional layer
    3. Average the gradients over spatial dimensions (global average)
    4. Weight the feature maps by those averaged gradients
    5. Apply ReLU (keep only positive contributions)
    6. Upsample to input image size → heatmap!

PAPER:
    Selvaraju et al. (2017) "Grad-CAM: Visual Explanations from Deep
    Networks via Gradient-based Localization"
    https://arxiv.org/abs/1610.02391

STUDENT NOTE:
    This is critical in medical AI! Doctors cannot trust a 'black box'.
    Grad-CAM lets them verify the model is looking at the right areas.
=======================================================================
"""

import os
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import Optional, Tuple


class GradCAM:
    """
    Grad-CAM implementation compatible with any PyTorch CNN model.

    Usage:
        >>> gradcam = GradCAM(model, target_layer=model.backbone.layer4[-1])
        >>> heatmap, pred_class = gradcam(input_tensor)
        >>> overlay = gradcam.overlay_on_image(original_image, heatmap)

    Args:
        model        : Trained PyTorch model (eval mode)
        target_layer : The conv layer to visualise (usually the last one)
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model  = model
        self.model.eval()

        self._gradients    = None   # Stores gradients from backward hook
        self._activations  = None   # Stores activations from forward hook

        # Register hooks on the target layer
        self._forward_hook  = target_layer.register_forward_hook(self._save_activation)
        self._backward_hook = target_layer.register_full_backward_hook(self._save_gradient)

    # ---- Hooks ----

    def _save_activation(self, module, input, output):
        """Stores forward activations (feature maps)."""
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        """Stores gradients flowing back through the target layer."""
        self._gradients = grad_output[0].detach()

    # ---- Compute Grad-CAM ----

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Computes Grad-CAM heatmap.

        Args:
            input_tensor : Preprocessed image tensor (1, 3, H, W)
            target_class : Class index to explain. If None, uses predicted class.

        Returns:
            heatmap      : NumPy array (H, W) with values in [0, 1]
            pred_class   : Predicted class index

        Example:
            >>> tensor = preprocess_image("xray.jpg")         # (1, 3, 224, 224)
            >>> heatmap, pred = gradcam(tensor)
            >>> print(f"Predicted class: {pred}")
            >>> print(f"Heatmap shape  : {heatmap.shape}")    # (224, 224)
        """
        input_tensor = input_tensor.requires_grad_(True)

        # 1. Forward pass
        logits = self.model(input_tensor)              # (1, num_classes)
        pred_class = logits.argmax(dim=1).item()

        if target_class is None:
            target_class = pred_class

        # 2. Backward pass for target class
        self.model.zero_grad()
        score = logits[0, target_class]
        score.backward()

        # 3. Global Average Pool the gradients
        #    gradients shape: (1, C, H, W)  →  (C,)
        weights = self._gradients.mean(dim=(2, 3))[0]   # (C,)

        # 4. Weighted sum of activation maps
        #    activations shape: (1, C, H, W)
        cam = torch.zeros(
            self._activations.shape[2:],
            dtype=torch.float32,
        )
        for i, w in enumerate(weights):
            cam += w * self._activations[0, i]

        # 5. ReLU (only positive contributions matter)
        cam = F.relu(cam)

        # 6. Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)

        # 7. Upsample to input image size
        cam = cam.unsqueeze(0).unsqueeze(0)             # (1, 1, H, W)
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        heatmap = cam.squeeze().cpu().numpy()           # (H, W)

        return heatmap, pred_class

    # ---- Overlay helpers ----

    def overlay_on_image(
        self,
        original_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Superimposes the Grad-CAM heatmap onto the original image.

        Args:
            original_image : H×W×3 NumPy array (uint8, RGB)
            heatmap        : H×W NumPy array (float, [0,1])
            alpha          : Heatmap opacity (0=invisible, 1=opaque)
            colormap       : OpenCV colormap constant

        Returns:
            overlay : H×W×3 NumPy array (uint8, RGB)

        Example Output (terminal):
            [Grad-CAM] Heatmap overlaid. Red = high attention, Blue = low attention.
        """
        # Resize heatmap to match original image
        h, w = original_image.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))

        # Convert to colour (uint8 0–255)
        heatmap_uint8  = (heatmap_resized * 255).astype(np.uint8)
        heatmap_color  = cv2.applyColorMap(heatmap_uint8, colormap)  # BGR
        heatmap_rgb    = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        # Blend with original image
        orig_float    = original_image.astype(np.float32)
        heat_float    = heatmap_rgb.astype(np.float32)
        overlay_float = (1 - alpha) * orig_float + alpha * heat_float
        overlay       = np.clip(overlay_float, 0, 255).astype(np.uint8)

        return overlay

    # ---- Clean up hooks ----

    def remove_hooks(self):
        """Call this when done to free memory."""
        self._forward_hook.remove()
        self._backward_hook.remove()


# -----------------------------------------------------------------------
# Convenience wrapper
# -----------------------------------------------------------------------

def visualize_gradcam(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    input_tensor: torch.Tensor,
    original_image: np.ndarray,
    class_names: list,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[np.ndarray, int, float]:
    """
    End-to-end Grad-CAM visualization: computes heatmap and plots result.

    Args:
        model          : Trained PyTorch model
        target_layer   : Layer to visualise
        input_tensor   : Preprocessed input (1, 3, H, W)
        original_image : Original NumPy image (H, W, 3) for display
        class_names    : ['NORMAL', 'PNEUMONIA'] etc.
        save_path      : File path to save the figure (optional)
        show           : Display the plot

    Returns:
        (overlay, predicted_class_idx, confidence)

    Example Output:
        ┌─────────────────────────────────────────────────────┐
        │  Prediction : PNEUMONIA  |  Confidence : 94.3%      │
        │  [Original X-ray]  [Grad-CAM Heatmap]  [Overlay]   │
        └─────────────────────────────────────────────────────┘
    """
    gradcam = GradCAM(model, target_layer)

    with torch.enable_grad():
        heatmap, pred_class = gradcam(input_tensor)

    # Compute confidence
    model.eval()
    with torch.no_grad():
        logits     = model(input_tensor)
        probs      = torch.softmax(logits, dim=1)[0]
        confidence = probs[pred_class].item() * 100

    # Overlay heatmap on image
    overlay = gradcam.overlay_on_image(original_image, heatmap)
    gradcam.remove_hooks()

    # --- Plot ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Grad-CAM Explainability  |  KKR GenAI Innovations\n"
        f"Prediction: {class_names[pred_class]}  |  Confidence: {confidence:.1f}%",
        fontsize=14, fontweight="bold",
    )

    axes[0].imshow(original_image)
    axes[0].set_title("Original Image", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap\n(Red = High Attention)", fontsize=12)
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay (Heatmap + Image)", fontsize=12)
    axes[2].axis("off")

    # Colourbar
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Grad-CAM] Saved to: {save_path}")

    if show:
        plt.show()

    plt.close()

    print(f"\n{'='*55}")
    print(f"  GRAD-CAM RESULT")
    print(f"{'='*55}")
    print(f"  Predicted Class : {class_names[pred_class]}")
    print(f"  Confidence      : {confidence:.1f}%")
    print(f"  Interpretation  : Red areas = regions the model")
    print(f"                    focused on for this prediction")
    print(f"{'='*55}\n")

    return overlay, pred_class, confidence
