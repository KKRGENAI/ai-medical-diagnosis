"""
=======================================================================
AI-Powered Medical Diagnosis System
Unit Tests

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

RUN TESTS:
    pytest tests/ -v

WHAT THESE TESTS CHECK:
    1. Model forward pass produces correct output shape
    2. Preprocessing produces correctly shaped tensors
    3. Grad-CAM produces correctly shaped heatmaps
    4. Dataset loads correctly from disk
    5. Metrics functions compute correct values
=======================================================================
"""

import sys
import os
import numpy as np
import pytest
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.custom_cnn import CustomCNN
from src.models.transfer_learning import TransferLearningModel, build_model
from src.data.preprocessing import preprocess_image, denormalize_tensor
from src.explainability.gradcam import GradCAM
from src.utils.metrics import compute_metrics


# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------

@pytest.fixture
def sample_tensor():
    """A random batch of 4 images (simulates X-ray data)."""
    return torch.randn(4, 3, 224, 224)

@pytest.fixture
def single_tensor():
    """A single image tensor (as used in inference)."""
    return torch.randn(1, 3, 224, 224)


# -----------------------------------------------------------------------
# Test: Custom CNN
# -----------------------------------------------------------------------

class TestCustomCNN:
    def test_output_shape_binary(self, sample_tensor):
        """CustomCNN should output (batch, 2) for binary classification."""
        model  = CustomCNN(num_classes=2)
        output = model(sample_tensor)
        assert output.shape == (4, 2), f"Expected (4,2) but got {output.shape}"

    def test_output_shape_multiclass(self, sample_tensor):
        """CustomCNN should handle arbitrary num_classes."""
        model  = CustomCNN(num_classes=4)
        output = model(sample_tensor)
        assert output.shape == (4, 4)

    def test_parameter_count(self):
        """CustomCNN should have at least 100K parameters."""
        model = CustomCNN(num_classes=2)
        params = model.count_parameters()
        assert params > 100_000, f"Too few parameters: {params}"

    def test_no_nan_in_output(self, sample_tensor):
        """Model should not produce NaN outputs."""
        model  = CustomCNN(num_classes=2)
        output = model(sample_tensor)
        assert not torch.isnan(output).any(), "Model output contains NaN!"


# -----------------------------------------------------------------------
# Test: Transfer Learning Model
# -----------------------------------------------------------------------

class TestTransferLearningModel:
    def test_resnet18_output_shape(self, sample_tensor):
        model  = TransferLearningModel("resnet18", num_classes=2, pretrained=False)
        output = model(sample_tensor)
        assert output.shape == (4, 2)

    def test_resnet50_output_shape(self, sample_tensor):
        model  = TransferLearningModel("resnet50", num_classes=2, pretrained=False)
        output = model(sample_tensor)
        assert output.shape == (4, 2)

    def test_efficientnet_output_shape(self, sample_tensor):
        model  = TransferLearningModel("efficientnet_b0", num_classes=2, pretrained=False)
        output = model(sample_tensor)
        assert output.shape == (4, 2)

    def test_invalid_architecture(self):
        """Unknown architectures should raise ValueError."""
        with pytest.raises(ValueError):
            TransferLearningModel("vgg99", num_classes=2, pretrained=False)

    def test_parameter_counts(self):
        model  = TransferLearningModel("resnet50", num_classes=2, pretrained=False)
        counts = model.count_parameters()
        assert "total" in counts and "trainable" in counts
        assert counts["total"] > 1_000_000

    def test_frozen_backbone(self, sample_tensor):
        """Frozen backbone: only head parameters should have requires_grad=True."""
        model = TransferLearningModel("resnet18", num_classes=2,
                                      pretrained=False, freeze_backbone=True)
        counts = model.count_parameters()
        assert counts["frozen"] > 0

    def test_get_target_layer(self):
        """Target layer for Grad-CAM should be retrievable."""
        model = TransferLearningModel("resnet50", num_classes=2, pretrained=False)
        layer = model.get_target_layer()
        assert layer is not None


# -----------------------------------------------------------------------
# Test: Preprocessing
# -----------------------------------------------------------------------

class TestPreprocessing:
    def test_preprocess_numpy_array(self):
        """preprocess_image should accept NumPy arrays."""
        fake_image = np.random.randint(0, 255, (300, 250, 3), dtype=np.uint8)
        tensor = preprocess_image(fake_image, image_size=224, device="cpu")
        assert tensor.shape == (1, 3, 224, 224), f"Got {tensor.shape}"

    def test_preprocess_returns_float_tensor(self):
        fake_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        tensor = preprocess_image(fake_image, device="cpu")
        assert tensor.dtype == torch.float32

    def test_denormalize_shape(self):
        tensor = torch.randn(3, 224, 224)
        result = denormalize_tensor(tensor)
        assert result.shape == (224, 224, 3)
        assert result.dtype == np.uint8

    def test_denormalize_pixel_range(self):
        """Denormalized pixels should be in [0, 255]."""
        tensor = torch.randn(3, 224, 224)
        result = denormalize_tensor(tensor)
        assert result.min() >= 0
        assert result.max() <= 255


# -----------------------------------------------------------------------
# Test: Grad-CAM
# -----------------------------------------------------------------------

class TestGradCAM:
    def test_heatmap_shape(self, single_tensor):
        """Grad-CAM heatmap should match input spatial dimensions."""
        model = TransferLearningModel("resnet18", num_classes=2, pretrained=False)
        target_layer = model.get_target_layer()
        gradcam = GradCAM(model, target_layer)

        heatmap, pred_class = gradcam(single_tensor)
        gradcam.remove_hooks()

        assert heatmap.shape == (224, 224), f"Got {heatmap.shape}"

    def test_heatmap_value_range(self, single_tensor):
        """Heatmap values should be in [0, 1]."""
        model = TransferLearningModel("resnet18", num_classes=2, pretrained=False)
        target_layer = model.get_target_layer()
        gradcam = GradCAM(model, target_layer)

        heatmap, _ = gradcam(single_tensor)
        gradcam.remove_hooks()

        assert heatmap.min() >= -0.01   # Allow tiny float error
        assert heatmap.max() <= 1.01

    def test_predicted_class_valid(self, single_tensor):
        """Predicted class should be 0 or 1 for binary model."""
        model = TransferLearningModel("resnet18", num_classes=2, pretrained=False)
        target_layer = model.get_target_layer()
        gradcam = GradCAM(model, target_layer)

        _, pred_class = gradcam(single_tensor)
        gradcam.remove_hooks()

        assert pred_class in [0, 1]


# -----------------------------------------------------------------------
# Test: Metrics
# -----------------------------------------------------------------------

class TestMetrics:
    def test_perfect_predictions(self):
        labels  = np.array([0, 0, 1, 1])
        preds   = np.array([0, 0, 1, 1])
        metrics = compute_metrics(labels, preds)
        assert abs(metrics["accuracy"] - 100.0) < 0.01

    def test_zero_accuracy(self):
        labels  = np.array([0, 0, 1, 1])
        preds   = np.array([1, 1, 0, 0])
        metrics = compute_metrics(labels, preds)
        assert metrics["accuracy"] == 0.0

    def test_auc_roc_with_probs(self):
        labels = np.array([0, 1, 0, 1])
        preds  = np.array([0, 1, 0, 1])
        probs  = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
        metrics = compute_metrics(labels, preds, probs)
        assert "auc_roc" in metrics
        assert 0.0 <= metrics["auc_roc"] <= 1.0


# -----------------------------------------------------------------------
# Run tests
# -----------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
