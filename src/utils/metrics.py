"""
=======================================================================
AI-Powered Medical Diagnosis System
Metrics Utility

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
)
from typing import Dict, List


def compute_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray = None,
    class_names: List[str] = None,
) -> Dict[str, float]:
    """
    Computes a comprehensive set of classification metrics.

    Args:
        labels        : Ground truth labels (integer array)
        predictions   : Model predicted labels (integer array)
        probabilities : Softmax probabilities (N, num_classes)
        class_names   : Class labels for the report

    Returns:
        Dict with accuracy, precision, recall, f1, auc_roc

    Example:
        >>> metrics = compute_metrics(y_true, y_pred, y_probs)
        >>> print(f"Accuracy: {metrics['accuracy']:.2f}%")
        Accuracy: 95.19%
    """
    metrics = {
        "accuracy":  accuracy_score(labels, predictions) * 100,
        "precision": precision_score(labels, predictions, average="weighted", zero_division=0) * 100,
        "recall":    recall_score(labels, predictions, average="weighted", zero_division=0) * 100,
        "f1_score":  f1_score(labels, predictions, average="weighted", zero_division=0) * 100,
    }

    if probabilities is not None:
        try:
            if probabilities.shape[1] == 2:
                metrics["auc_roc"] = roc_auc_score(labels, probabilities[:, 1])
            else:
                metrics["auc_roc"] = roc_auc_score(labels, probabilities, multi_class="ovr")
        except Exception:
            metrics["auc_roc"] = float("nan")

    return metrics
