"""
=======================================================================
AI-Powered Medical Diagnosis System
Model Evaluation Module

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

PURPOSE:
    Evaluates a trained model on the test set and prints a detailed
    medical-grade performance report.

KEY METRICS IN MEDICAL AI:
    Accuracy  - Overall correct predictions
    Precision - Of all "PNEUMONIA" predictions, how many were correct?
    Recall    - Of all actual PNEUMONIA cases, how many did we catch?
                ← MOST IMPORTANT in medicine (missing a case = dangerous!)
    F1 Score  - Harmonic mean of Precision and Recall
    AUC-ROC   - Model's ability to distinguish between classes
    Specificity - Of true healthy patients, how many did we correctly identify?

STUDENT NOTE:
    In medical diagnosis, high RECALL (sensitivity) is more important
    than high Precision. Missing a real pneumonia case (False Negative)
    is far worse than a false alarm (False Positive).
=======================================================================
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report,
)
from tqdm import tqdm
from typing import Dict, List, Tuple


# -----------------------------------------------------------------------
# Core evaluation function
# -----------------------------------------------------------------------

def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: str = None,
    class_names: List[str] = None,
) -> Dict:
    """
    Evaluates the model on a test set.

    Args:
        model       : Trained PyTorch model
        test_loader : DataLoader for the test split
        device      : 'cuda' or 'cpu'
        class_names : ['NORMAL', 'PNEUMONIA'] etc.

    Returns:
        results dict with all metrics + predictions

    Example Output:
        ╔══════════════════════════════════════════╗
        ║  TEST SET EVALUATION RESULTS             ║
        ╠══════════════════════════════════════════╣
        ║  Accuracy    : 95.19%                   ║
        ║  Precision   : 94.87%                   ║
        ║  Recall      : 96.15%  ← catch rate     ║
        ║  F1 Score    : 95.51%                   ║
        ║  AUC-ROC     : 0.9712                   ║
        ╚══════════════════════════════════════════╝
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if class_names is None:
        class_names = ["NORMAL", "PNEUMONIA"]

    model.to(device)
    model.eval()

    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating", unit="batch"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs   = torch.softmax(outputs, dim=1)
            preds   = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    # --- Compute metrics ---
    acc  = accuracy_score(all_labels, all_preds) * 100
    prec = precision_score(all_labels, all_preds, average="weighted", zero_division=0) * 100
    rec  = recall_score(all_labels, all_preds, average="weighted", zero_division=0) * 100
    f1   = f1_score(all_labels, all_preds, average="weighted", zero_division=0) * 100
    cm   = confusion_matrix(all_labels, all_preds)

    # AUC-ROC (binary or multiclass)
    try:
        if len(class_names) == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class="ovr")
    except Exception:
        auc = float("nan")

    # Specificity (for binary: TN / (TN + FP))
    if len(class_names) == 2 and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp + 1e-8) * 100
        sensitivity = tp / (tp + fn + 1e-8) * 100   # = recall for positive class
    else:
        specificity = float("nan")
        sensitivity = float("nan")

    results = {
        "accuracy":    acc,
        "precision":   prec,
        "recall":      rec,
        "f1_score":    f1,
        "auc_roc":     auc,
        "specificity": specificity,
        "sensitivity": sensitivity,
        "confusion_matrix": cm,
        "predictions": all_preds,
        "labels":      all_labels,
        "probabilities": all_probs,
    }

    # --- Print report ---
    _print_evaluation_report(results, class_names)

    return results


# -----------------------------------------------------------------------
# Pretty print report
# -----------------------------------------------------------------------

def _print_evaluation_report(results: Dict, class_names: List[str]):
    print("\n" + "=" * 55)
    print("   TEST SET EVALUATION RESULTS")
    print("   KKR GenAI Innovations | Medical AI System")
    print("=" * 55)
    print(f"  Accuracy     : {results['accuracy']:.2f}%")
    print(f"  Precision    : {results['precision']:.2f}%")
    print(f"  Recall       : {results['recall']:.2f}%  ← disease catch rate")
    print(f"  F1 Score     : {results['f1_score']:.2f}%")
    print(f"  AUC-ROC      : {results['auc_roc']:.4f}")
    print(f"  Sensitivity  : {results['sensitivity']:.2f}%  ← true positive rate")
    print(f"  Specificity  : {results['specificity']:.2f}%  ← true negative rate")
    print("-" * 55)
    print("  CONFUSION MATRIX:")
    print(f"  Predicted →  {class_names}")
    for i, row in enumerate(results["confusion_matrix"]):
        print(f"  Actual {class_names[i]:10s}: {list(row)}")
    print("=" * 55)

    # Sklearn report
    print("\nDetailed Per-Class Report:")
    print(classification_report(
        results["labels"],
        results["predictions"],
        target_names=class_names,
    ))


# -----------------------------------------------------------------------
# Detailed report (callable separately)
# -----------------------------------------------------------------------

def classification_report_detailed(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: List[str],
) -> str:
    """
    Returns sklearn's full classification report as a formatted string.
    """
    return classification_report(labels, predictions, target_names=class_names)
